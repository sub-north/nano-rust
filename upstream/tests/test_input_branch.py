# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The input branch: what nanolize has committed before a job goes to a branch of its own.

Before: the test files a conversion recovered, and the ones a host wrote for a repository without
tests, were committed on the branch the user had checked out (in one recorded run: two test files
on the user's main branch, which from then on counted as the original's own tests). A review
needs its checkout at the commit the job starts from, so the input branch is checked out in a
second worktree in the run's state directory, and the conversion, the plan, the review and the job
work there. The user's checkout is never written to, moved or committed on.

Every repository here is a temporary one. The job at the end runs the stand-in runner of the
execution tests under the fixed strategy: no model is called and no scheduler is asked.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from nanolize import input_branch, pair
from nanolize.execution import ExecutionController

ENDED = {"succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled"}


def git(root, *arguments, check=True, env=None):
    done = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, env=env)
    if check and done.returncode:
        raise AssertionError("git " + " ".join(arguments) + ": " + done.stderr)
    return done.stdout.strip()


def shapes(base):
    """The folder a user works in, in the shapes whose repository is not the folder's own .git
    directory: (label, the folder, the Git directory its objects live in, a folder that is
    the repository's main working tree or None). Each with a test the original holds."""
    def fill(folder):
        (folder / "tests").mkdir(exist_ok=True)
        (folder / "core.py").write_text("def answer():\n    return 42\n")
        (folder / "tests" / "test_core.py").write_text("from core import answer\n\n\ndef test_answer():\n    assert answer() == 42\n")
        git(folder, "add", ".")
        git(folder, "-c", "user.name=Owner", "-c", "user.email=owner@example.test", "commit", "-qm", "Original")
    # (a) the folder is itself a linked worktree of the user's repository (git worktree add).
    main = base / "a" / "main"
    main.mkdir(parents=True)
    git(main, "init", "-q", "--initial-branch=main")
    fill(main)
    feature = base / "a" / "feature"
    git(main, "worktree", "add", "-q", "-b", "feature", str(feature))
    yield "a linked worktree", feature, main / ".git", main
    # (b) the folder is a submodule's checkout.
    origin, above = base / "b" / "origin", base / "b" / "super"
    for place in (origin, above):
        place.mkdir(parents=True)
        git(place, "init", "-q", "--initial-branch=main")
    fill(origin)
    git(above, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(origin), "lib")
    git(above, "-c", "user.name=Owner", "-c", "user.email=owner@example.test", "commit", "-qm", "With a submodule")
    yield "a submodule's checkout", above / "lib", above / ".git" / "modules" / "lib", None
    # (c) the folder keeps its repository elsewhere (git init --separate-git-dir).
    apart = base / "c" / "proj"
    apart.mkdir(parents=True)
    git(apart, "init", "-q", "--initial-branch=main", "--separate-git-dir", str(base / "c" / "store.git"))
    fill(apart)
    yield "a separate Git directory", apart, base / "c" / "store.git", None


class Fixture(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-input-branch-"))).resolve()
        self.root = self.base / "project"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / ".gitignore").write_text("*.log\nbuilt/\n")
        for arguments in (["init", "-q", "--initial-branch=main"], ["add", "."],
                          ["-c", "user.name=Owner", "-c", "user.email=owner@example.test", "commit", "-qm", "Original"],
                          ["config", "user.name", "Owner"], ["config", "user.email", "owner@example.test"]):
            git(self.root, *arguments)
        self.state = self.base / "state"

    def checkout(self):
        """What the user sees of their checkout: its commit, its branch, and every file Git reports on."""
        return (git(self.root, "rev-parse", "HEAD"), git(self.root, "symbolic-ref", "HEAD"),
                git(self.root, "status", "--porcelain", "--ignored"), git(self.root, "stash", "list"))

    def branches(self):
        return sorted(git(self.root, "branch", "--format=%(refname:short)").splitlines())


class OpenInputTests(Fixture):
    def test_the_worktree_is_made_from_the_checked_out_commit_and_the_checkout_stays_as_it_was(self):
        (self.root / "run.log").write_text("an ignored file of the user's\n")
        before = self.checkout()
        opened = input_branch.open_input(self.root, self.state)
        self.assertEqual(self.checkout(), before)
        name = opened["branch"]
        self.assertRegex(name, r"^nanolize/input-[0-9a-f]{8}$")
        self.assertTrue(input_branch.is_input(name))
        worktree = Path(opened["worktree"])
        self.assertEqual((opened["status"], opened["path"], worktree, opened["base_commit"], opened["head"],
                          opened["base_branch"], opened["repository"]),
                         ("created", str(worktree), self.state / "input" / name.rsplit("-", 1)[1] / "project",
                          before[0], before[0], "main", str(self.root)))
        # A worktree of the same repository, on the new branch: the commit's files, and nothing the commit lacks.
        self.assertEqual(git(worktree, "symbolic-ref", "--short", "HEAD"), name)
        self.assertEqual(sorted(path.name for path in worktree.iterdir()), [".git", ".gitignore", "core.py", "extra.py"])
        self.assertEqual(self.branches(), ["main", name])
        self.assertEqual(json.loads((worktree.parent / "input.json").read_text())["base_commit"], before[0])
        self.assertEqual(worktree.parent.stat().st_mode & 0o077, 0)  # in the state directory, for the account alone
        # An input worktree is an original with its tests: every job of this state is kept from all of them,
        # also from one that an earlier run of the same state left.
        from nanolize import codex_boundary
        self.assertIn(input_branch.DIRECTORY, codex_boundary.BESIDE)
        self.assertIn(str(self.state / "input"), codex_boundary.state_paths(self.state / "jobs"))

    def test_a_second_call_returns_the_same_worktree_and_a_checkout_at_another_commit_gets_a_new_one(self):
        first = input_branch.open_input(self.root, self.state)
        (Path(first["path"]) / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
        done = input_branch.commit_files(first["path"], ["test_core.py"])
        again = input_branch.open_input(self.root, self.state)
        self.assertEqual((again["status"], again["path"], again["branch"], again["head"], again["base_commit"]),
                         ("existing", first["path"], first["branch"], done["head"], first["base_commit"]))
        # Asked in the worktree itself, it is the input worktree: no state directory is needed to say so.
        here = input_branch.open_input(first["path"])
        self.assertEqual((here["status"], here["path"], here["branch"]), ("current", first["path"], first["branch"]))
        # The user commits on their branch: the next run starts from that commit, on a branch of its own.
        (self.root / "core.py").write_text("def answer():\n    return 42\n")
        git(self.root, "commit", "-qam", "Shorter")
        later = input_branch.open_input(self.root, self.state)
        self.assertEqual((later["status"], later["base_commit"]), ("created", git(self.root, "rev-parse", "HEAD")))
        self.assertNotEqual(later["branch"], first["branch"])
        self.assertEqual(self.branches(), sorted(["main", first["branch"], later["branch"]]))

    def test_a_project_that_is_a_directory_of_a_larger_repository_is_that_directory_of_the_worktree(self):
        (self.root / "packages" / "tool").mkdir(parents=True)
        (self.root / "packages" / "tool" / "tool.py").write_text("def run():\n    return 1\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "A package")
        opened = input_branch.open_input(self.root / "packages" / "tool", self.state)
        self.assertEqual(opened["path"], str(Path(opened["worktree"]) / "packages" / "tool"))
        self.assertTrue((Path(opened["path"]) / "tool.py").is_file())

    def test_what_a_job_would_silently_leave_out_is_refused_and_nothing_is_made(self):
        cases = []
        (self.root / "core.py").write_text("def answer():\n    return 41\n")
        cases.append(("Tracked files of the checkout differ from its commit \\(core.py\\)", {}))
        for expected, _ in cases:
            with self.assertRaisesRegex(ValueError, expected):
                input_branch.open_input(self.root, self.state)
        git(self.root, "checkout", "-q", "--", "core.py")
        # A staged change is one too.
        (self.root / "extra.py").write_text("def optional():\n    return False\n")
        git(self.root, "add", "extra.py")
        with self.assertRaisesRegex(ValueError, "differ from its commit \\(extra.py\\)"):
            input_branch.open_input(self.root, self.state)
        git(self.root, "reset", "-q", "--hard")
        # A source file that is in no commit: the rule a review holds its original to.
        (self.root / "added.py").write_text("def more():\n    return 1\n")
        with self.assertRaisesRegex(ValueError, "must be committed before execution.*in no commit: added.py"):
            input_branch.open_input(self.root, self.state)
        (self.root / "added.py").unlink()
        with self.assertRaisesRegex(ValueError, "state directory must be outside the repository"):
            input_branch.open_input(self.root, self.root / "state")
        with self.assertRaisesRegex(ValueError, "state_root is needed"):
            input_branch.open_input(self.root)
        self.assertEqual((self.branches(), self.state.exists()), (["main"], False))
        empty = self.base / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "in no Git repository"):
            input_branch.open_input(empty, self.state)
        git(empty, "init", "-q")
        with self.assertRaisesRegex(ValueError, "has no commit yet"):
            input_branch.open_input(empty, self.state)

    def test_a_tracked_change_beside_the_project_is_refused_as_a_review_refuses_it(self):
        # Review finding A-15. The project is a directory of a larger repository, and a tracked file beside it
        # is changed: a review of the user's folder refuses that, and the worktree would have left the change
        # out in silence.
        for name, text in (("mono/proj/app.py", "def run():\n    return 1\n"), ("mono/common/shared.py", "VALUE = 1\n")):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "A project beside what it shares")
        (self.root / "mono" / "common" / "shared.py").write_text("VALUE = 2\n")
        with self.assertRaisesRegex(ValueError, "differ from its commit \\(mono/common/shared.py\\)"):
            input_branch.open_input(self.root / "mono" / "proj", self.state)
        self.assertEqual((self.branches(), self.state.exists()), (["main"], False))

    def test_a_checkout_of_the_users_on_a_branch_of_that_name_is_theirs(self):
        # Review finding A-16. The user checked an earlier run's input branch out in their own folder (its
        # state directory is gone). The name alone made that folder "the input worktree": it was written
        # into and committed to. Only a worktree with open_input's record beside it is one.
        git(self.root, "checkout", "-q", "-b", "nanolize/input-feedc0de")
        before = self.checkout()
        with self.assertRaisesRegex(ValueError, "state_root is needed"):
            input_branch.open_input(self.root)
        opened = input_branch.open_input(self.root, self.state)
        self.assertEqual((opened["status"], opened["base_branch"], opened["path"] != str(self.root)),
                         ("created", "nanolize/input-feedc0de", True))
        (self.root / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
        with self.assertRaisesRegex(ValueError, "commits only in an input worktree it made"):
            input_branch.commit_files(self.root, ["test_core.py"])
        (self.root / "test_core.py").unlink()
        self.assertEqual(self.checkout(), before)

    def test_the_worktree_that_is_there_is_found_whatever_the_users_folder_holds_by_then(self):
        # Review finding A-20. Nothing is made for a worktree that is there, so a user who went on working in
        # their folder is not refused for it; a second call names the worktree, and a commit there goes on.
        first = input_branch.open_input(self.root, self.state)
        (self.root / "core.py").write_text("def answer():\n    return 41  # work in progress\n")
        (self.root / "draft.py").write_text("IDEA = True\n")
        again = input_branch.open_input(self.root, self.state)
        self.assertEqual((again["status"], again["path"]), ("existing", first["path"]))
        self.assertEqual(self.branches(), ["main", first["branch"]])

    def test_a_worktree_that_a_job_runs_from_is_still_the_answer_and_takes_no_commit(self):
        # Review findings A-20 and G-10. What a run commits on the branch while a job runs or can be resumed
        # from the worktree would move that job's original under it. The first fix gave such a call a second
        # worktree, also when the job was the run's own: a host that asked again for the path after its Submit
        # got another repository than its review's. The worktree is the answer, the result names the job, and
        # nothing is committed there meanwhile.
        first = input_branch.open_input(self.root, self.state)
        tree = Path(first["path"])
        record = self.state / "jobs" / "jobs" / ("a" * 32)
        record.mkdir(parents=True)
        (record / "config.json").write_text(json.dumps({"root": first["path"]}))
        (record / "public.json").write_text(json.dumps({"status": "running"}))
        second = input_branch.open_input(self.root, self.state)
        self.assertEqual((second["status"], second["path"], second["in_use"]),
                         ("existing", first["path"], ["job " + "a" * 32 + " (running)"]))
        self.assertEqual(self.branches(), ["main", first["branch"]])
        (tree / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
        with self.assertRaisesRegex(ValueError, "A job still runs or can be resumed from this worktree \\(job " + "a" * 32
                                                + " \\(running\\)\\): a commit here would move its original"):
            input_branch.commit_files(tree, ["test_core.py"])
        self.assertEqual(git(tree, "rev-parse", "HEAD"), first["head"])
        # Once the job has ended and released what it held, the worktree is as any other.
        (record / "public.json").write_text(json.dumps({"status": "succeeded"}))
        again = input_branch.open_input(self.root, self.state)
        self.assertEqual((again["status"], "in_use" in again), ("existing", False))
        self.assertEqual(input_branch.commit_files(tree, ["test_core.py"])["committed"], ["test_core.py"])

    def test_a_state_inside_the_repository_is_refused_with_a_place_that_is_not(self):
        # Review finding G-12. For a project that is a directory of a larger repository the default working
        # root, beside the project's folder, lies in that repository: the refusal names the place beside its top.
        (self.root / "packages" / "tool").mkdir(parents=True)
        (self.root / "packages" / "tool" / "tool.py").write_text("def run():\n    return 1\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "A package")
        default = self.root / "packages" / "nanolize-runs" / "tool" / "state"
        with self.assertRaisesRegex(ValueError, "must be outside the repository.*Use one beside the repository's top "
                                                "level, such as " + str(self.base / "nanolize-runs" / "project" / "state")):
            input_branch.open_input(self.root / "packages" / "tool", default)
        opened = input_branch.open_input(self.root / "packages" / "tool", self.base / "nanolize-runs" / "project" / "state")
        self.assertEqual(opened["status"], "created")

    def test_a_call_whose_process_ended_after_git_made_the_worktree_is_found_by_the_next(self):
        # Review finding A-20. The record was written after Git had made the worktree: a process that ended in
        # between left a branch and a worktree that no later call found, and the next call made a second pair.
        script = ("import os, sys\nfrom nanolize import input_branch\nreal = input_branch.run_git\n"
                  "def ending(root, *arguments, **options):\n"
                  "    done = real(root, *arguments, **options)\n"
                  "    if arguments[:2] == ('worktree', 'add'):\n        os._exit(9)\n"
                  "    return done\n"
                  "input_branch.run_git = ending\ninput_branch.open_input(sys.argv[1], sys.argv[2])\n")
        died = subprocess.run([sys.executable, "-c", script, str(self.root), str(self.state)],
                              env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True)
        self.assertEqual(died.returncode, 9, died.stderr)
        [left] = [name for name in self.branches() if name != "main"]
        again = input_branch.open_input(self.root, self.state)
        self.assertEqual((again["status"], again["branch"], self.branches()), ("existing", left, ["main", left]))
        self.assertEqual(input_branch.close_input(again["path"])["status"], "closed")  # and it is nanolize's to remove
        # A call that ended before Git made anything leaves a record that names nothing: the next call clears it.
        stale = self.state / "input" / "0badc0de"
        stale.mkdir(parents=True)
        (stale / "input.json").write_text(json.dumps({
            "schema_version": 1, "operation": "input_branch", "id": "0badc0de", "repository": str(self.root),
            "base_commit": again["base_commit"], "base_branch": "main", "branch": "nanolize/input-0badc0de",
            "worktree": str(stale / "project")}))
        made = input_branch.open_input(self.root, self.state)
        self.assertEqual((made["status"], stale.exists()), ("created", False))

    def test_a_detached_checkout_gets_an_input_branch_too(self):
        git(self.root, "checkout", "-q", "--detach")
        opened = input_branch.open_input(self.root, self.state)
        self.assertEqual((opened["status"], opened["base_branch"], opened["base_commit"]),
                         ("created", None, git(self.root, "rev-parse", "HEAD")))
        self.assertEqual(git(self.root, "symbolic-ref", "-q", "HEAD", check=False), "")  # still detached


class CommitFilesTests(Fixture):
    def setUp(self):
        super().setUp()
        self.opened = input_branch.open_input(self.root, self.state)
        self.tree = Path(self.opened["path"])
        (self.tree / "tests").mkdir()
        (self.tree / "tests" / "test_core.py").write_text("from core import answer\n\n\ndef test_answer():\n    assert answer() == 42\n")

    def test_the_named_files_are_committed_on_the_input_branch_and_nothing_else(self):
        (self.tree / "notes.txt").write_text("not named\n")
        before = self.checkout()
        done = input_branch.commit_files(self.tree, ["tests/test_core.py"])
        self.assertEqual((done["branch"], done["committed"], done["commit_identity"]),
                         (self.opened["branch"], ["tests/test_core.py"], "owner"))
        self.assertEqual(git(self.tree, "log", "-1", "--format=%an <%ae>|%s|%H"),
                         "Owner <owner@example.test>|Add test files for a nanolize run|" + done["head"])
        self.assertEqual(git(self.tree, "show", "--name-only", "--format=", "HEAD"), "tests/test_core.py")
        self.assertEqual(git(self.tree, "status", "--porcelain"), "?? notes.txt")
        # The user's branch has no new commit, and their checkout is as it was.
        self.assertEqual(self.checkout(), before)
        self.assertEqual(git(self.root, "rev-list", "--count", "main"), "1")
        # Committed as it stands: a second call commits nothing.
        again = input_branch.commit_files(self.tree, ["tests/test_core.py"])
        self.assertEqual((again["committed"], again["head"], "commit_identity" in again), ([], done["head"], False))

    def test_one_call_opens_the_worktree_and_a_later_one_commits_what_was_written_there(self):
        result = input_branch.input_branch(self.root, self.state, commit=["tests/test_core.py"], message="Tests the user asked for")
        self.assertEqual((result["status"], result["path"], result["commit"]["committed"], result["head"]),
                         ("existing", str(self.tree), ["tests/test_core.py"], result["commit"]["head"]))
        self.assertEqual(git(self.tree, "log", "-1", "--format=%s"), "Tests the user asked for")
        self.assertEqual(input_branch.input_branch(self.tree)["status"], "current")

    def test_nothing_is_committed_on_a_branch_of_the_users(self):
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_core.py").write_text("def test_nothing():\n    pass\n")
        with self.assertRaisesRegex(ValueError, "commits only on an input branch of its own .*the checkout at this "
                                                "path is on main"):
            input_branch.commit_files(self.root, ["tests/test_core.py"])
        self.assertEqual((git(self.root, "rev-list", "--count", "main"), git(self.root, "status", "--porcelain")),
                         ("1", "?? tests/"))

    def test_a_file_an_ignore_rule_matches_is_committed_and_named(self):
        (self.tree / "built").mkdir()
        (self.tree / "built" / "test_generated.py").write_text("def test_generated():\n    pass\n")
        done = input_branch.commit_files(self.tree, ["built/test_generated.py", "tests/test_core.py"])
        self.assertEqual((done["committed"], done["ignored"]),
                         (["built/test_generated.py", "tests/test_core.py"], ["built/test_generated.py"]))
        self.assertEqual(git(self.tree, "status", "--porcelain"), "")

    def test_only_files_of_the_worktree_are_taken(self):
        for wrong in (["../outside.py"], ["/etc/passwd"], [".git/config"], ["tests"], ["missing.py"], [], "tests/test_core.py",
                      ["--all"], [7]):
            with self.subTest(files=wrong), self.assertRaises(ValueError):
                input_branch.commit_files(self.tree, wrong)
        with self.assertRaisesRegex(ValueError, "one printable line"):
            input_branch.commit_files(self.tree, ["tests/test_core.py"], message="two\nlines")
        self.assertEqual(git(self.tree, "rev-list", "--count", "HEAD"), "1")

    def test_where_no_identity_is_configured_the_commit_is_nanolizes_and_says_so(self):
        # An account without a configured identity: Git would make one up from the account's name and the
        # host's (or stop). The commit is nanolize's then, and the result says so.
        home = self.base / "home"
        home.mkdir()
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1",
                       "EMAIL": "account@machine.example.test"}
        for key in ("user.name", "user.email"):
            git(self.root, "config", "--unset", key)
        with mock.patch.dict(os.environ, environment, clear=True):
            done = input_branch.commit_files(self.tree, ["tests/test_core.py"])
        self.assertEqual((done["commit_identity"], done["commit_author"], done["commit_committer"]),
                         ("nanolize", "nanolize", "nanolize"))
        self.assertEqual(git(self.tree, "log", "-1", "--format=%an <%ae>|%cn <%ce>"),
                         "nanolize <nanolize@localhost>|nanolize <nanolize@localhost>")


class PrivacyTests(Fixture):
    """What a job is kept from when its original is the input worktree (review finding A-1).

    Everything that keeps a job's sessions and checks from "the original" was keyed on the job's
    repository, which used to be the folder the user works in. With the input worktree as the
    job's repository that folder was no longer private, though it holds the same source, the
    original's tests and, in its .git, the objects of every tree of the job."""

    def setUp(self):
        super().setUp()
        from nanolize import codex_boundary
        self.boundary = codex_boundary
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_core.py").write_text("from core import answer\n\n\ndef test_answer():\n    assert answer() == 42\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "A test")
        self.opened = input_branch.open_input(self.root, self.state)
        self.tree = Path(self.opened["path"])
        jobs = self.state / "jobs"
        (jobs / "jobs").mkdir(parents=True)
        (jobs / "registry.lock").write_text("")
        self.job = jobs / "jobs" / ("ab" * 16)
        (self.job / "authoring").mkdir(parents=True)

    def closed(self, rules, path):
        denied, path = [place for place, rule in rules.items() if rule == "deny"], os.path.realpath(path)
        return any(path == place or path.startswith(place + os.sep) for place in denied)

    def test_the_users_folder_is_private_to_a_job_that_runs_from_the_input_worktree(self):
        from nanolize import confinement
        boundary = self.boundary
        self.assertEqual(boundary.repository_of(self.root), [])  # the user's own folder, with its own repository
        self.assertEqual(boundary.repository_of(self.tree), [str(self.root), str(self.root / ".git")])
        private = boundary.private_paths({"job_dir": str(self.job), "root": str(self.tree)})
        self.assertIn(str(self.root), private)
        self.assertIn(str(self.tree), private)
        # An author's session: the user's tests and the object store are denied, as on the route where the
        # user's folder was the job's repository.
        rules = boundary.rules(str(self.job / "authoring"), [*private, *boundary.withheld()])
        old = boundary.rules(str(self.job / "authoring"), [
            *boundary.private_paths({"job_dir": str(self.job), "root": str(self.root)}), *boundary.withheld()])
        for path in (self.root / "tests" / "test_core.py", self.root / ".git", self.root / "core.py"):
            with self.subTest(path=path.name):
                self.assertEqual((self.closed(rules, path), self.closed(old, path)), (True, True))
        self.assertTrue(self.closed(rules, self.tree / "tests" / "test_core.py"))
        # The job's checks: the folder is among what their sandbox hides.
        self.assertIn(self.root, confinement.outermost([*map(confinement.real, private)]))
        # The draft job of a pair runs on a clone of its own; the main job's repository, and with it the
        # user's folder, are private to it as well.
        clone = self.base / "clone"
        clone.mkdir()
        paired = boundary.private_paths({"job_dir": str(self.job), "root": str(clone),
                                         "pair": {"role": "draft", "partner_root": str(self.tree)}})
        self.assertIn(str(self.root), paired)

    def test_a_project_below_the_top_of_the_repository_names_the_repository_too(self):
        (self.root / "packages" / "tool").mkdir(parents=True)
        (self.root / "packages" / "tool" / "tool.py").write_text("def run():\n    return 1\n")
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "A package")
        opened = input_branch.open_input(self.root / "packages" / "tool", self.state)
        self.assertEqual(self.boundary.repository_of(opened["path"]), [str(self.root), str(self.root / ".git")])
        self.assertIn(str(self.root), self.boundary.private_paths({"job_dir": str(self.job), "root": opened["path"]}))

    def test_the_folder_the_user_started_in_is_private_whatever_kind_of_checkout_it_is(self):
        # Review finding G-1. The fix of A-1 followed Git's links to the repository's main working tree: where
        # the user's folder is itself a linked worktree, a submodule's checkout or a checkout with a separate
        # Git directory, another folder (or none) became private and the user's folder, with the original's
        # tests, stayed open. The folder is the one nanolize's own record names, with the Git directory that
        # Git answers for it.
        boundary = self.boundary
        for label, folder, store, main in shapes(self.base):
            with self.subTest(folder=label):
                state = folder.parent / "state"
                opened = input_branch.open_input(folder, state)
                self.assertEqual(opened["repository"], str(folder))
                self.assertEqual(boundary.repository_of(opened["path"]), [str(folder), str(store)])
                job = state / "jobs" / "jobs" / ("ab" * 16)
                (job / "authoring").mkdir(parents=True)
                (state / "jobs" / "registry.lock").write_text("")
                private = boundary.private_paths({"job_dir": str(job), "root": opened["path"]})
                self.assertTrue({str(folder), str(store)} <= set(private), private)
                rules = boundary.rules(str(job / "authoring"), [*private, *boundary.withheld()])
                self.assertEqual((self.closed(rules, folder / "tests" / "test_core.py"), self.closed(rules, store / "HEAD")),
                                 (True, True))
                if main is not None:
                    # The repository's main working tree is another folder, which the run never touched: no
                    # private path is that folder or holds it (the rules themselves are no witness here: the
                    # fixture lies in the temporary directory, which a session's rules close whole).
                    self.assertFalse(any(str(main) == path or str(main).startswith(path + os.sep) for path in private))

    def test_relative_links_between_a_worktree_and_its_repository_change_nothing(self):
        # Review finding G-1 (d). Git 2.48 and later can write both links of a worktree as relative paths
        # (worktree.useRelativePaths): the back link was read against the current directory, so the worktree
        # was taken for no worktree and nothing beside it was private.
        from nanolize import git_view
        own = Path((self.tree / ".git").read_text().strip()[len("gitdir:"):].strip())
        (self.tree / ".git").write_text("gitdir: " + os.path.relpath(own, self.tree) + "\n")
        (own / "gitdir").write_text(os.path.relpath(self.tree / ".git", own) + "\n")
        self.assertEqual(git(self.tree, "rev-parse", "--abbrev-ref", "HEAD"), self.opened["branch"])  # Git reads them
        self.assertEqual(git_view.places(self.tree), (own.resolve(), (self.root / ".git").resolve()))
        self.assertEqual(self.boundary.repository_of(self.tree), [str(self.root), str(self.root / ".git")])

    def test_a_job_keeps_what_is_private_beside_its_original_in_its_configuration(self):
        # Recorded when the review starts, so that every later reader has it whatever became of the links
        # and of the record: a resumed job, a fork, the draft job of a pair, a call by hand.
        manifest = {"schema_version": 1, "name": "Tiny", "goal": "Answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "-c", "import core; print(core.answer())"],
             "capabilities": ["core"], "compare": "output"}]}
        runner = [sys.executable, "-c", "pass"]
        on_worktree = ExecutionController(self.tree, manifest, self.state / "jobs", allow_execution=True,
                                          strategy="fixed", runner_argv=runner)
        self.assertEqual(on_worktree._config["original_repository"], [str(self.root), str(self.root / ".git")])
        on_folder = ExecutionController(self.root, manifest, self.base / "other-state" / "jobs", allow_execution=True,
                                        strategy="fixed", runner_argv=runner)
        self.assertNotIn("original_repository", on_folder._config)  # the user's own folder: as it always was
        # A saved job's readers take the recorded paths, also once the record and the links say nothing.
        saved = {"job_dir": str(self.job), "root": str(self.base / "gone"), "original_repository": [str(self.root)]}
        (self.job / "config.json").write_text(json.dumps(saved))
        run = self.job / "facts" / "one" / "run"
        run.mkdir(parents=True)
        self.assertIn(str(self.root), self.boundary.of_run(run)[0])
        self.assertIn(str(self.root), self.boundary.private_paths(saved))

    def test_a_working_root_inside_the_repositorys_main_folder_is_not_private(self):
        # Review finding G-3. Claude Code keeps its worktrees in <repo>/.claude/worktrees/<name>, so the default
        # working root of a run there lies inside the repository's main working tree. The fix of A-1 made that
        # tree private, and every Submit refused the runner command, whose settings file lies in the working root.
        from nanolize import execution
        main = self.base / "nested" / "repo"
        main.mkdir(parents=True)
        for arguments in (["init", "-q", "--initial-branch=main"], ["commit", "-q", "--allow-empty", "-m", "first"]):
            git(main, "-c", "user.name=Owner", "-c", "user.email=owner@example.test", *arguments)
        folder = main / ".claude" / "worktrees" / "feat"
        folder.parent.mkdir(parents=True)
        git(main, "worktree", "add", "-q", "-b", "feat", str(folder))
        working = folder.parent / "nanolize-runs" / "feat"
        opened = input_branch.open_input(folder, working / "state")
        job = working / "state" / "jobs" / "jobs" / ("ab" * 16)
        (job / "worktree").mkdir(parents=True)
        (working / "state" / "jobs" / "registry.lock").write_text("")
        (working / "claude-runners.json").write_text("{}")
        argv = [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", str(working / "claude-runners.json")]
        for route, root in (("the user's folder", folder), ("the input worktree", opened["path"])):
            with self.subTest(review_on=route):
                config = {"job_dir": str(job), "root": str(root)}
                private = self.boundary.private_paths(config)
                self.assertNotIn(str(main), private)
                self.assertIn(str(main / ".git"), private)  # the objects of every tree of the job
                self.assertFalse(execution._runner_argv_exposes(argv, config, str(job / "worktree")))
                # What names the original or the user's folder is refused as it was.
                self.assertTrue(execution._runner_argv_exposes([*argv, str(folder / "core.py")], config, str(job / "worktree")))

    def test_an_environment_in_the_users_folder_stays_readable_for_the_roles_that_run_the_tests(self):
        # An owner's .venv in the folder they work in: the checks' interpreter. It stayed readable while the
        # folder was the job's repository, and does while the folder is private beside the input worktree.
        home = self.root / ".venv"
        (home / "bin").mkdir(parents=True)
        (home / "pyvenv.cfg").write_text("home = /usr/bin\n")
        (home / "bin" / "python").symlink_to(sys.executable)
        config = {"root": str(self.tree), "manifest": {"checks": [{"argv": [str(home / "bin" / "python"), "-m", "pytest"]}]}}
        self.assertEqual(self.boundary.check_environments(config), [str(home)])
        private = self.boundary.private_paths({"job_dir": str(self.job), "root": str(self.tree)})
        rules = self.boundary.rules(str(self.job / "authoring"), private, readable=[str(home)])
        self.assertEqual((self.closed(rules, home / "pyvenv.cfg"), self.closed(rules, self.root / "tests" / "test_core.py"),
                          self.closed(rules, self.root / ".git")), (False, True, True))

    def test_a_check_in_a_tree_of_the_job_reads_a_made_store_and_not_the_users_repository(self):
        # The repository of a job's worktree is the user's .git. A check's Git is given a made store in its
        # place where that repository is a private checkout's own (git_view), which it is again.
        from nanolize import confinement, git_view
        worktree = self.job / "worktree"
        git(self.tree, "worktree", "add", "-q", "--detach", str(worktree), "HEAD")
        private = self.boundary.private_paths({"job_dir": str(self.job), "root": str(self.tree)})
        hidden = confinement.outermost([*map(confinement.real, private)])
        shown, held = git_view.binds(worktree, private, hidden, hidden)
        self.addCleanup(git_view.release, held)
        self.assertTrue(held)
        store = (self.root / ".git").resolve()
        targets = [target for _, target in shown if confinement.under(target, [store]) is not None and target != store]
        self.assertTrue(targets)
        for source, target in shown:
            if confinement.under(target, [store]) is not None and "worktrees" not in target.parts:
                self.assertIsNone(confinement.under(source, [store]), (source, target))  # a made directory, not the user's
        # Review finding G-1: the same where the user's folder is a linked worktree, whose repository is a Git
        # directory that is private by itself, with no private folder around it.
        _, folder, common, _ = next(shapes(self.base))
        state = folder.parent / "state"
        opened = input_branch.open_input(folder, state)
        tree = state / "jobs" / "jobs" / ("ef" * 16) / "worktree"
        tree.parent.mkdir(parents=True)
        (state / "jobs" / "registry.lock").write_text("")
        git(opened["path"], "worktree", "add", "-q", "--detach", str(tree), "HEAD")
        private = self.boundary.private_paths({"job_dir": str(tree.parent), "root": opened["path"]})
        hidden = confinement.outermost([*map(confinement.real, private)])
        shown, held = git_view.binds(tree, private, hidden, hidden)
        self.addCleanup(git_view.release, held)
        self.assertTrue(held)
        self.assertTrue(all(confinement.under(source, [common.resolve()]) is None for source, target in shown
                            if confinement.under(target, [common.resolve()]) is not None and "worktrees" not in target.parts))


class SandboxedCheckTests(unittest.TestCase):
    """A check in a real sandbox, on a scene that lies where the sandbox shows the machine as it is
    (beside this file, under a name Git ignores): every sandbox replaces the temporary directory,
    so a scene there is hidden whatever the job names as private."""

    def setUp(self):
        from nanolize import check_sandbox
        here = Path(__file__).resolve().parent
        if check_sandbox.program() is None:
            self.skipTest("no sandbox program on this machine")
        if here.is_relative_to(os.path.realpath("/tmp")) or not os.access(here, os.W_OK):
            self.skipTest("these tests lie in the temporary directory, which every sandbox replaces")
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix=".nanolize-test-", dir=here))).resolve()
        self.root = self.base / "project"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    return 'the original, from the folder its user works in'\n")
        for arguments in (["init", "-q", "--initial-branch=main"], ["add", "."],
                          ["-c", "user.name=Owner", "-c", "user.email=owner@example.test", "commit", "-qm", "Original"]):
            git(self.root, *arguments)

    def test_a_check_on_a_candidate_does_not_import_the_original_from_the_users_folder(self):
        # Review findings A-1 and G-1. The owner's environment finds the project through a path entry that
        # points at their folder (a development-mode install). A check in a candidate's tree failed loudly for
        # it while that folder was the job's repository; with the input worktree as the repository it imported
        # the original and passed whatever the candidate held: first for every folder, then, after the first
        # fix, still for a folder that is a linked worktree or a submodule's checkout.
        from nanolize import check_sandbox, codex_boundary, confinement
        for label, folder, _, _ in (("a plain checkout", self.root, None, None), *shapes(self.base)):
            state = folder.parent / ("state-" + label.split()[-1])
            opened = input_branch.open_input(folder, state)
            job = state / "jobs" / "jobs" / ("cd" * 16)
            candidate = job / "candidate"
            (candidate / "src").mkdir(parents=True)
            (state / "jobs" / "registry.lock").write_text("")
            # The candidate keeps its module below src: only an environment's path entry finds a module "core".
            (candidate / "src" / "core.py").write_text("def answer():\n    return 'the candidate'\n")
            check = {"name": "who", "argv": [sys.executable, "-c", "import core; print(core.answer())"]}
            for route, root in (("the user's folder", folder), ("the input worktree", opened["path"])):
                private = codex_boundary.private_paths({"job_dir": str(job), "root": str(root)})
                with confinement.named(private):
                    command, env, done = check_sandbox.confine(candidate, check, {**os.environ, "PYTHONPATH": str(folder)})
                    ran = subprocess.run(command, env=env, capture_output=True, text=True, cwd=str(candidate))
                    done()
                with self.subTest(folder=label, job_repository=route):
                    self.assertNotEqual(ran.returncode, 0, ran.stdout)
                    self.assertIn("No module named 'core'", ran.stderr)


class DescribeTests(Fixture):
    def test_what_a_review_says_of_the_input_branch_it_runs_from(self):
        # The host's last report has to say where the added test files are: on which branch, and which files.
        self.assertIsNone(input_branch.describe(self.root))  # the user's checkout is on no input branch
        opened = input_branch.open_input(self.root, self.state)
        tree = Path(opened["path"])
        base = git(self.root, "rev-parse", "HEAD")
        self.assertEqual(input_branch.describe(tree), {
            "branch": opened["branch"], "worktree": str(tree), "path": str(tree), "head": base, "base_commit": base,
            "base_branch": "main", "repository": str(self.root), "commits": 0, "files": [], "files_total": 0})
        (tree / "tests").mkdir()
        (tree / "tests" / "test_core.py").write_text("def test_nothing():\n    pass\n")
        (tree / "core.py").write_text("def answer():\n    return 42\n")  # not committed: no file of the branch
        head = input_branch.commit_files(tree, ["tests/test_core.py"])["head"]
        told = input_branch.describe(tree)
        self.assertEqual((told["head"], told["commits"], told["files"], told["files_total"], told["base_commit"]),
                         (head, 1, ["tests/test_core.py"], 1, base))
        # A branch of that name that somebody made by hand has no record: what Git says of it, and no more.
        other = self.base / "by-hand"
        git(self.root, "worktree", "add", "-q", "-b", "nanolize/input-feedc0de", str(other), "HEAD")
        self.assertEqual(input_branch.describe(other), {"branch": "nanolize/input-feedc0de", "worktree": str(other),
                                                        "path": str(other), "head": base})


class CloseInputTests(Fixture):
    """Removing an input worktree again. Before, nothing did: Git does not delete a branch that a
    worktree has checked out, and a worktree stayed in the state directory after every run."""

    def setUp(self):
        super().setUp()
        self.opened = input_branch.open_input(self.root, self.state)
        self.tree = Path(self.opened["path"])
        (self.tree / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
        self.head = input_branch.commit_files(self.tree, ["test_core.py"])["head"]

    def worktrees(self):
        return sorted(line.split()[0] for line in git(self.root, "worktree", "list").splitlines())

    def job(self, name, root, **public):
        directory = self.state / "jobs" / "jobs" / name
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps({"job_id": name, "root": str(root)}))
        (directory / "public.json").write_text(json.dumps({"job_id": name, **public}))
        return directory

    def review(self, name, pid, status="ready", **owner):
        directory = self.state / "reviews" / name
        directory.mkdir(parents=True)
        (directory / "process.json").write_text(json.dumps({"pid": pid, "status": status}))
        (directory / "owner.json").write_text(json.dumps({"owner_profile": "p", **owner}))
        return directory

    def test_the_worktree_goes_and_the_branch_stays_with_what_was_committed_on_it(self):
        (self.tree / "run.log").write_text("a build's product, which an ignore rule matches\n")
        before = self.checkout()
        closed = input_branch.close_input(self.tree)
        self.assertEqual(closed, {"schema_version": 1, "operation": "input_branch_close", "status": "closed",
                                  "worktree": str(self.tree), "worktree_removed": True, "branch": self.opened["branch"],
                                  "head": self.head, "branch_deleted": False, "repository": str(self.root)})
        self.assertFalse(self.tree.exists())
        # The record stays, marked: the jobs of the state name the worktree as their repository, and a reset
        # of the repository reads from it which repository that was and which branch nanolize made (G-2).
        kept = json.loads((self.tree.parent / "input.json").read_text())
        self.assertEqual((kept["closed"], kept["head"], kept["branch"], kept["repository"]),
                         (True, self.head, self.opened["branch"], str(self.root)))
        self.assertEqual(self.worktrees(), [str(self.root)])
        # The branch is in the user's repository with the commit that was made on it; their checkout is as it was.
        self.assertEqual((self.branches(), git(self.root, "rev-parse", self.opened["branch"])),
                         (["main", self.opened["branch"]], self.head))
        self.assertIn("test_core.py", git(self.root, "ls-tree", "--name-only", self.opened["branch"]).split())
        self.assertEqual(self.checkout(), before)
        # Git deletes the branch now, should the owner want that; and a new run opens a new one.
        again = input_branch.open_input(self.root, self.state)
        self.assertEqual((again["status"], again["branch"] != self.opened["branch"]), ("created", True))

    def test_from_the_users_checkout_the_state_names_the_worktree_when_it_holds_one(self):
        with self.assertRaisesRegex(ValueError, "on no input branch: give the input worktree's own path, or state_root"):
            input_branch.close_input(self.root)
        with self.assertRaisesRegex(ValueError, "holds no input worktree of this repository"):
            input_branch.close_input(self.root, self.base / "another-state")
        (self.root / "core.py").write_text("def answer():\n    return 42\n")
        git(self.root, "commit", "-qam", "Shorter")
        later = input_branch.open_input(self.root, self.state)
        with self.assertRaisesRegex(ValueError, "holds 2 input worktrees of this repository: name the one to remove"):
            input_branch.close_input(self.root, self.state)
        self.assertEqual(input_branch.close_input(later["path"])["branch"], later["branch"])
        closed = input_branch.close_input(self.root, self.state)  # one is left: the state names it
        self.assertEqual((closed["branch"], closed["worktree_removed"]), (self.opened["branch"], True))
        self.assertEqual(self.worktrees(), [str(self.root)])

    def test_the_branch_goes_only_when_asked_and_the_result_says_where_its_commit_is(self):
        closed = input_branch.close_input(self.tree, delete_branch=True)
        self.assertEqual((closed["branch_deleted"], closed["head"], closed["held_elsewhere"]), (True, self.head, False))
        self.assertEqual(self.branches(), ["main"])
        # No branch holds the commit any more; while Git has it, the command of the docstring brings it back.
        git(self.root, "branch", closed["branch"], closed["head"])
        self.assertEqual(git(self.root, "rev-parse", closed["branch"]), self.head)

    def test_a_result_branch_that_starts_from_the_input_branch_still_holds_its_commits(self):
        git(self.root, "branch", "codex/nanolize-result", self.head)
        closed = input_branch.close_input(self.tree, delete_branch=True)
        self.assertEqual((closed["branch_deleted"], closed["held_elsewhere"]), (True, True))
        self.assertIn("test_core.py", git(self.root, "ls-tree", "--name-only", "codex/nanolize-result").split())

    def test_what_is_in_no_commit_stops_the_removal_unless_it_is_let_go(self):
        (self.tree / "notes.py").write_text("WRITTEN = True\n")
        (self.tree / "core.py").write_text("def answer():\n    return 41\n")
        with self.assertRaisesRegex(ValueError, "holds changes or files that are in no commit \\(core.py, notes.py\\), "
                                                "and removing it would delete them"):
            input_branch.close_input(self.tree)
        self.assertTrue((self.tree / "notes.py").is_file())
        self.assertEqual(self.worktrees(), sorted([str(self.root), str(self.tree)]))
        closed = input_branch.close_input(self.tree, force=True)
        self.assertEqual((closed["worktree_removed"], self.tree.exists(), self.branches()),
                         (True, False, ["main", self.opened["branch"]]))

    def test_only_a_worktree_and_a_branch_of_nanolizes_own_are_touched(self):
        # A worktree somebody made by hand on a branch of that name: no record lies beside it.
        other = self.base / "by-hand"
        git(self.root, "worktree", "add", "-q", "-b", "nanolize/input-feedc0de", str(other), "HEAD")
        with self.assertRaisesRegex(ValueError, "nanolize did not make it"):
            input_branch.close_input(other, delete_branch=True)
        # A record that names another worktree, or lies in a folder that is not named by its id, is none.
        record = self.tree.parent / "input.json"
        saved = json.loads(record.read_text())
        for wrong in ({"worktree": str(other)}, {"branch": "main"}, {"branch": "nanolize/input-feedc0de"},
                      {"id": "00000000"}, {"operation": "something_else"}):
            record.write_text(json.dumps({**saved, **wrong}))
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "nanolize did not make it"):
                input_branch.close_input(self.tree)
        record.write_text(json.dumps(saved))
        # The worktree was put on another branch by hand: it is no input worktree any more.
        git(self.tree, "checkout", "-q", "-b", "mine")
        with self.assertRaisesRegex(ValueError, "on no input branch"):
            input_branch.close_input(self.tree)
        with self.assertRaisesRegex(ValueError, "no longer on " + self.opened["branch"]):
            input_branch.close_input(self.root, self.state)
        self.assertEqual(self.worktrees(), sorted([str(self.root), str(self.tree), str(other)]))
        self.assertEqual(self.branches(), sorted(["main", "mine", "nanolize/input-feedc0de", self.opened["branch"]]))
        for wrong in ({"delete_branch": "yes"}, {"force": 1}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "must be true or false"):
                input_branch.close_input(self.tree, **wrong)

    def test_a_job_or_a_review_that_still_needs_the_worktree_stops_the_removal(self):
        elsewhere = self.base / "elsewhere"
        elsewhere.mkdir()
        self.job("a" * 32, self.tree, status="running")
        self.job("b" * 32, self.tree, status="completed_with_gaps", resume_available=True)
        self.job("c" * 32, self.tree, status="succeeded", cleanup_pending=True)
        self.job("d" * 32, self.tree, status="paused")
        self.job("e" * 32, self.tree, status="succeeded", resume_available=False, cleanup_pending=False)  # ended
        self.job("f" * 32, elsewhere, status="running")  # a job of another repository
        (self.state / "jobs" / "jobs" / "broken").mkdir()  # no job: nothing of it can be read
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        self.review("1" * 32, os.getpid(), root=str(self.tree))
        self.review("2" * 32, os.getpid())  # an earlier version's record: it does not say on which repository
        self.review("3" * 32, os.getpid(), root=str(elsewhere))
        self.review("4" * 32, gone.pid, root=str(self.tree))  # its service is gone
        self.review("5" * 32, os.getpid(), status="stopped", root=str(self.tree))
        # Review finding G-7. A fork is a job with the same original (job_debug.fork keeps it beside the jobs),
        # and a review whose record names another machine cannot be judged by this machine's processes.
        fork = self.state / "jobs" / "forks" / ("a" * 32 + "-fork-0123abcd")
        fork.mkdir(parents=True)
        (fork / "config.json").write_text(json.dumps({"root": str(self.tree)}))
        (fork / "public.json").write_text(json.dumps({"status": "paused"}))
        from nanolize.execution_backends import machine
        other = {**machine(), "hostname": "another-node", "boot_id": "0" * 8, "pid_namespace": "pid:[1]"}
        elsewhere = self.review("6" * 32, gone.pid, root=str(self.tree))
        (elsewhere / "process.json").write_text(json.dumps({"pid": gone.pid, "status": "ready", "machine": other}))
        here = self.review("7" * 32, gone.pid, root=str(self.tree))  # this machine's, and its process is gone
        (here / "process.json").write_text(json.dumps({"pid": gone.pid, "status": "ready", "machine": machine()}))
        self.assertEqual(input_branch.users(self.tree, self.state), [
            "job " + "a" * 32 + "-fork-0123abcd (paused)",
            "job " + "a" * 32 + " (running)", "job " + "b" * 32 + " (completed_with_gaps, can be resumed)",
            "job " + "c" * 32 + " (succeeded, its resources are not released)", "job " + "d" * 32 + " (paused)",
            "review " + "1" * 32 + " (running)",
            "review " + "2" * 32 + " (running; its record does not say on which repository)",
            "review " + "6" * 32 + " (running on another machine)"])
        with self.assertRaisesRegex(ValueError, "The input worktree is still needed: job " + "a" * 32 + "-fork-0123abcd "
                                                "\\(paused\\); job " + "a" * 32 + " \\(running\\); "
                                                ".*cleanup_execution_job.*stop_execution_review"):
            input_branch.close_input(self.tree, force=True, delete_branch=True)
        self.assertEqual((self.tree.is_dir(), self.branches()), (True, ["main", self.opened["branch"]]))
        # Once they have ended, the worktree goes.
        for name in "abcd":
            (self.state / "jobs" / "jobs" / (name * 32) / "public.json").write_text(json.dumps({"status": "cancelled"}))
        (fork / "public.json").write_text(json.dumps({"status": "cancelled"}))
        for name in "126":
            (self.state / "reviews" / (name * 32) / "process.json").write_text(json.dumps({"pid": os.getpid(), "status": "stopped"}))
        self.assertEqual(input_branch.users(self.tree, self.state), [])
        self.assertEqual(input_branch.close_input(self.tree)["status"], "closed")

    def test_a_job_that_can_be_resumed_keeps_the_worktree_until_it_is_given_up(self):
        # Review finding G-8. A cancelled or failed job with a checkpoint can be resumed for good, and a
        # resume starts from the worktree: the removal was refused for ever, with advice (let the job end,
        # release its resources) that did not apply to a job that had ended and held nothing.
        self.job("b" * 32, self.tree, status="cancelled", resume_available=True)
        self.job("c" * 32, self.tree, status="running")
        with self.assertRaisesRegex(ValueError, "job " + "b" * 32 + " \\(cancelled, can be resumed\\).*A job that has "
                                                "ended and can be resumed keeps the worktree until the call says that "
                                                "it is not resumed \\(give_up, --give-up\\)"):
            input_branch.close_input(self.tree)
        # Giving up is of the jobs that have ended: one that still runs is not given up by it.
        with self.assertRaisesRegex(ValueError, "still needed: job " + "c" * 32 + " \\(running\\)\\."):
            input_branch.close_input(self.tree, give_up=True)
        (self.state / "jobs" / "jobs" / ("c" * 32) / "public.json").write_text(json.dumps({"status": "succeeded"}))
        closed = input_branch.close_input(self.tree, give_up=True)
        self.assertEqual((closed["status"], closed["given_up"], closed["branch_deleted"]), ("closed", ["b" * 32], False))
        self.assertFalse(self.tree.exists())

    def test_what_a_run_itself_leaves_in_the_worktree_does_not_stop_its_removal(self):
        # Review finding G-9. In a repository that ignores nothing, the evidence nanolize keeps in the tree
        # and the bytecode of a test run were "files in no commit": the host was told to commit them or to
        # force, and force also lets a test file go that it wrote and did not commit.
        for name in (".nanolize/evidence/evidence-1.json", "pkg/__pycache__/mod.cpython-311.pyc", ".pytest_cache/v/cache/lastfailed"):
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text("left by the run\n")
        (self.tree / "test_more.py").write_text("assert True\n")
        with self.assertRaisesRegex(ValueError, "in no commit \\(test_more.py\\), and removing it would delete them"):
            input_branch.close_input(self.tree)
        self.assertEqual(input_branch.commit_files(self.tree, ["test_more.py"])["committed"], ["test_more.py"])
        closed = input_branch.close_input(self.tree)
        self.assertEqual((closed["worktree_removed"], self.tree.exists()), (True, False))
        self.assertIn("test_more.py", git(self.root, "ls-tree", "--name-only", self.opened["branch"]).split())

    def test_a_worktree_whose_folder_is_gone_is_cleared_from_the_repository(self):
        # The state directory was cleared by hand: Git still lists the worktree, and so keeps the branch from
        # being deleted. Git's record of this one worktree goes, and no other's.
        import shutil
        other = self.base / "the-users-own"
        git(self.root, "worktree", "add", "-q", "-b", "theirs", str(other), "HEAD")
        shutil.rmtree(other)  # a worktree of the user's whose folder is away: its record is theirs to prune
        shutil.rmtree(self.tree)
        closed = input_branch.close_input(self.root, self.state)
        self.assertEqual((closed["status"], closed["worktree_removed"], closed["branch_deleted"]), ("closed", False, False))
        self.assertEqual(self.worktrees(), sorted([str(self.root), str(other)]))
        self.assertEqual(self.branches(), sorted(["main", "theirs", self.opened["branch"]]))
        self.assertTrue(json.loads((self.tree.parent / "input.json").read_text())["closed"])


class InterfaceTests(Fixture):
    def test_the_command_and_the_tool_open_the_branch_and_commit_on_it(self):
        from nanolize import mcp_server
        from nanolize.cli import main
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.assertEqual(main(["input-branch", str(self.root), "--state-root", str(self.state)]), 0)
        opened = json.loads(printed.getvalue())
        self.assertEqual((opened["operation"], opened["status"], opened["base_branch"]), ("input_branch", "created", "main"))
        tree = Path(opened["path"])
        (tree / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
        told = mcp_server.open_input_branch(str(tree), commit=["test_core.py"], message="A test the user asked for")
        self.assertEqual((told["status"], told["commit"]["committed"], told["commit"]["branch"]),
                         ("current", ["test_core.py"], opened["branch"]))
        self.assertEqual(git(tree, "log", "-1", "--format=%s"), "A test the user asked for")
        # A refusal reaches the tool's caller as an error that says why.
        with self.assertRaisesRegex(Exception, "ValueError: commit names a path that is no file of the input worktree"):
            mcp_server.open_input_branch(str(tree), commit=["missing.py"])
        with self.assertRaisesRegex(Exception, "ValueError: state_root is needed"):
            mcp_server.open_input_branch(str(self.root))
        self.assertEqual(git(self.root, "rev-list", "--count", "main"), "1")
        # The same tool and command remove the worktree again; the branch stays unless it is asked for.
        for wrong, said in (({"close": True, "commit": ["test_core.py"]}, "commits nothing"),
                            ({"delete_branch": True}, "belong to close"), ({"force": True}, "belong to close"),
                            ({"close": "yes"}, "close must be true or false")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, said):
                input_branch.input_branch(str(tree), **wrong)
        # The removal is a tool of its own, marked as one that deletes: the tool that opens the branch is the
        # first call of every run, and stays one a host's approval policy need not ask about.
        import inspect
        from nanolize.operations import OPERATIONS
        self.assertEqual(list(inspect.signature(mcp_server.open_input_branch).parameters),
                         ["path", "state_root", "commit", "message"])
        self.assertEqual((OPERATIONS["open_input_branch"]["annotations"]["destructiveHint"],
                          OPERATIONS["close_input_branch"]["annotations"]["destructiveHint"]), (False, True))
        closed = mcp_server.close_input_branch(str(tree))
        self.assertEqual((closed["operation"], closed["worktree_removed"], closed["branch_deleted"], tree.exists()),
                         ("input_branch_close", True, False, False))
        again = input_branch.open_input(self.root, self.state)
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.assertEqual(main(["input-branch", again["path"], "--close", "--delete-branch"]), 0)
        closed = json.loads(printed.getvalue())
        self.assertEqual((closed["branch"], closed["branch_deleted"]), (again["branch"], True))
        self.assertEqual(self.branches(), sorted(["main", opened["branch"]]))


class JobFromTheInputWorktreeTests(Fixture):
    def test_a_review_and_a_job_start_from_the_input_worktree_and_the_users_branch_gets_no_commit(self):
        (self.root / "scratch.log").write_text("the user's own ignored file\n")
        before = self.checkout()
        opened = input_branch.input_branch(self.root, self.state)
        tree = Path(opened["path"])
        # The repository had no test: the host writes one in the worktree and has it committed there.
        (tree / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        added = input_branch.input_branch(tree, commit=["test_core.py"])
        manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"}]}
        runner = self.base / "runner.py"
        runner.write_text("from pathlib import Path\nimport sys,time\nsys.stdin.read()\np=Path(sys.argv[1])\n"
                          "time.sleep(.2)\n(p/'extra.py').unlink(missing_ok=True)\n"
                          "(p/'core.py').write_text('def answer():\\n    return 42\\n')\n")
        # On the user's checkout the manifest's check has nothing to run from; in the worktree it has.
        controller = ExecutionController(tree, manifest, self.state / "jobs", allow_execution=True, strategy="fixed",
                                         runner_argv=[sys.executable, str(runner), "{worktree}"],
                                         check_executor={"kind": "local"})  # the checks run here: no scheduler is asked
        self.assertEqual(controller.plan["git_head"], added["head"])
        job = controller.submit({"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"],
                                 "retain_percent": 50, "locked": [], "excluded": ["extra"]}, "input-branch-job-0001",
                                operation_contract_digest=controller.operation_contract_digest)
        deadline = time.monotonic() + 300
        record = controller.status(job["job_id"])
        while record["status"] not in ENDED and time.monotonic() < deadline:
            time.sleep(.2)
            record = controller.status(job["job_id"])
        self.assertEqual(record["status"], "completed_with_gaps", record.get("events", [])[-3:])
        # The user's checkout and branch: as before the run. Beside it: the input branch and the result branch.
        self.assertEqual(self.checkout(), before)
        self.assertEqual(self.branches(), sorted(["main", opened["branch"], record["branch"]]))
        self.assertEqual(git(self.root, "ls-tree", "-r", "--name-only", "main").split(), [".gitignore", "core.py", "extra.py"])
        # The result branch starts from the input branch: the rewritten code with the test that was added there.
        self.assertEqual(git(self.root, "merge-base", record["branch"], opened["branch"]), added["head"])
        self.assertIn("test_core.py", git(self.root, "ls-tree", "-r", "--name-only", record["branch"]).split())
        # Jobs of the repository take turns on one lock, whichever worktree they were started from.
        self.assertEqual(Path(controller._config["active_lock"]), self.root / ".git" / "nanolize-execution.lock")
        # After the delivery the input worktree is removed once the job has released what it held; the input
        # branch and the result branch stay, and the result branch still holds the test.
        if input_branch.users(tree, self.state):
            with self.assertRaisesRegex(ValueError, "still needed: job " + job["job_id"]):
                input_branch.close_input(tree)
            controller.cleanup(job["job_id"])
        self.assertEqual(input_branch.users(tree, self.state), [])
        closed = input_branch.close_input(tree)
        self.assertEqual((closed["worktree_removed"], closed["branch_deleted"], tree.exists()), (True, False, False))
        self.assertEqual(self.branches(), sorted(["main", opened["branch"], record["branch"]]))
        self.assertIn("test_core.py", git(self.root, "ls-tree", "-r", "--name-only", record["branch"]).split())
        self.assertEqual(self.checkout(), before)

    def test_the_second_clone_of_a_pair_is_made_from_the_input_worktree(self):
        opened = input_branch.open_input(self.root, self.state)
        tree = Path(opened["path"])
        (tree / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        head = input_branch.commit_files(tree, ["test_core.py"])["head"]
        clone = pair.clone(tree, head, self.state)
        self.addCleanup(pair.discard, clone)
        self.assertEqual((clone.name, git(clone, "rev-parse", "HEAD")), ("project", head))
        self.assertTrue((clone / "test_core.py").is_file())


if __name__ == "__main__":
    unittest.main()
