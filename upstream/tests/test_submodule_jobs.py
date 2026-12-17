# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job holds of the Git submodules of its original, beside the whole jobs of tests/test_execution.py:
what a delivery says of the entries, what a keep list that names a submodule is answered, and the copy
an installation is built in."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from nanolize import capabilities, execution, graph_contract, repository, rewrite, workflow
from nanolize.job_tools import deliver

IDENT = ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false"]


class Project(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "project"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "pkg" / "core.py").write_text("def f():\n    return 1\n")
        (self.root / "third_party").mkdir()
        (self.root / "third_party" / "notes.txt").write_text("beside the submodules\n")
        self.git("init", "-q", "-b", "main")
        self.commit("Base")
        self.pins = {name: self.submodule(name) for name in ("third_party/library", "third_party/other")}
        self.original = self.git("rev-parse", "HEAD")

    def git(self, *arguments, cwd=None):
        return subprocess.run(["git", *IDENT, *arguments], cwd=cwd or self.root, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, message):
        self.git("add", "--all")
        self.git("commit", "-qm", message)

    def submodule(self, name):
        """An entry for a submodule at ``name``, as a clone has it that did not fetch it: an empty directory."""
        pinned = self.git("rev-parse", "HEAD")
        self.git("update-index", "--add", "--cacheinfo", "160000," + pinned + "," + name)
        self.git("commit", "-qm", "A submodule at " + name)
        (self.root / name).mkdir(parents=True)
        return pinned


class DeliveredEntriesTests(Project):
    def test_a_delivery_that_holds_every_entry_says_so(self):
        (self.root / "pkg" / "core.py").write_text("def f():\n    return 2\n")
        self.commit("A candidate")
        self.assertEqual(deliver.submodules_held(self.root, self.original, "HEAD"),
                         {"original": 2, "delivered": 2, "gone": [], "moved": [], "added": []})

    def test_an_entry_that_is_gone_moved_or_new_is_named(self):
        self.git("rm", "-q", "--cached", "third_party/library")
        self.git("update-index", "--cacheinfo", "160000," + self.original + ",third_party/other")
        self.git("update-index", "--add", "--cacheinfo", "160000," + self.original + ",mine")
        self.git("commit", "-qm", "A candidate that is not the original's in its submodules")
        self.assertEqual(deliver.submodules_held(self.root, self.original, "HEAD"),
                         {"original": 2, "delivered": 0, "gone": ["third_party/library"], "moved": ["third_party/other"],
                          "added": ["mine"]})

    def test_commits_without_a_submodule_have_nothing_to_say(self):
        first = self.git("rev-list", "--max-parents=0", "HEAD")
        self.assertIsNone(deliver.submodules_held(self.root, first, first))


    def test_a_delivery_whose_entries_are_not_the_originals_is_refused(self):
        def committed(commit):
            ctx = SimpleNamespace(worktree=self.root, config={"base_commit": self.original}, state=None)
            checkpoint = {"candidate_tree": {"head": commit, "tracked_clean": True, "files": {}}}
            with mock.patch.object(deliver.ledger, "candidates", return_value=[{"id": "candidate-1", "commit": commit}]):
                return deliver._committed(ctx, checkpoint, "candidate-1")

        (self.root / "pkg" / "core.py").write_text("def f():\n    return 2\n")
        self.commit("A candidate that holds both entries")
        kept = self.git("rev-parse", "HEAD")
        self.assertEqual(committed(kept), kept)
        self.git("rm", "-q", "--cached", "third_party/library")
        self.git("update-index", "--cacheinfo", "160000," + self.original + ",third_party/other")
        self.git("commit", "-qm", "A candidate without one entry and with the other at another commit")
        with self.assertRaisesRegex(execution.CheckpointInvalid,
                                    r"The Git submodules of candidate-1 are not the original's \(no entry for: "
                                    r"third_party/library; kept at another commit: third_party/other\); nothing is "
                                    r"delivered"):
            committed(self.git("rev-parse", "HEAD"))


class GitAnswerTests(Project):
    """A Git that gives no answer is not "no submodule" for a job's steps."""

    def silent(self, failure):
        asked = repository.run_git

        def run(root, *arguments, **options):
            if arguments[0] in ("ls-files", "ls-tree"):
                if isinstance(failure, BaseException):
                    raise failure
                return SimpleNamespace(returncode=failure, stdout=b"", stderr=b"")
            return asked(root, *arguments, **options)
        return mock.patch.object(repository, "run_git", run)

    def test_a_step_of_a_job_is_refused_with_the_reason_where_git_gives_no_answer(self):
        for failure, words in ((subprocess.TimeoutExpired(["git"], 60), "it did not answer within 60 seconds"),
                               (OSError(5, "Input/output error"), "OSError"), (128, "failed")):
            with self.subTest(words), self.silent(failure):
                self.assertEqual(repository.submodule_entries(self.root), {})  # for a reader that only chooses words
                for asked in (lambda: repository.submodule_entries(self.root, strict=True),
                              lambda: repository.submodule_entries(self.root, self.original, strict=True),
                              lambda: repository.empty_submodules(self.root),
                              lambda: deliver.submodules_held(self.root, self.original, "HEAD")):
                    with self.assertRaisesRegex(RuntimeError, "Git did not say which submodules .*" + words):
                        asked()
                # Integration does not go on to remove the directories and write the drafts into them.
                drafts = self.base / "drafts"
                drafts.mkdir(exist_ok=True)
                (drafts / "core.py").write_text("VALUE = 1\n")
                with self.assertRaisesRegex(RuntimeError, "Git did not say which submodules"):
                    rewrite.integrate(drafts, self.root, set())
                self.assertTrue((self.root / "third_party" / "library").is_dir())
                self.assertTrue((self.root / "pkg" / "core.py").is_file())

    def test_a_plain_directory_holds_no_submodule_and_that_is_an_answer(self):
        plain = self.base / "plain"
        plain.mkdir()
        self.assertEqual(repository.submodule_entries(plain, strict=True), {})
        self.assertEqual(repository.empty_submodules(plain), [])

    def test_a_git_that_fails_on_every_command_is_no_plain_directory(self):
        # Before: the question "is this a repository" was Git's, so a Git that failed on it too (a
        # configuration it cannot read) read as a plain directory, which has no submodule.
        def broken(root, *arguments, **options):
            if "--stage" in arguments:
                self.assertTrue(options.get("plain_words"))  # what Git says there is read in its own words
            return SimpleNamespace(returncode=128, stdout=b"", stderr=b"fatal: bad config line 1 in file .git/config")
        with mock.patch.object(repository, "run_git", broken):
            self.assertEqual(repository.submodule_entries(self.root), {})
            with self.assertRaisesRegex(repository.GitUnanswered, "git ls-files failed"):
                repository.submodule_entries(self.root, strict=True)
            with self.assertRaises(repository.GitUnanswered):
                rewrite.integrate(self.base, self.root, set())
        self.assertTrue((self.root / "third_party" / "library").is_dir())

    def test_a_plain_directory_on_a_file_system_of_its_own_holds_no_submodule_either(self):
        # Git looks for a repository no further up than the mount point of the file system a directory lies on,
        # and says that in other words than where it looked up to the top. Before: only the words for the top
        # were known, so of a plain directory on a file system with no repository above it (a mount of its own,
        # a temporary directory kept in memory) a job's step was told that Git did not say.
        def saying(words):
            def run(root, *arguments, **options):
                return SimpleNamespace(returncode=128, stdout=b"", stderr=words)
            return mock.patch.object(repository, "run_git", run)
        plain = self.base / "plain"
        plain.mkdir()
        with saying(b"fatal: not a git repository (or any parent up to mount point /mnt)\n"
                    b"Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n"):
            self.assertEqual(repository.submodule_entries(plain, strict=True), {})
            self.assertEqual(repository.submodule_entries(plain), {})
            self.assertEqual(repository.empty_submodules(plain), [])
        # Every other failure with that status is still no answer: a repository whose Git directory is not there
        # is no plain directory, though Git begins its sentence alike, and neither is one of another owner.
        for words in (b"fatal: not a git repository: /mnt/elsewhere/.git/modules/library\n",
                      b"fatal: detected dubious ownership in repository at '/mnt/project'\n", b""):
            with self.subTest(words), saying(words):
                self.assertEqual(repository.submodule_entries(plain), {})
                with self.assertRaisesRegex(repository.GitUnanswered, "git ls-files failed"):
                    repository.submodule_entries(plain, strict=True)
                with self.assertRaises(repository.GitUnanswered):
                    repository.empty_submodules(plain)

    def test_a_save_is_refused_before_it_changes_anything_where_git_does_not_answer(self):
        from nanolize.job_tools import Refused, authoring
        ctx = SimpleNamespace(config={}, job_dir=self.base / "job", worktree=self.root, checkpoint={"frozen_hashes": {}})
        with self.silent(subprocess.TimeoutExpired(["git"], 60)):
            with self.assertRaisesRegex(Refused, "The drafts were not saved as a candidate: Git did not say which "
                                                 "submodules the tree holds .* Nothing was changed"):
                authoring.save(ctx, "author", "a reason")
        self.assertFalse((self.base / "job").exists())


class IntegrationTests(Project):
    def drafts(self, files):
        drafts = self.base / "drafts"
        for name, text in files.items():
            (drafts / name).parent.mkdir(parents=True, exist_ok=True)
            (drafts / name).write_text(text)
        return drafts

    def test_a_draft_that_is_a_file_where_a_folder_holds_a_submodule_goes_back_to_its_author(self):
        # Before: the draft passed, the write met the folder the submodule's directory keeps there and
        # raised IsADirectoryError after the candidate's files were gone, and no rejection reached the author.
        drafts = self.drafts({"pkg/core.py": "VALUE = 1\n", "third_party": "a file, where the original has a folder\n"})
        with self.assertRaises(rewrite.GeneratedOutputRejected) as refused:
            rewrite.integrate(drafts, self.root, set())
        self.assertEqual(refused.exception.reasons, {"submodule_path": ["third_party"]})
        self.assertIn("third_party (a file where the folder of the submodule at third_party/library is)",
                      str(refused.exception))
        # Refused before anything of the candidate was touched.
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual((self.root / "pkg" / "core.py").read_text(), "def f():\n    return 1\n")

    def test_an_authors_own_gitmodules_is_left_out_only_where_the_original_has_submodules(self):
        own = "[submodule \"mine\"]\n\tpath = mine\n\turl = ../mine.git\n"
        drafts = self.drafts({"pkg/core.py": "VALUE = 1\n", ".gitmodules": own})
        integrated = rewrite.integrate(drafts, self.root, set())
        self.assertIn(".gitmodules", integrated["ignored_generated_files"])
        self.assertFalse((self.root / ".gitmodules").exists())  # this fixture's entries come without the file
        # A repository without a submodule is integrated as it always was: the file is the author's.
        other = self.base / "other"
        (other / "pkg").mkdir(parents=True)
        (other / "pkg" / "core.py").write_text("def f():\n    return 1\n")
        self.git("init", "-q", "-b", "main", cwd=other)
        self.git("add", "--all", cwd=other)
        self.git("commit", "-qm", "Base", cwd=other)
        integrated = rewrite.integrate(drafts, other, set())
        self.assertNotIn(".gitmodules", integrated["ignored_generated_files"])
        self.assertEqual((other / ".gitmodules").read_text(), own)


class GitmodulesTests(Project):
    def protected(self):
        snapshot = repository.collect_snapshot(self.root)
        return rewrite.protected_files(self.root, None, {}, original={
            "snapshot": snapshot, "checks": [], "verification_inputs": {}})

    def test_gitmodules_is_the_verifiers_where_the_original_has_submodules_and_only_there(self):
        (self.root / ".gitmodules").write_text('[submodule "library"]\n\tpath = third_party/library\n\turl = ../library.git\n')
        self.commit("The file that names the submodules")
        self.assertIn(".gitmodules", self.protected())
        # A .gitmodules that names no entry of the commit is a file like any other, as the author is told.
        for name in self.pins:
            self.git("rm", "-q", "--cached", name)
        self.commit("Without the entries")
        self.assertNotIn(".gitmodules", self.protected())


class RewindTests(Project):
    @unittest.skipIf(os.geteuid() == 0, "an account that may list every directory")
    def test_a_submodule_directory_that_may_not_be_listed_is_emptied_too(self):
        directory = self.root / "third_party" / "library"
        (directory / "deep").mkdir()
        (directory / "deep" / "left.py").write_text("VALUE = 2\n")
        (directory / "deep").chmod(0)
        directory.chmod(0)
        self.addCleanup(lambda: [path.chmod(0o755) for path in (directory, directory / "deep") if path.is_dir()])
        self.assertEqual(repository.empty_submodules(self.root), ["third_party/library"])  # before: PermissionError
        self.assertEqual(list(directory.iterdir()), [])
        self.assertEqual(execution._candidate_tree(self.root)["files"]["third_party/library"],
                         {"kind": "gitlink", "commit": self.pins["third_party/library"]})

    def test_a_directory_that_cannot_be_emptied_is_a_refusal_that_names_it(self):
        (self.root / "third_party" / "library" / "left.py").write_text("VALUE = 2\n")
        with mock.patch.object(repository.os, "chmod", side_effect=PermissionError(1, "Operation not permitted")):
            with self.assertRaisesRegex(RuntimeError, "The directory of the Git submodule third_party/library could "
                                                      "not be made the empty directory .*Operation not permitted"):
                repository.empty_submodules(self.root)


class KeepListTests(Project):
    def kept(self, keep):
        return graph_contract._kept(self.root, repository.collect_snapshot(self.root), keep, None, set())

    def test_a_keep_list_that_names_a_submodule_is_told_that_its_entry_is_kept_anyway(self):
        for named, words in (("third_party/library", "names the path of the Git submodule third_party/library"),
                             ("third_party/library/lib.py", "names a path inside the Git submodule third_party/library")):
            with self.subTest(named):
                found = self.kept([named])  # before: refused as a path that matches no file
                self.assertEqual(found["files"], {})
                self.assertEqual(len(found["notes"]), 1)
                self.assertIn(words, found["notes"][0])
                self.assertIn("keep the submodule's entry at the commit the original pins it at", found["notes"][0])

    def test_a_folder_that_holds_submodules_keeps_the_files_beside_them_and_names_them(self):
        found = self.kept(["third_party"])
        self.assertEqual(sorted(found["files"]), ["third_party/notes.txt"])
        self.assertEqual(len(found["notes"]), 1)  # before: no word of the submodules
        self.assertIn("Below third_party, 2 Git submodules are not among the kept files (third_party/library, "
                      "third_party/other)", found["notes"][0])
        # A folder that holds nothing but submodules keeps nothing, and is no typing error.
        self.git("rm", "-q", "third_party/notes.txt")
        self.commit("Only the submodules")
        found = self.kept(["third_party"])
        self.assertEqual((found["files"], len(found["notes"])), ({}, 1))
        with self.assertRaisesRegex(ValueError, "matches no file of the original"):
            self.kept(["third_parti"])  # which a path that names nothing still is

    def test_a_manifest_that_carries_a_submodule_is_refused_in_its_own_words(self):
        snapshot = repository.collect_snapshot(self.root)
        for name, words in (("third_party/library", "names the Git submodule third_party/library\\."),
                            ("third_party/library/lib.py", "names a path inside the Git submodule third_party/library: "
                                                           "third_party/library/lib\\.py\\.")):
            with self.subTest(name):
                for refuse in (lambda: capabilities._carry([name], self.root),
                               lambda: capabilities._carried_in(snapshot, [name])):
                    with self.assertRaisesRegex(ValueError, "Manifest carry " + words + " A submodule is no file .* "
                                                            "leave the path out of carry"):
                        refuse()
        # Any other path that is no file is refused as it was.
        with self.assertRaisesRegex(ValueError, "names no ordinary file of the original: pkg/gone.py"):
            capabilities._carry(["pkg/gone.py"], self.root)
        with self.assertRaisesRegex(ValueError, "names no ordinary file of the reviewed original"):
            capabilities._carried_in(snapshot, ["pkg/gone.py"])


class InstallationCopyTests(Project):
    def test_the_copy_an_installation_is_built_in_holds_the_empty_directory_of_each_submodule(self):
        scratch = self.base / "scratch"
        scratch.mkdir()
        copy, _, head = workflow._installation_copy(self.root, scratch)
        self.assertEqual(head, self.original)
        for name in self.pins:
            self.assertEqual(list((copy / name).iterdir()), [])
        # Before, the directories were missing and Git called both entries deleted: a build that asks Git
        # whether its tree is clean (a version derived from the commit) was told that it is not.
        self.assertEqual(self.git("status", "--porcelain", cwd=copy), "")


if __name__ == "__main__":
    unittest.main()
