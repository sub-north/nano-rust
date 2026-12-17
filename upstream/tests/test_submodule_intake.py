# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The intake of a repository that holds Git submodules: what a snapshot says of each state of a
submodule entry, what the source check and the binding hold of one that is not fetched, what the input
branch says before anything is prepared, the two limits on a snapshot's files and a Git that does not
answer in time."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from nanolize import input_branch, repository, understanding

IDENT = ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false"]


class Project(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "project"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "tests").mkdir()
        (self.root / "pkg" / "core.py").write_text("def f():\n    return 1\n")
        (self.root / "tests" / "test_core.py").write_text("from pkg.core import f\n\ndef test_f():\n    assert f() == 1\n")
        self.git("init", "-q", "-b", "main")
        self.commit("Base")

    def git(self, *arguments, cwd=None):
        return subprocess.run(["git", *IDENT, *arguments], cwd=cwd or self.root, check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(self, message):
        self.git("add", "--all")
        self.git("commit", "-qm", message)

    def submodule(self, name, state="empty"):
        """A submodule entry at ``name`` pinned at this repository's own commit, and what the checkout
        holds there: the ``empty`` directory of one that was not fetched, a ``populated`` one, nothing
        (``missing``), a file in its place (``replaced``) or a directory that cannot be listed
        (``unreadable``). Returns the commit it is pinned at."""
        pinned = self.git("rev-parse", "HEAD")
        self.git("update-index", "--add", "--cacheinfo", "160000," + pinned + "," + name)
        self.git("commit", "-qm", "A submodule at " + name)
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if state == "replaced":
            path.write_text("a file where the commit holds a submodule\n")
        elif state != "missing":
            path.mkdir()
        if state == "populated":
            (path / "lib.py").write_text("VALUE = 1\n")
        if state == "unreadable":
            path.chmod(0)
            self.addCleanup(lambda: path.chmod(0o755) if path.is_dir() else None)  # so that the folder can go
        return pinned

    def snapshot(self):
        return repository.collect_snapshot(self.root, analyze=False)

    def refusal(self):
        """The reason and the words the source check refuses the checkout with, or None."""
        try:
            understanding._clean_source(self.root, self.snapshot())
        except understanding.SourceRefusal as refused:
            return refused.code, str(refused)
        return None

    def about(self, snapshot, name):
        return [(finding["code"], finding["blocking"]) for finding in snapshot["findings"] if finding["path"] == name]


class SubmoduleStateTests(Project):
    def test_a_submodule_that_is_not_fetched_is_noted_wherever_it_lies(self):
        # Beside the source, among the tests and below a directory that is never inspected alike.
        for name in ("third_party/lib", "tests/data/lib", "external/deep/lib", "vendor/lib"):
            with self.subTest(name):
                pinned = self.submodule(name)
                snapshot = self.snapshot()
                self.assertTrue(snapshot["complete"], snapshot["warnings"])
                self.assertEqual(repository.stops_every_reader(snapshot), [])
                self.assertEqual(self.about(snapshot, name), [("submodule", False)])
                self.assertEqual(snapshot["submodules"][name], pinned)
                self.assertNotIn(name, snapshot["files"])  # no file of the snapshot, and no byte of one is read
                self.assertTrue(any(name in line and "not fetched" in line for line in repository.note_lines(snapshot)))
                self.assertIsNone(self.refusal())

    def test_a_repository_without_a_submodule_has_the_snapshot_it_had(self):
        self.assertNotIn("submodules", self.snapshot())

    def test_every_other_state_of_a_submodule_stops_every_reader_with_its_own_words(self):
        said = {"populated": ("submodule_checked_out", "checked out here"), "missing": ("missing", "is missing"),
                "replaced": ("not_regular", "A file or a link lies where"),
                "unreadable": ("unreadable", "Cannot list the directory")}
        for state, (code, words) in said.items():
            if state == "unreadable" and os.geteuid() == 0:
                continue  # an account that may list every directory
            for place in ("third_party", "tests/data"):
                with self.subTest(state=state, place=place):
                    name = place + "/" + state
                    self.submodule(name, state)
                    snapshot = self.snapshot()
                    self.assertEqual(self.about(snapshot, name), [(code, True)])
                    stops = [finding for finding in repository.stops_every_reader(snapshot) if finding["path"] == name]
                    self.assertIn(words, stops[0]["message"])
                    self.assertNotIn(name, snapshot.get("submodules", {}))
                    # Taken out again, so that the next state is the only thing wrong with the checkout.
                    if state == "unreadable":
                        (self.root / name).chmod(0o755)
                    self.git("rm", "-q", "--cached", name)
                    self.commit("Without " + name)
                    subprocess.run(["rm", "-rf", str(self.root / name)], check=True)

    def test_the_source_check_names_a_submodule_that_is_checked_out_and_leaves_other_states_to_the_snapshot(self):
        self.submodule("third_party/lib", "populated")
        code, words = self.refusal()
        self.assertEqual(code, "source_submodule")
        self.assertIn("that is checked out", words)
        (self.root / "third_party" / "lib" / "lib.py").unlink()
        self.assertIsNone(self.refusal())  # emptied, as `git submodule deinit` leaves it
        (self.root / "third_party" / "lib").rmdir()
        code, words = self.refusal()
        self.assertEqual(code, "source_incomplete")  # not "checked out": the directory is gone
        self.assertNotIn("checked out", words)

    def test_another_state_below_a_directory_that_is_never_inspected_is_left_out_with_it_and_said(self):
        # As before, nothing below vendor/ is looked at, so a checkout that main accepts is not refused for
        # what lies there. But an entry of the commit is not passed over in silence: each is noted.
        (self.base / "outside").mkdir()
        for state, words in (("populated", "it is checked out here"), ("missing", "its directory is missing"),
                             ("replaced", "a file or a link lies in its place"), ("link", "a file or a link lies")):
            with self.subTest(state):
                name = "vendor/" + state
                self.submodule(name, "missing" if state == "link" else state)
                if state == "link":  # a link to a directory outside the repository, where the commit holds a submodule
                    (self.root / name).symlink_to(self.base / "outside")
                snapshot = self.snapshot()
                self.assertTrue(snapshot["complete"], snapshot["warnings"])
                self.assertEqual(self.about(snapshot, name), [("submodule_left_out", False)])
                self.assertIn(words, next(finding["message"] for finding in snapshot["findings"] if finding["path"] == name))
                self.assertNotIn(name, snapshot.get("submodules", {}))
                self.assertTrue(any(name in line and "left out" in line for line in repository.note_lines(snapshot)))
                self.assertIsNone(self.refusal())
                self.git("rm", "-q", "--cached", name)
                self.commit("Without " + name)
                subprocess.run(["rm", "-rf", str(self.root / name)], check=True)

    def test_a_submodule_moved_to_another_commit_in_the_index_is_a_change(self):
        self.submodule("third_party/lib")
        self.git("update-index", "--cacheinfo", "160000," + self.git("rev-parse", "HEAD") + ",third_party/lib")
        code, words = self.refusal()
        self.assertEqual(code, "source_modified")
        self.assertIn("uncommitted changes: third_party/lib", words)


class BindingTests(Project):
    def binding(self):
        snapshot = self.snapshot()
        return snapshot, understanding._binding(snapshot, understanding._clean_source(self.root, snapshot))

    def test_a_binding_holds_the_commit_of_each_submodule_beside_the_files(self):
        _, before = self.binding()
        self.assertEqual(set(before), {"git_head", "files", "content_sha256"})  # as it always was, without one
        pinned = self.submodule("third_party/lib")
        self.submodule("tests/data/lib")  # among the tests: bound as little as a test file is
        self.submodule("vendor/lib")      # below a directory that is never inspected: neither
        _, bound = self.binding()
        self.assertEqual(bound["submodules"], {"third_party/lib": pinned})
        # The files and their digest say nothing of a submodule: an index built before is still the files'.
        self.assertEqual((bound["files"], bound["content_sha256"]), (before["files"], before["content_sha256"]))

    def test_a_commit_that_only_moves_a_submodule_makes_the_binding_stale(self):
        self.submodule("third_party/lib")
        snapshot, bound = self.binding()
        block = {"source": bound}
        self.assertEqual(understanding.validate_understanding_source(self.root, block, snapshot)["status"], "current")
        self.git("update-index", "--cacheinfo", "160000," + self.git("rev-parse", "HEAD") + ",third_party/lib")
        self.git("commit", "-qm", "The submodule at another commit")
        with self.assertRaisesRegex(ValueError, "stale: .*the commit a submodule is kept at"):
            understanding.validate_understanding_source(self.root, block)

    def test_the_validator_of_a_block_takes_the_pins_and_refuses_what_is_no_pin(self):
        pinned = self.submodule("third_party/lib")
        _, bound = self.binding()

        def checked(source):
            block = {"schema_version": 2, "provider": understanding.PROVIDER, "review_status": "owner_reviewed",
                     "behavior_verified": False, "graph_sha256": "0" * 64, "ownership_sha256": "0" * 64,
                     "tool": {"version": "1.0.0", "extraction_version": "1"}, "source": source, "nodes": [],
                     "relations": [], "diagnostics": [],
                     "coverage": {"source_files": 0, "mapped_source_files": 0, "unmapped_source_files": 0,
                                  "unindexed_source_files": 0}}
            return understanding.normalize_understanding(block, [])

        checked(bound)
        for pins in ({}, {"third_party/lib": "not a commit"}, {"../outside": pinned}, [pinned]):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                checked({**bound, "submodules": pins})


class InputBranchTests(Project):
    def test_the_input_branch_says_at_once_that_a_review_can_start(self):
        # The user's folder has the submodule fetched; the worktree a run uses holds it empty.
        self.submodule("third_party/lib", "populated")
        with mock.patch.object(input_branch, "collect_snapshot", wraps=input_branch.collect_snapshot) as taken:
            opened = input_branch.open_input(self.root, self.base / "state")
        self.assertEqual((opened["status"], opened["review_refusal"]), ("created", ""))
        self.assertNotIn("next_step", opened)
        self.assertNotIn("may_stop_a_selection", opened)
        self.assertEqual(list((Path(opened["path"]) / "third_party" / "lib").iterdir()), [])
        # One snapshot, of the worktree: the user's folder is asked of Git alone.
        self.assertEqual([call.args[0] for call in taken.call_args_list], [opened["path"]])
        again = input_branch.open_input(self.root, self.base / "state")
        self.assertEqual((again["status"], again["review_refusal"]), ("existing", ""))
        current = input_branch.open_input(opened["path"])
        self.assertEqual((current["status"], current["review_refusal"]), ("current", ""))

    def test_the_input_branch_names_what_no_review_starts_for(self):
        (self.base / "outside.py").write_text("VALUE = 1\n")
        (self.root / "pkg" / "outside.py").symlink_to(self.base / "outside.py")  # a link that leaves the repository
        (self.root / "tests" / "data.txt").symlink_to("nowhere.txt")  # among the tests: every selection uses it
        self.commit("Two links no review starts for")
        opened = input_branch.open_input(self.root, self.base / "state")
        self.assertIn("pkg/outside.py", opened["review_refusal"])
        self.assertIn("tests/data.txt", opened["review_refusal"])
        self.assertIn("stop here, before the test environment is prepared", opened["next_step"])

    def test_a_finding_that_stops_only_a_selection_is_named_and_does_not_stop_the_run(self):
        (self.root / "pkg" / "gone.py").symlink_to("nowhere.py")  # among the source: a manifest may leave it out
        self.commit("A link among the source that leads nowhere")
        opened = input_branch.open_input(self.root, self.base / "state")
        self.assertEqual(opened["review_refusal"], "")
        self.assertNotIn("next_step", opened)
        self.assertEqual(len(opened["may_stop_a_selection"]), 1)
        self.assertIn("pkg/gone.py", opened["may_stop_a_selection"][0])

    def test_a_worktree_that_cannot_be_read_is_not_left_behind(self):
        with mock.patch.object(input_branch, "collect_snapshot", side_effect=ValueError("Cannot enumerate Git working tree")):
            with self.assertRaisesRegex(ValueError, "Cannot enumerate"):
                input_branch.open_input(self.root, self.base / "state")
        self.assertEqual(self.git("branch", "--list", "nanolize/input-*"), "")
        self.assertEqual(len(self.git("worktree", "list", "--porcelain").split("\n\n")), 1)
        self.assertEqual(list((self.base / "state" / "input").iterdir()), [])
        # And the next call makes one, with nothing of the first in its way.
        self.assertEqual(input_branch.open_input(self.root, self.base / "state")["status"], "created")

    def test_a_source_file_in_no_commit_is_found_without_reading_the_folder(self):
        (self.root / "pkg" / "new.py").write_text("VALUE = 2\n")
        (self.root / "notes.txt").write_text("not source, not a test, not a dependency file\n")
        (self.root / "vendor").mkdir()
        (self.root / "vendor" / "kept.py").write_text("VALUE = 3\n")  # below a directory that is never inspected
        with mock.patch.object(input_branch, "collect_snapshot") as taken:
            with self.assertRaisesRegex(ValueError, r"in no commit: pkg/new\.py\."):
                input_branch.open_input(self.root, self.base / "state")
        taken.assert_not_called()
        # A name is Git's own, to the byte: one that begins with a space is not shortened.
        (self.root / "pkg" / "new.py").unlink()
        (self.root / " lead.py").write_text("VALUE = 4\n")
        self.assertEqual(input_branch._uncommitted(self.root), [" lead.py"])


class LimitTests(Project):
    def documents(self, number):
        (self.root / "docs").mkdir()
        for index in range(number):
            (self.root / "docs" / ("page%02d.md" % index)).write_text("# page\n")
        self.commit("%d documents" % number)

    def limits(self, files, entries):
        return mock.patch.multiple(repository, MAX_FILES=files, MAX_ENTRIES=entries)

    def test_the_file_limit_counts_what_a_snapshot_reads_and_a_wider_one_everything(self):
        self.documents(30)
        with self.limits(5, 40):
            snapshot = self.snapshot()  # 2 files looked at, 32 in all
            self.assertTrue(snapshot["complete"], snapshot["warnings"])
            self.assertEqual(len(snapshot["files"]), 32)
        with self.limits(1, 40):  # a second source or test file is one too many
            self.assertEqual([finding["code"] for finding in repository.stops_every_reader(self.snapshot())], ["file_limit"])
        with self.limits(5, 20):  # more files in all than the wider limit
            self.assertEqual([finding["code"] for finding in repository.stops_every_reader(self.snapshot())], ["file_limit"])

    def test_a_binding_of_what_such_a_snapshot_holds_is_one_its_validator_takes(self):
        self.documents(30)
        with self.limits(5, 40), mock.patch.multiple(understanding, MAX_FILES=5, MAX_ENTRIES=40):
            snapshot = self.snapshot()
            bound = understanding._binding(snapshot, understanding._clean_source(self.root, snapshot))
            self.assertEqual(len(bound["files"]), 31)  # every file that is no test, the documents among them
            block = {"schema_version": 2, "provider": understanding.PROVIDER, "review_status": "owner_reviewed",
                     "behavior_verified": False, "graph_sha256": "0" * 64, "ownership_sha256": "0" * 64,
                     "tool": {"version": "1.0.0", "extraction_version": "1"}, "source": bound, "nodes": [],
                     "relations": [], "diagnostics": [],
                     "coverage": {"source_files": 0, "mapped_source_files": 0, "unmapped_source_files": 0,
                                  "unindexed_source_files": 0}}
            self.assertEqual(understanding.normalize_understanding(block, [])["source"], bound)
            with mock.patch.object(understanding, "MAX_ENTRIES", 30), self.assertRaisesRegex(ValueError, "file binding"):
                understanding.normalize_understanding(block, [])


class ExportTests(Project):
    def test_an_exported_commit_holds_the_empty_directory_of_each_submodule(self):
        # As a checkout that did not fetch it and as `git archive`: a check that looks whether the
        # directory is empty finds in an export what it finds in the checkout.
        self.submodule("third_party/lib")
        self.submodule("tests/data/lib")
        export = self.base / "export"
        export.mkdir()
        repository.write_commit_tree(self.root, "HEAD", export)
        for name in ("third_party/lib", "tests/data/lib"):
            self.assertEqual(list((export / name).iterdir()), [])
        self.assertEqual(sorted(str(path.relative_to(export)) for path in export.rglob("*") if path.is_file()),
                         ["pkg/core.py", "tests/test_core.py"])
        self.assertEqual(repository.submodule_entries(self.root, "HEAD"), repository.submodule_entries(self.root))
        self.assertEqual(repository.submodule_entries(export), {})  # a plain directory: Git has nothing to say


class GitTimeoutTests(Project):
    def test_a_working_tree_git_does_not_list_in_time_is_a_finding_with_its_reason(self):
        asked = repository.run_git

        def slow(root, *arguments, **options):
            if "ls-files" in arguments:
                raise subprocess.TimeoutExpired(["git", *arguments], options.get("timeout"))
            return asked(root, *arguments, **options)

        with mock.patch.object(repository, "run_git", slow):
            snapshot = self.snapshot()
        self.assertFalse(snapshot["complete"])
        self.assertEqual(snapshot["files"], {})
        stops = repository.stops_every_reader(snapshot)
        self.assertEqual([finding["code"] for finding in stops], ["unlisted"])
        self.assertRegex(stops[0]["message"], r"Git did not answer `git ls-files` within \d+ seconds, so no file")
        # A reader that would conclude something from a file's absence can ask: nothing is known of this tree.
        self.assertTrue(repository.unlisted(snapshot))
        self.assertFalse(repository.unlisted(self.snapshot()))

    def test_a_git_that_does_not_say_in_time_whether_a_repository_is_here_is_a_finding_too(self):
        with mock.patch.object(repository, "run_git", side_effect=subprocess.TimeoutExpired(["git"], 20)):
            snapshot = self.snapshot()  # before the change this raised, and so did every caller
        self.assertEqual((snapshot["complete"], snapshot["files"], snapshot["git_head"]), (False, {}, None))
        stops = repository.stops_every_reader(snapshot)
        self.assertEqual([finding["code"] for finding in stops], ["unlisted"])
        self.assertRegex(stops[0]["message"], r"Git did not answer `git rev-parse` within 20 seconds, so it is not known")
        code, _ = self.refusal_of(snapshot)
        self.assertEqual(code, "source_incomplete")

    def refusal_of(self, snapshot):
        try:
            understanding._clean_source(self.root, snapshot)
        except understanding.SourceRefusal as refused:
            return refused.code, str(refused)
        return None, ""

    def test_the_input_branch_answers_with_the_reason_where_git_is_too_slow_for_its_snapshot(self):
        opened = input_branch.open_input(self.root, self.base / "state")
        self.assertEqual(opened["review_refusal"], "")
        # A later call for the same worktree, on a file system that has become slow: an answer, not an error.
        with mock.patch.object(repository, "run_git", side_effect=subprocess.TimeoutExpired(["git"], 20)):
            again = input_branch.open_input(self.root, self.base / "state")
        self.assertEqual(again["status"], "existing")
        self.assertIn("Git did not answer `git rev-parse` within 20 seconds", again["review_refusal"])
        self.assertIn("stop here", again["next_step"])


if __name__ == "__main__":
    unittest.main()
