# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task snapshots keep a directory symlink that stays inside the repository as the link it is.

Field report (requests): the repository tracks ``tests/certs/mtls/client/ca -> ../../expired/ca``, a
directory link inside the repository. The task snapshot refused it ("Task snapshots cannot isolate a
submodule, directory symlink or special file"), so task effort ended unsupported_repository_layout
without a task. Links that leave the repository, submodules and special files stay refused.

A later report of the same repository: the tracked text is ``../../expired/ca/``, with a slash at its
end, and that spelling was still refused ("... whose text is not a plain relative path"). Slashes at
the end of a link's text are part of no step; the copy's link keeps them.
"""
import hashlib
import os
from pathlib import Path
import shutil
import unittest

import test_effort as fixture
from nanolize import effort

LINK = "tests/certs/mtls/client/ca"


class DirectoryLinkTests(fixture.EffortScenario):
    def setUp(self):
        super().setUp()
        self.commit_original()  # a Git repository, as the reported one: Git lists what is inventoried

    def layout(self, text="../../expired/ca", commit=True, root=None):
        """The reported layout: a tracked directory link to a sibling directory of certificates."""
        root = root or self.original
        (root / "tests/certs/expired/ca").mkdir(parents=True)
        (root / "tests/certs/expired/ca/ca.crt").write_text("certificate\n")
        (root / "tests/certs/mtls/client").mkdir(parents=True)
        (root / LINK).symlink_to(text, target_is_directory=True)
        if commit and root == self.original:
            self.commit_original()

    def measured_on_both_sides(self, link, name):
        """Measure the original (a Git repository) and the smaller copy (a plain directory), which
        both hold the directory link ``link``: what every session saw of it, as (its role, whether
        on the original, the link's text, the content of ``name`` behind the link)."""
        seen = []

        def look(call):
            workspace = Path(call["workspace"])
            seen.append((call["role"], call["original"], os.readlink(workspace / link), (workspace / link / name).read_text()))
        self.solve = self.judge = look
        self.assertEqual(self.measure(runs=1)["status"], "measured")
        self.assertEqual(self.measure(self.smaller, runs=1)["status"], "measured")
        return seen

    def copies(self):
        """The frozen snapshot of the original and a task workspace copied from it, with the manifest."""
        source, workspace = self.base / "snapshot", self.base / "workspace"
        manifest = effort._snapshot(self.original, source)
        effort._copy_snapshot(source, workspace, manifest)
        return manifest, source, workspace

    def test_a_directory_link_inside_the_repository_is_copied_as_the_link_it_is(self):
        self.layout()
        # Before: TaskSnapshotUnsupported "Task snapshots cannot isolate a submodule, directory symlink or special file".
        manifest, source, workspace = self.copies()
        entry = manifest["files"][LINK]
        self.assertEqual((entry["link"], entry["bytes"], entry["executable"]), ("../../expired/ca", 16, False))
        self.assertIn("tests/certs/expired/ca/ca.crt", manifest["files"])  # the target's files, where they are
        self.assertFalse(any(name.startswith(LINK + "/") for name in manifest["files"]))  # and not twice
        for copy in (source, workspace):
            self.assertTrue((copy / LINK).is_symlink())
            self.assertEqual(os.readlink(copy / LINK), "../../expired/ca")  # its text preserved
            self.assertEqual((copy / LINK / "ca.crt").read_text(), "certificate\n")
            self.assertTrue((copy / LINK).resolve().is_relative_to(copy.resolve()))
        self.assertEqual(effort._files(source), manifest["files"])
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_directory_without_git_inventories_the_same_link(self):
        self.layout(commit=False)
        tracked = effort._files(self.original)[LINK]
        plain = self.base / "plain"
        effort._snapshot(self.original, plain)  # a plain directory: walked, not listed by Git
        self.assertEqual(effort._files(plain)[LINK], tracked)

    def test_a_directory_link_that_leaves_the_repository_stays_refused(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "ca.crt").write_text("secret\n")
        for text in (str(outside), "../../../../../outside"):
            with self.subTest(text=text):
                self.layout(text)
                with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy holds a link that leads out of it: " + LINK + " -> "):
                    effort._files(self.original)
                (self.original / LINK).unlink()
                for path in sorted((self.original / "tests").rglob("*"), reverse=True):
                    path.unlink() if path.is_file() else path.rmdir()

    def test_a_directory_link_a_copy_could_not_resolve_stays_refused(self):
        # An absolute path into the repository names the original, not the copy; a path that leaves the
        # repository on its way back in resolves only under the original's own directory name.
        for text in (str(self.original / "tests/certs/expired/ca"),
                     "../../../../../" + self.original.name + "/tests/certs/expired/ca"):
            with self.subTest(text=text):
                self.layout(text, commit=False)
                self.assertTrue((self.original / LINK / "ca.crt").is_file())
                with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link .+ -> "):
                    effort._files(self.original)
                (self.original / LINK).unlink()
                for path in sorted((self.original / "tests").rglob("*"), reverse=True):
                    path.unlink() if path.is_file() else path.rmdir()

    def test_a_directory_link_to_a_directory_the_snapshot_does_not_copy_stays_refused(self):
        (self.original / "node_modules/pkg").mkdir(parents=True)  # never copied (effort.SKIP)
        (self.original / "node_modules/pkg/index.js").write_text("x\n")
        (self.original / "vendor_link").symlink_to("node_modules/pkg", target_is_directory=True)
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link .+ -> "):
            effort._files(self.original)
        (self.original / "vendor_link").unlink()
        (self.original / "empty").mkdir()  # holds no file, so no copy has it
        (self.original / "empty_link").symlink_to("empty", target_is_directory=True)
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link .+ -> "):
            effort._files(self.original)

    def dist(self, text, *directories, root=None):
        """dist/current -> ``text`` beside dist/v1 (a link that no test file lies behind), with the
        extra ``directories`` under dist/."""
        root = root or self.original
        (root / "dist/v1").mkdir(parents=True)
        (root / "dist/v1/app.js").write_text("app\n")
        for name in directories:
            (root / "dist" / name).mkdir()
        (root / "dist/current").symlink_to(text, target_is_directory=True)

    def test_a_link_text_that_is_not_in_its_own_canonical_form_stays_refused(self):
        # Each ends at dist/v1 here, on a way a copy does not have: through a directory that holds no file
        # (empty), one no snapshot copies (node_modules), or a spelling whose steps are not the directories it names.
        # A slash at the end changes none of these (it is no step: the next test).
        for text, directories in (("empty/../v1", ["empty"]), ("node_modules/../v1", ["node_modules"]),
                                  ("./v1", []), ("v1/.", []), ("v1/../v1", []), ("..//dist/v1", []),
                                  ("empty/../v1/", ["empty"]), ("./v1/", []), ("v1/./", []), ("v1/../v1/", []),
                                  ("..//dist/v1/", []), ("v1//./", [])):
            with self.subTest(text=text):
                self.dist(text, *directories)
                self.assertTrue((self.original / "dist/current/app.js").is_file())
                # Before: admitted, and the copy's link dangled (BenchmarkIntegrityError in _snapshot).
                with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link .+ -> "):
                    effort._files(self.original)
                shutil.rmtree(self.original / "dist")
        self.dist("../dist/v1")  # canonical, and every step is a directory of the copy: kept
        self.assertEqual(effort._files(self.original)["dist/current"]["link"], "../dist/v1")

    def test_slashes_at_the_end_of_a_link_text_are_no_step_and_stay_in_the_copys_text(self):
        # Before: TaskSnapshotUnsupported "... whose text is not a plain relative path" for each ("v1/" was
        # among the refused spellings of the test above). The target is the directory the text without them names.
        for text in ("v1/", "v1//", "../dist/v1/"):
            with self.subTest(text=text):
                self.dist(text)
                self.assertEqual(os.readlink(self.original / "dist/current"), text)
                manifest, source, workspace = self.copies()
                entry = manifest["files"]["dist/current"]
                self.assertEqual((entry["link"], entry["bytes"]), (text, len(text)))
                self.assertNotEqual(entry["sha256"], effort._directory_link(text.rstrip("/"))["sha256"])  # its own text
                for copy in (source, workspace):
                    self.assertEqual(os.readlink(copy / "dist/current"), text)
                    self.assertEqual((copy / "dist/current/app.js").read_text(), "app\n")
                    self.assertTrue((copy / "dist/current").resolve().is_relative_to(copy.resolve()))
                self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
                for path in (source, workspace, self.original / "dist"):
                    shutil.rmtree(path)
        # The directory above and the link's own directory, written with a slash.
        (self.original / "c").mkdir()
        (self.original / "c/f.txt").write_text("x\n")
        (self.original / "c/up").symlink_to("../", target_is_directory=True)
        (self.original / "c/here").symlink_to("./", target_is_directory=True)
        manifest, source, workspace = self.copies()
        self.assertEqual({name: entry["link"] for name, entry in manifest["files"].items() if "link" in entry},
                         {"c/up": "../", "c/here": "./"})
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_slash_at_the_end_admits_no_link_that_was_refused_for_where_it_leads(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "ca.crt").write_text("secret\n")
        inside = str(self.original / "tests/certs/expired/ca") + "/"
        for text, message in ((str(outside) + "/", "leads out of it"), ("../../../../../outside/", "leads out of it"),
                              (inside, "plain relative path"),  # absolute: it names the original, not the copy
                              ("../../../../../" + self.original.name + "/tests/certs/expired/ca/", "leads out of the copy on its way"),
                              ("/", "leads out of it")):
            with self.subTest(text=text):
                self.layout(text, commit=False)
                with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, message):
                    effort._files(self.original)
                (self.original / LINK).unlink()
                for path in sorted((self.original / "tests").rglob("*"), reverse=True):
                    path.unlink() if path.is_file() else path.rmdir()
        (self.original / "node_modules/pkg").mkdir(parents=True)  # never copied (effort.SKIP)
        (self.original / "node_modules/pkg/index.js").write_text("x\n")
        (self.original / "vendor_link").symlink_to("node_modules/pkg/", target_is_directory=True)
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link vendor_link -> node_modules/pkg/: it leads to or through a directory that a snapshot does not copy"):
            effort._files(self.original)

    def test_a_link_whose_way_leaves_the_repository_through_another_link_stays_refused(self):
        # link -> s/../<the original's directory name>/real with s -> .: inside by its spelling, and
        # through the repository's parent by its steps. A copy has another name, so it would dangle there.
        (self.original / "real").mkdir()
        (self.original / "real/f.txt").write_text("x\n")
        (self.original / "s").symlink_to(".", target_is_directory=True)
        (self.original / "link").symlink_to("s/../" + self.original.name + "/real", target_is_directory=True)
        self.assertTrue((self.original / "link/f.txt").is_file())
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy's link .+ -> "):
            effort._files(self.original)
        (self.original / "link").unlink()
        (self.original / "link").symlink_to("s/real", target_is_directory=True)  # through the link, by its steps
        manifest, source, workspace = self.copies()
        self.assertEqual((manifest["files"]["link"]["link"], manifest["files"]["s"]["link"]), ("s/real", "."))
        self.assertEqual((workspace / "link").resolve(), (workspace / "real").resolve())

    def test_links_to_a_link_to_the_directory_above_and_to_their_own_directory_are_kept(self):
        (self.original / "c").mkdir()
        (self.original / "c/f.txt").write_text("x\n")
        (self.original / "b").symlink_to("c", target_is_directory=True)
        (self.original / "a").symlink_to("b", target_is_directory=True)
        (self.original / "c/up").symlink_to("..", target_is_directory=True)
        (self.original / "c/here").symlink_to(".", target_is_directory=True)
        manifest, source, workspace = self.copies()
        self.assertEqual({name: entry["link"] for name, entry in manifest["files"].items() if "link" in entry},
                         {"a": "b", "b": "c", "c/up": "..", "c/here": "."})
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
        for name in ("a", "b", "c/up", "c/here"):
            self.assertTrue((workspace / name).resolve().is_relative_to(workspace.resolve()))

    def test_a_file_listed_through_a_directory_link_stays_refused(self):
        # A tracked directory replaced by a link, not committed: Git still lists the files it tracked there.
        for name in ("d", "z"):  # the link sorts before and after its target's files
            with self.subTest(name=name):
                (self.original / name).mkdir()
                (self.original / name / "f.txt").write_text("x\n")
                (self.original / "e").mkdir(exist_ok=True)
                (self.original / "e/f.txt").write_text("x\n")
                self.commit_original()
                shutil.rmtree(self.original / name)
                (self.original / name).symlink_to("e", target_is_directory=True)
                # Before: admitted with both the link and the file under it; the copy then failed
                # (FileExistsError, or BenchmarkIntegrityError "Repository changed while freezing task snapshot").
                with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^The copy lists files through a link to a directory \\(" + name + "\\)"):
                    effort._files(self.original)
                (self.original / name).unlink()
                fixture.git(self.original, "checkout", "--quiet", "--", name)

    def test_a_special_file_stays_refused(self):
        plain = self.base / "plain"
        plain.mkdir()
        (plain / "core.py").write_text("VALUE = 1\n")
        os.mkfifo(plain / "pipe")
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, "^pipe in the copy is no file and no link to a directory: a special file"):
            effort._files(plain)

    def test_a_solver_that_points_the_link_elsewhere_has_its_link_recorded_and_the_frozen_one_put_back(self):
        # The third review: a link of the solver's own ended the inventory with an error, and the run was
        # sealed without a verdict whatever the solution was. A leftover of the solver's buys no such run.
        self.layout()
        manifest, source, workspace = self.copies()
        (workspace / "tests/certs/other").mkdir()
        (workspace / LINK).unlink()
        (workspace / LINK).symlink_to("../../other", target_is_directory=True)
        after = effort._task_files(workspace, manifest["files"], source)
        self.assertEqual(after[LINK], {"sha256": hashlib.sha256(b"../../other").hexdigest(), "bytes": 11,
                                       "executable": False, "link": "../../other"})
        self.assertEqual(effort._restore_tests(source, workspace, manifest["files"], after), [LINK])
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_directory_link_a_solver_adds_is_recorded_by_its_text_and_never_followed(self):
        self.layout()
        manifest, source, workspace = self.copies()
        (workspace / "shortcut").symlink_to("tests", target_is_directory=True)
        after = effort._task_files(workspace, manifest["files"], source)
        self.assertEqual(after["shortcut"]["link"], "tests")
        self.assertEqual({name: entry for name, entry in after.items() if name != "shortcut"}, manifest["files"])

    def test_what_a_solver_left_that_cannot_be_recorded_is_said_as_its_own_doing(self):
        # A link out of the workspace (a check that a program runs would follow it), a special file, an
        # entry without permissions, a name that is no UTF-8: each ends the inventory with a sentence that
        # names the entry, as a leftover of the session's and not as a fault of the machine.
        self.layout()
        manifest, source, workspace = self.copies()
        cases = [("a link out of the workspace", lambda: os.symlink("/usr", workspace / "libs"),
                  "the link 'libs' leads out of the workspace \\(to '/usr'\\)", lambda: (workspace / "libs").unlink()),
                 ("a link to a file outside", lambda: os.symlink("/etc/hostname", workspace / "name.txt"),
                  "the link 'name.txt' leads out of the workspace", lambda: (workspace / "name.txt").unlink()),
                 ("a named pipe", lambda: os.mkfifo(workspace / "pipe"),
                  "'pipe' is no file, directory or link: a pipe, a socket or a device", lambda: (workspace / "pipe").unlink())]
        if os.geteuid() != 0:  # permissions bind no superuser
            cases += [("a file without permissions", lambda: ((workspace / "closed.txt").write_text("x"),
                                                               os.chmod(workspace / "closed.txt", 0)),
                       "the file 'closed.txt' cannot be read: its permissions were taken away",
                       lambda: (workspace / "closed.txt").unlink()),
                      ("a directory without permissions", lambda: ((workspace / "closed").mkdir(),
                                                                    os.chmod(workspace / "closed", 0)),
                       "the directory 'closed' cannot be listed: its permissions were taken away",
                       lambda: (os.chmod(workspace / "closed", 0o700), (workspace / "closed").rmdir()))]
        odd = os.fsencode(str(workspace)) + b"/caf\xe9.txt"
        try:
            open(odd, "w").close()
            os.unlink(odd)
            cases.append(("a name that is no UTF-8", lambda: open(odd, "w").close(), "the name 'caf\\\\udce9.txt' is no UTF-8",
                          lambda: os.unlink(odd)))
        except OSError:
            pass  # a file system that takes no such name
        for name, leave, said, clear in cases:
            with self.subTest(leftover=name):
                leave()
                with self.assertRaisesRegex(effort.WorkspaceLeftover, said):
                    effort._task_files(workspace, manifest["files"], source)
                clear()
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_test_side_link_a_solver_removed_is_put_back_before_judging(self):
        for text in ("../../expired/ca", "../../expired/ca/"):  # the second: the text requests tracks
            with self.subTest(text=text):
                self.layout(text)
                manifest, source, workspace = self.copies()
                (workspace / LINK).unlink()
                after = effort._task_files(workspace, manifest["files"], source)
                self.assertNotIn(LINK, after)
                self.assertEqual(effort._restore_tests(source, workspace, manifest["files"], after), [LINK])
                self.assertEqual(os.readlink(workspace / LINK), text)
                self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
                (workspace / LINK).unlink()
                (workspace / LINK).symlink_to(text.rstrip("/") + "//", target_is_directory=True)
                # The same place under another text is not the frozen link but the solver's own: recorded as
                # the link it is, by its text, and the frozen one is put back before judging.
                after = effort._task_files(workspace, manifest["files"], source)
                self.assertEqual(after[LINK]["link"], text.rstrip("/") + "//")
                self.assertNotEqual(after[LINK], manifest["files"][LINK])
                self.assertEqual(effort._restore_tests(source, workspace, manifest["files"], after), [LINK])
                self.assertEqual(os.readlink(workspace / LINK), text)
                self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
                for path in (source, workspace, self.original / "tests"):
                    shutil.rmtree(path)

    def test_frozen_tests_are_put_back_where_a_solver_removed_the_links_target(self):
        self.layout()
        manifest, source, workspace = self.copies()
        shutil.rmtree(workspace / "tests/certs/expired")  # the link stays, with its frozen text, and dangles
        # Before: ValueError "Task symlink is dangling or cyclic", so nothing was put back (without the
        # link, the same deletion is restored).
        after = effort._task_files(workspace, manifest["files"], source)
        self.assertEqual(after[LINK], manifest["files"][LINK])  # the link is the entry it was
        self.assertNotIn("tests/certs/expired/ca/ca.crt", after)
        self.assertEqual(effort._restore_tests(source, workspace, manifest["files"], after),
                         ["tests/certs/expired/ca/ca.crt"])
        self.assertEqual((workspace / LINK / "ca.crt").read_text(), "certificate\n")
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_link_is_put_back_after_the_files_it_leads_to_whatever_their_names(self):
        # tests/data/current -> v1: the link's name sorts before its target's files.
        (self.original / "tests/data/v1").mkdir(parents=True)
        (self.original / "tests/data/v1/case.json").write_text("{}\n")
        (self.original / "tests/data/current").symlink_to("v1", target_is_directory=True)
        self.layout()  # and the reported one, whose link sorts after them
        manifest, source, workspace = self.copies()
        shutil.rmtree(workspace / "tests")
        after = effort._task_files(workspace, manifest["files"], source)
        # Before: ValueError "A frozen test directory link could not be restored" (the link came first).
        restored = effort._restore_tests(source, workspace, manifest["files"], after)
        self.assertEqual(restored, ["tests/certs/expired/ca/ca.crt", LINK, "tests/data/current", "tests/data/v1/case.json"])
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
        self.assertEqual((workspace / "tests/data/current/case.json").read_text(), "{}\n")

    def test_a_link_that_leads_nowhere_is_recorded_as_the_link_it_is(self):
        # An ordinary leftover of a build or of a removed directory. It was an error of the inventory
        # ("Task symlink is dangling or cyclic") and a run without a verdict; only a frozen link might dangle.
        self.layout()
        manifest, source, workspace = self.copies()
        (workspace / "lost").symlink_to("nowhere", target_is_directory=True)  # a solver's own
        (workspace / "round").symlink_to("round")  # in a circle
        after = effort._task_files(workspace, manifest["files"], source)
        self.assertEqual((after["lost"]["link"], after["round"]["link"]), ("nowhere", "round"))
        self.assertEqual({name: entry for name, entry in after.items() if name not in ("lost", "round")}, manifest["files"])
        (workspace / "lost").unlink()
        (workspace / "round").unlink()
        (workspace / LINK).unlink()
        (workspace / LINK).symlink_to("../../gone", target_is_directory=True)  # the frozen link, pointed elsewhere
        after = effort._task_files(workspace, manifest["files"], source)
        self.assertEqual(after[LINK]["link"], "../../gone")
        self.assertEqual(effort._restore_tests(source, workspace, manifest["files"], after), [LINK])
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])

    def test_a_run_whose_solver_removed_the_links_target_is_graded_on_the_frozen_tests(self):
        self.layout()
        seen = []

        def solve(call):
            shutil.rmtree(Path(call["workspace"]) / "tests/certs/expired")

        def judge(call):
            workspace = Path(call["workspace"])
            seen.append((os.readlink(workspace / LINK), (workspace / LINK / "ca.crt").read_text()))
        self.solve, self.judge = solve, judge
        record = self.one_run()
        # Before: the run ended unverified, task_inventory_unavailable ("Task symlink is dangling or cyclic").
        self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))
        self.assertEqual(record["tests_restored"], ["tests/certs/expired/ca/ca.crt"])
        self.assertEqual(seen, [("../../expired/ca", "certificate\n")])

    def test_the_reported_layout_is_measured_on_both_sides_of_a_study(self):
        # requests: tests/certs/mtls/client/ca -> ../../expired/ca, tracked.
        self.layout()
        self.layout(root=self.smaller)
        # Before: status unverified, reason unsupported_repository_layout, tasks 0, no agent.
        seen = self.measured_on_both_sides(LINK, "ca.crt")
        for label in ("original", "smaller"):
            self.assertTrue((self.study / "sides" / label / "source" / LINK).is_symlink())
            self.assertEqual(os.readlink(self.study / "sides" / label / "source" / LINK), "../../expired/ca")
        self.assertEqual(seen, [(role, original, "../../expired/ca", "certificate\n")
                                for original in (True, False) for role in ("solver", "judge")])

    def test_the_reported_link_with_a_slash_at_its_end_is_measured_on_both_sides_of_a_study(self):
        # requests: tests/certs/mtls/client/ca -> ../../expired/ca/ (mode 120000, the slash is in the tracked text).
        text = "../../expired/ca/"
        self.layout(text)
        self.layout(text, root=self.smaller)
        # Before: status unverified, reason unsupported_repository_layout ("... whose text is not a plain
        # relative path (any .. first, then names)"), records [], no task agent.
        seen = self.measured_on_both_sides(LINK, "ca.crt")
        for label in ("original", "smaller"):
            self.assertEqual(os.readlink(self.study / "sides" / label / "source" / LINK), text)
        self.assertEqual(seen, [(role, original, text, "certificate\n")
                                for original in (True, False) for role in ("solver", "judge")])

    def test_a_repository_with_such_a_link_outside_its_tests_is_measured(self):
        self.dist("v1")
        self.commit_original()
        self.dist("v1", root=self.smaller)
        # Before: status unverified, reason unsupported_repository_layout, no task agent.
        seen = self.measured_on_both_sides("dist/current", "app.js")
        self.assertEqual(seen, [(role, original, "v1", "app\n") for original in (True, False) for role in ("solver", "judge")])
        for label in ("original", "smaller"):
            self.assertTrue((self.study / "sides" / label / "source/dist/current").is_symlink())


if __name__ == "__main__":
    unittest.main()
