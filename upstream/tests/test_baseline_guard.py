# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The original baseline's reuse guard on real repositories: what lets a saved baseline be reused.

These are the scenarios of the controller branch's test_controller_baselines that the guard alone
decides (the tool, the two worktrees and the environment revisions come with their own tests).
Each test works on an original worktree of a real Git repository, as a controller job will hold
one, and runs the verifier's real capture; ``saved`` plays the job's ledger (artifact id -> record).
"""
import hashlib
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
from nanolize import baseline_guard as guard
from nanolize import capability_verification as scoped
from nanolize import execution
from nanolize.capabilities import plan_capabilities
from check_scenes import beside_the_tree


class BaselineGuardTests(unittest.TestCase):
    repository = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner

    def setUp(self):
        self.repository()
        self.original = self.base / "job" / "original-worktree"
        self.git("worktree", "add", "--quiet", "--detach", str(self.original), "HEAD")
        self.directory = self.base / "job" / "baselines"
        self.bound = {"contract": "initial", "original_environment_revision": 0, "environment_revision": 0}
        self.saved = {}
        self.replan()

    def replan(self):
        """The contract's plan, made once on the original as a job does (it is not remade when bytes change)."""
        self.plan = plan_capabilities(self.original, self.manifest, retain_percent=50, excluded=["extra"],
                                      mode="rewrite", scope_policy="explicit")

    def ignore(self, *patterns):
        (self.root / ".git/info/exclude").write_text("\n".join(patterns) + "\n")  # shared by every worktree

    def fingerprint(self, **options):
        return guard.fingerprint(self.original, self.plan, self.bound, allow_execution=True, **options)

    def capture(self, **options):
        """As the capture_baseline tool will: reuse or capture, and save a captured record as the next artifact."""
        result = guard.capture(self.original, self.plan, self.saved, self.directory, self.bound,
                               allow_execution=True, **options)
        if not result["reused"]:
            result["artifact"] = "baseline-" + str(len(self.saved) + 1)
            self.saved[result["artifact"]] = result["baseline"]
        return result

    def usable(self):
        """The artifact id of the baseline a comparison would use now, or None."""
        return guard.find(self.saved, self.fingerprint(), self.bound)[0]

    def wrappers(self):
        return sorted(path.name for path in self.directory.iterdir())

    def test_an_unchanged_original_is_reused_without_running_a_check_also_after_a_candidate_was_prepared(self):
        first = self.capture()
        self.assertEqual((first["reused"], first["executed_checks"], first["baseline"]["verification_status"]),
                         (False, 1, "ready"))
        self.assertEqual(first["baseline"]["checks"][0]["status"], "passed")
        wrappers = self.wrappers()
        self.bound["environment_revision"] = 1  # preparing a candidate leaves the original's revision alone
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            again = self.capture()
        kernel.assert_not_called()
        self.assertEqual((again["reused"], again["executed_checks"], again["artifact"]), (True, 0, first["artifact"]))
        self.assertIs(again["baseline"], first["baseline"])
        self.assertEqual(self.wrappers(), wrappers)  # nothing new was written
        self.assertEqual(self.usable(), first["artifact"])

    def test_force_and_a_prepared_original_each_capture_again(self):
        first = self.capture()
        forced = self.capture(force=True)
        self.assertEqual((forced["reused"], forced["executed_checks"]), (False, 1))
        self.assertNotEqual(forced["baseline"]["baseline_path"], first["baseline"]["baseline_path"])
        self.assertEqual(self.usable(), forced["artifact"])  # the newest one that holds
        self.bound["original_environment_revision"] = 1  # as preparing the original advances it
        self.assertIsNone(self.usable())
        self.assertFalse(self.capture()["reused"])
        self.assertEqual(len(self.saved), 3)

    def test_changed_bytes_of_a_file_outside_the_tree_that_a_checks_argv_names_need_a_new_baseline(self):
        external = self.base / "verifier-input.json"
        external.write_text("1")
        self.manifest["checks"][0]["argv"].append(str(external))
        self.replan()
        first = self.capture()
        self.assertEqual(self.usable(), first["artifact"])
        external.write_text("2")
        self.assertIsNone(self.usable())
        self.assertFalse(self.capture()["reused"])

    def test_a_git_ignored_file_inside_the_tree_that_a_checks_argv_names_is_bound_too(self):
        self.ignore("local-data.json")
        (self.original / "local-data.json").write_text("1")
        self.manifest["checks"][0]["argv"].append("local-data.json")
        self.replan()
        first = self.capture()
        self.assertEqual(self.usable(), first["artifact"])
        (self.original / "local-data.json").write_text("2")
        self.assertIsNone(self.usable())

    def test_a_changed_installed_distribution_cannot_reuse_the_baseline(self):
        beside_the_tree(self)
        shared = self.base / "shared-packages"
        metadata = shared / "shared_dependency-1.0.dist-info" / "METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text("Metadata-Version: 2.1\nName: shared-dependency\nVersion: 1.0\n")
        with patch.dict(os.environ, {"PYTHONPATH": str(shared)}):  # the checks' interpreter sees the distribution
            first = self.capture()
            self.assertTrue(first["baseline"]["reuse_guard"]["complete"])
            self.assertEqual(self.usable(), first["artifact"])
            metadata.write_text("Metadata-Version: 2.1\nName: shared-dependency\nVersion: 1.1\n")
            self.assertIsNone(self.usable())
            self.assertFalse(self.capture()["reused"])

    def test_a_changed_source_file_or_declared_input_leaves_no_usable_baseline(self):
        self.ignore("fixtures/")  # an input Git does not track is bound as a declared input only
        (self.original / "fixtures").mkdir()
        (self.original / "fixtures/expected.txt").write_text("1")
        self.manifest["checks"][0]["inputs"].append("fixtures/expected.txt")
        self.replan()
        first = self.capture()
        (self.original / "fixtures/expected.txt").write_text("2")
        self.assertIsNone(self.usable())
        (self.original / "fixtures/expected.txt").write_text("1")
        self.assertEqual(self.usable(), first["artifact"])
        with (self.original / "core.py").open("a") as stream:
            stream.write("# changed after the baseline\n")
        self.assertIsNone(self.usable())

    def test_a_changed_check_definition_or_validation_policy_needs_a_new_baseline(self):
        first = self.capture()
        self.assertNotEqual(self.fingerprint(check_validation={"repetitions": 2})["checks"],
                            first["baseline"]["reuse_guard"]["checks"])
        self.manifest["checks"][0]["timeout"] = 77
        self.replan()
        self.assertIsNone(self.usable())
        self.assertFalse(self.capture()["reused"])

    def test_a_git_ignored_native_binary_is_part_of_the_guard(self):
        self.ignore("*.so")
        binary = self.original / "native.so"
        binary.write_bytes(b"first")
        first = self.capture()
        self.assertNotIn("native.so", execution._candidate_tree(self.original)["files"])  # the tree digest cannot see it
        self.assertEqual(self.usable(), first["artifact"])
        binary.write_bytes(b"second")
        self.assertIsNone(self.usable())
        self.assertFalse(self.capture()["reused"])

    def test_a_captured_baseline_records_what_a_preparation_left_and_that_is_no_part_of_the_guard(self):
        # What a job's preparations recorded as left beside the original's source: the baseline keeps what of
        # it is there when the capture begins, by path and digest, and gives it to the kernel for its exports.
        self.ignore("generated.py", "made", "gone.py")
        generated = self.original / "generated.py"
        generated.write_text("VALUE = 1\n")
        (self.original / "made").mkdir()
        entries = [{"path": "generated.py", "kind": "file", "bytes": 10,
                    "sha256": hashlib.sha256(b"VALUE = 1\n").hexdigest()}, {"path": "made", "kind": "directory"}]
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            first = self.capture(prepared=["made", "generated.py", "gone.py"])
        self.assertEqual(kernel.call_args.kwargs["_prepared"], entries)
        self.assertEqual((first["baseline"]["prepared"], "prepared_omitted" in first["baseline"]), (entries, False))
        # A check may write such a file again (a build that stamps the time): the baseline stays the one in use.
        generated.write_text("VALUE = 2\n")
        self.assertEqual(self.usable(), first["artifact"])
        self.assertTrue(self.capture(prepared=["generated.py"])["reused"])
        # More than a record holds is counted, and a capture that is named nothing records nothing.
        with patch.object(guard, "MAX_PREPARED", 1):
            bounded = self.capture(force=True, prepared=["made", "generated.py"])["baseline"]
        self.assertEqual(([entry["path"] for entry in bounded["prepared"]], bounded["prepared_omitted"]),
                         (["generated.py"], 1))
        plain = self.capture(force=True)["baseline"]
        self.assertFalse({"prepared", "prepared_omitted"} & set(plain))

    def test_with_what_the_recipes_build_from_the_record_says_it_of_every_entry_and_names_the_binaries(self):
        # The knockout of a capability whose own files a recipe builds from withholds what was built from
        # them (leaf_test_validity.withheld). For that the record says of each entry which paths the recipes
        # declare they build from, and names the native binaries the preparation left, which it leaves to
        # the rule that lends every binary otherwise.
        self.ignore("generated.py", "*.so")
        (self.original / "generated.py").write_text("VALUE = 1\n")
        (self.original / "fast.so").write_bytes(b"binary")
        (self.original / "linked.so").symlink_to("fast.so")
        file = {"path": "generated.py", "kind": "file", "bytes": 10, "sha256": hashlib.sha256(b"VALUE = 1\n").hexdigest()}
        names = ["generated.py", "fast.so", "linked.so", "gone.so"]
        self.assertEqual(guard._prepared(self.original, names), ([file], 0))  # as before there were declarations
        sources = ["kernel", "setup.py"]
        entries = [{"path": "fast.so", "kind": "binary", "from": sources}, {**file, "from": sources}]
        self.assertEqual(guard._prepared(self.original, names, ["setup.py", "kernel", "kernel", "", None]), (entries, 0))
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            record = self.capture(prepared=names, built_from=sources)["baseline"]
        self.assertEqual((kernel.call_args.kwargs["_prepared"], record["prepared"]), (entries, entries))

    def test_native_build_outputs_change_the_fingerprint_and_a_link_out_of_the_tree_makes_it_incomplete(self):
        self.ignore("build/", "linked-native")
        build = self.original / "build"
        build.mkdir()
        (build / "native.so").write_bytes(b"first")
        first = self.fingerprint()
        self.assertTrue(first["complete"])
        (build / "native.so").write_bytes(b"second")
        second = self.fingerprint()
        self.assertEqual([key for key in first if first[key] != second[key]], ["native"])
        (build / "libnative.so.1").write_bytes(b"versioned")  # a versioned shared object has no .so suffix
        self.assertNotEqual(self.fingerprint()["native"], second["native"])
        (self.original / "linked-native").symlink_to(self.base, target_is_directory=True)
        self.assertFalse(self.fingerprint()["complete"])

    def link(self, name, target):
        """A git-ignored directory link ``name`` in the original with the text ``target``, replacing one there."""
        path = self.original / name
        if path.is_symlink():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)
        return path

    def measured(self):
        """The fingerprint now, and what it could not measure."""
        parts = {}
        return self.fingerprint(parts=parts), parts["unmeasured"]

    def test_a_directory_link_to_a_measured_directory_of_the_tree_is_measured_by_where_it_leads(self):
        # Before: any directory link in the tree left the fingerprint incomplete, so a job whose build links
        # a package's data directory to the checkout's (an absolute text) captured its baseline again at every
        # capture and after every preparation of the candidate: three of four captures of one job, 116 minutes.
        self.ignore("pkg/", "data/", "other/")
        for name in ("data", "other"):
            (self.original / name).mkdir()
            (self.original / name / "table.txt").write_text(name)
        without = self.fingerprint()
        self.link("pkg/configs", self.original / "data")  # as a build writes it: an absolute path into the tree
        absolute, unmeasured = self.measured()
        self.assertEqual((absolute["complete"], unmeasured), (True, []))
        self.assertEqual([key for key in without if without[key] != absolute[key]], ["native"])  # the link is bound
        self.link("pkg/configs", "../data")  # another text for the same directory: the same fingerprint,
        self.assertEqual(self.fingerprint(), absolute)  # and nothing of the job's own path is in it
        self.link("pkg/configs", "../other")
        moved = self.fingerprint()
        self.assertEqual((moved["complete"], [key for key in absolute if absolute[key] != moved[key]]),
                         (True, ["native"]))
        self.link("pkg/configs", "..")  # the tree itself
        self.assertTrue(self.fingerprint()["complete"])
        # Such a baseline is reused, and holds after the candidate's environment is prepared.
        self.link("pkg/configs", self.original / "data")
        first = self.capture()
        self.assertNotIn("unmeasured", first["baseline"])
        self.assertTrue(self.capture()["reused"])
        self.bound["environment_revision"] = 1
        self.assertEqual(self.usable(), first["artifact"])

    def test_a_directory_link_to_what_is_not_measured_stays_unmeasured_and_the_baseline_says_which(self):
        self.ignore("link", "hop", ".venv/", "tool/", "real/", "node_modules/")
        (self.original / "real/inner").mkdir(parents=True)
        (self.original / "node_modules/pkg").mkdir(parents=True)
        (self.original / ".venv/lib").mkdir(parents=True)
        (self.original / "tool").mkdir()
        (self.original / "tool/pyvenv.cfg").write_text("home = /usr/bin\n")
        (self.original / "tool/lib").mkdir()
        self.link("hop", "real")
        missing = [{"kind": "tree", "name": "link", "reason": "unfollowed_directory_symlink"}]
        for target in (self.base,                      # out of the tree
                       "../original-worktree/../..",   # out of it, by a text that passes through it
                       "hop",                          # another link
                       "hop/inner",                    # through another link
                       ".venv/lib",                    # an environment by its name, which the walk leaves out
                       "tool/lib",                     # an environment by its marker
                       "node_modules/pkg"):            # tool state
            with self.subTest(target=str(target)):
                self.link("link", target)
                found, unmeasured = self.measured()
                self.assertEqual((found["complete"], unmeasured), (False, missing))
        self.link("link", "real/inner")  # the directory itself: measured
        self.assertEqual(self.measured()[1], [])
        # The record of a capture keeps what its fingerprint could not measure.
        self.link("link", self.base)
        first = self.capture()
        self.assertEqual(first["baseline"]["unmeasured"], missing)
        self.assertFalse(self.capture()["reused"])

    def test_a_link_is_measured_too_where_the_tree_is_reached_through_a_link(self):
        # A job's directory may lie behind a link (a home directory that is one), and a recipe that is given
        # the worktree's path writes its link with that path. A fingerprint walks the resolved tree, so such
        # a text never named a directory of it, and the fingerprint stayed incomplete.
        via = self.base / "via"
        via.symlink_to(self.original.parent, target_is_directory=True)
        tree = via / self.original.name
        self.ignore("pkg/", "data/", "hop")
        (self.original / "data").mkdir()

        def measured(root):
            parts = {}
            found = guard.fingerprint(root, self.plan, self.bound, allow_execution=True, parts=parts)
            return found["complete"], parts["unmeasured"], found
        self.link("pkg/configs", "../data")
        relative = measured(tree)
        self.assertEqual(relative[:2], (True, []))
        for text in (self.original / "data", tree / "data"):  # the real path, and the path the job was given
            with self.subTest(text=str(text)):
                self.link("pkg/configs", text)
                self.assertEqual(measured(tree), relative)  # one fingerprint, whatever the text
        # A text that names the tree by a path the job was not given stays unmeasured: nothing shows here
        # that the link in it leads where it does.
        self.assertFalse(measured(self.original)[0])
        self.link("pkg/configs", self.original / "data")
        self.assertEqual(measured(self.original), relative)  # the same fingerprint, whichever path names the tree
        missing = [{"kind": "tree", "name": "pkg/configs", "reason": "unfollowed_directory_symlink"}]
        self.link("pkg/configs", via)  # out of the tree stays out of it
        self.assertEqual(measured(tree)[:2], (False, missing))
        self.link("hop", "data")
        self.link("pkg/configs", tree / "hop")  # and another link on the way is still one
        self.assertEqual(measured(tree)[:2], (False, missing))

    def library(self, name, text):
        """A git-ignored link ``name`` in the original with the text ``text``, replacing one there: a link to a file."""
        path = self.original / name
        if os.path.lexists(path):
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(text, path)
        return path

    def test_a_link_to_a_file_of_the_tree_is_measured_by_where_it_leads(self):
        # A CMake build with versioned shared libraries leaves libllama.so -> libllama.so.1 -> libllama.so.1.1.0
        # beside the library. Before: a link is never followed as an input, so each was a native binary that
        # could not be read ("10 unreadable_file" for five libraries), every baseline of such a project was
        # incomplete and captured again by every later capture, and one host cancelled its jobs for that code.
        self.ignore("build/")
        (self.original / "build/bin").mkdir(parents=True)
        (self.original / "build/bin/libllama.so.1.1.0").write_bytes(b"the library")
        self.library("build/bin/libllama.so.1", "libllama.so.1.1.0")
        self.library("build/bin/libllama.so", "libllama.so.1")  # a link to a link, as the build leaves it
        first, unmeasured = self.measured()
        self.assertEqual((first["complete"], unmeasured), (True, []))
        native = guard._native(self.original)
        self.assertEqual((native["build/bin/libllama.so"], native["build/bin/libllama.so.1"], sorted(native["build/bin/libllama.so.1.1.0"])),
                         ({"kind": "file_link", "target": "build/bin/libllama.so.1"},
                          {"kind": "file_link", "target": "build/bin/libllama.so.1.1.0"}, ["files", "kind", "sha256"]))
        # The record names where a link leads, never its text: an absolute text of the job's own worktree is the same.
        self.library("build/bin/libllama.so.1", self.original / "build/bin/libllama.so.1.1.0")
        self.assertEqual(self.fingerprint(), first)
        # A change of the target changes the fingerprint: its bytes, where the link leads, and a link taken away.
        (self.original / "build/bin/libllama.so.1.1.0").write_bytes(b"another build")
        rebuilt = self.fingerprint()
        self.assertEqual((rebuilt["complete"], [key for key in first if first[key] != rebuilt[key]]), (True, ["native"]))
        (self.original / "build/bin/libllama.so.1.2.0").write_bytes(b"another build")
        self.library("build/bin/libllama.so.1", "libllama.so.1.2.0")
        moved = self.fingerprint()
        self.assertEqual((moved["complete"], [key for key in rebuilt if rebuilt[key] != moved[key]]), (True, ["native"]))
        (self.original / "build/bin/libllama.so").unlink()
        self.assertNotEqual(self.fingerprint()["native"], moved["native"])
        # What a link leads to under a name that is no native binary's has no entry of its own: it is measured
        # with the link, a file by its digest and a link by where it leads in turn.
        (self.original / "build/plugin.bin").write_bytes(b"one")
        self.library("build/current", "plugin.bin")
        self.library("build/plugin.so", "current")
        through, unmeasured = self.measured()
        self.assertEqual((through["complete"], unmeasured), (True, []))
        led = guard._native(self.original)["build/plugin.so"]
        self.assertEqual((led["target"], led["leads"]["target"], sorted(led["leads"])), ("build/current", "build/plugin.bin",
                                                                                          ["kind", "sha256", "target"]))
        (self.original / "build/plugin.bin").write_bytes(b"two")
        self.assertNotEqual(self.fingerprint()["native"], through["native"])
        # Such a baseline is reused, and holds after the candidate's environment is prepared.
        captured = self.capture()
        self.assertNotIn("unmeasured", captured["baseline"])
        self.assertTrue(self.capture()["reused"])
        self.bound["environment_revision"] = 1
        self.assertEqual(self.usable(), captured["artifact"])

    def test_a_link_to_a_file_out_of_the_tree_or_nowhere_stays_unmeasured(self):
        self.ignore("build/", "hop", ".venv/", "node_modules/")
        outside = self.base / "libout.so.1"
        outside.write_bytes(b"outside")
        (self.original / "build/lib").mkdir(parents=True)
        (self.original / "build/lib/libreal.so.1").write_bytes(b"inside")
        (self.original / "node_modules/pkg").mkdir(parents=True)
        (self.original / "node_modules/pkg/addon.node").write_bytes(b"tool state")
        (self.original / "hop").symlink_to("build/lib", target_is_directory=True)
        missing = [{"kind": "tree", "name": "build/libthing.so", "reason": "unreadable_file"}]
        for text in (outside,                          # out of the tree
                     "../../libout.so.1",              # out of it, by a text that climbs
                     "libgone.so.1",                   # nowhere
                     "libthing.so",                    # itself
                     "../hop/libreal.so.1",            # a file behind a linked directory
                     "../node_modules/pkg/addon.node"):  # a file where the walk does not go
            with self.subTest(text=str(text)):
                self.library("build/libthing.so", text)
                found, unmeasured = self.measured()
                self.assertEqual((found["complete"], unmeasured), (False, missing))
        self.library("build/libthing.so", "lib/libreal.so.1")  # the file itself: measured
        self.assertEqual(self.measured()[1], [])
        self.library("build/libthing.so", "lib")  # and a directory of the tree, as every directory link is
        self.assertEqual((self.measured()[1], guard._native(self.original)["build/libthing.so"]),
                         ([], {"kind": "directory_link", "target": "build/lib"}))

    def venv(self, *parts, marker="pyvenv.cfg"):
        """An environment's layout, as python -m venv, tox or nox leave it (conda's has no pyvenv.cfg,
        only conda-meta), with a native module."""
        home = self.original.joinpath(*parts)
        (home / "lib/python3/site-packages").mkdir(parents=True)
        (home / marker).parent.mkdir(parents=True, exist_ok=True)
        (home / marker).write_text("home = /usr/bin\n")
        (home / "lib64").symlink_to("lib", target_is_directory=True)
        (home / "lib/python3/site-packages/speedups.so").write_bytes(b"first")
        return home

    def test_an_environment_in_the_tree_under_any_name_is_bound_by_its_probe_not_walked(self):
        # Review finding: a .tox, .nox or env/ environment's lib64 link left every fingerprint incomplete.
        self.ignore(".tox/", ".nox/", "env/", "build/")
        environments = [self.venv(".tox", "py311"), self.venv(".nox", "conda", marker="conda-meta/history"),
                        self.venv("env")]
        (self.original / "build").mkdir()
        (self.original / "build/native.so").write_bytes(b"first")
        first = self.fingerprint()
        self.assertTrue(first["complete"])
        for home in environments:
            (home / "lib/python3/site-packages/speedups.so").write_bytes(b"second")
        self.assertEqual(self.fingerprint(), first)
        (self.original / "build/native.so").write_bytes(b"second")  # build outputs are still walked
        self.assertNotEqual(self.fingerprint()["native"], first["native"])

    def test_an_environment_a_check_creates_during_its_capture_is_no_change_of_the_original(self):
        # Review finding: an environment the first capture created changed the fingerprint under it.
        self.ignore("env/")
        self.manifest["checks"][0]["argv"][-1] += (
            "; import pathlib; home = pathlib.Path('env'); (home / 'lib').mkdir(parents=True, exist_ok=True)"
            "; (home / 'pyvenv.cfg').write_text('home = /usr/bin'); (home / 'lib/speedups.so').write_bytes(b'1')"
            "; (home / 'lib64').exists() or (home / 'lib64').symlink_to('lib')")
        self.replan()
        first = self.capture()
        self.assertTrue((self.original / "env/lib64").is_symlink())
        self.assertEqual((first["reused"], first["baseline"]["reuse_guard"]["complete"]), (False, True))
        self.assertTrue(self.capture()["reused"])

    def test_in_the_workers_environment_the_fingerprint_does_not_depend_on_the_callers_shell(self):
        # Review finding: VIRTUAL_ENV, PYTHONPATH and the interpreter path of the calling process were
        # bound, so a manual call never reused the worker's baseline. Both measure in the worker's
        # environment (execution._worker_environment), where an interpreter is bound by its real path.
        link = self.base / "python-link"
        link.symlink_to(sys.executable)
        measured = []
        for shell, interpreter in (({}, sys.executable),
                                   ({"VIRTUAL_ENV": str(self.base / "venv"), "PYTHONPATH": str(self.base)}, str(link))):
            with patch.dict(os.environ, shell):
                worker = execution._worker_environment()
            with patch.dict(os.environ, worker, clear=True), patch.object(sys, "executable", interpreter):
                measured.append(self.fingerprint())
        self.assertEqual(measured[0], measured[1])

    def test_an_incomplete_fingerprint_is_never_reused_and_holds_only_within_its_environment_revision(self):
        self.ignore("linked")
        (self.original / "linked").symlink_to(self.base, target_is_directory=True)  # leads where nothing is measured
        first = self.capture()
        self.assertFalse(first["baseline"]["reuse_guard"]["complete"])
        self.assertEqual(self.usable(), first["artifact"])  # a comparison in the same environment may use it
        again = self.capture()
        self.assertEqual((again["reused"], again["executed_checks"]), (False, 1))
        self.bound["environment_revision"] = 1  # any prepared environment since: nothing proves it still holds
        self.assertIsNone(self.usable())

    def test_a_baseline_saved_without_a_fingerprint_or_under_another_contract_is_captured_again(self):
        first = self.capture()
        legacy = {key: value for key, value in first["baseline"].items() if key != "reuse_guard"}
        self.saved = {first["artifact"]: legacy}  # as saved before the guard existed
        self.assertIsNone(self.usable())
        second = self.capture()
        self.assertFalse(second["reused"])
        self.assertEqual(self.usable(), second["artifact"])
        self.bound["contract"] = "contract-2"
        self.assertIsNone(self.usable())
        self.assertFalse(self.capture()["reused"])

    def test_a_damaged_saved_baseline_is_an_integrity_error_and_is_never_silently_replaced(self):
        first = self.capture()
        wrappers = self.wrappers()
        for name in ("baseline_path", "original_baseline_path"):
            path = Path(first["baseline"][name])  # the wrapper, then the original baseline it names
            kept = path.read_bytes()
            path.write_text("{}")
            with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
                with self.assertRaises(execution.CheckpointInvalid):
                    self.capture()
                with self.assertRaises(execution.CheckpointInvalid):
                    self.usable()
            kernel.assert_not_called()
            self.assertEqual((self.wrappers(), list(self.saved)), (wrappers, [first["artifact"]]))
            path.write_bytes(kept)
        self.assertTrue(self.capture()["reused"])

    def test_a_capture_during_which_the_original_changed_is_an_error_and_yields_no_baseline(self):
        beside_the_tree(self)
        external = self.base / "shared-counter.txt"
        external.write_text("0")
        # The check itself changes a file its argv names: what it read is not what a later run would read.
        self.manifest["checks"][0]["argv"][-1] += "; import sys; open(sys.argv[1], 'a').write('1')"
        self.manifest["checks"][0]["argv"].append(str(external))
        self.replan()
        with self.assertRaisesRegex(guard.OriginalChanged, r"during its baseline capture \(named_files\)"):
            self.capture()
        self.assertEqual(self.saved, {})

    def placed(self, also=None):
        """A capture whose checks ended on another kind of compute node than it began on: the place
        an environment observation names is one kind until the checks have run and another after
        (check_executor.identity). ``also(environment)`` changes the later observations further."""
        environment, kernel, ended = guard.legacy._environment, scoped.capture_capability_baseline, []

        def observed(root, checks):
            found = {**environment(root, checks), "check_executor": {
                "kind": "slurm", "node": {"cpu": "the second CPU model" if ended else "the first CPU model"}}}
            return also(found) if also and ended else found

        def captured(*arguments, **options):
            try:
                return kernel(*arguments, **options)
            finally:
                ended.append(True)
        return (patch.object(guard.legacy, "_environment", side_effect=observed),
                patch.object(scoped, "capture_capability_baseline", side_effect=captured))

    def test_a_capture_that_only_ended_on_another_kind_of_node_is_no_baseline_and_says_that_this_is_all(self):
        # Field report: the probe on one CPU model, the baseline's batch on another. No baseline either,
        # and the one change of the original that needs no repair: the job's first capture is made again
        # by the job (job_tools.freeze), where every other change waits for the owner.
        observed, captured = self.placed()
        with observed, captured, self.assertRaises(guard.PlaceChanged) as raised:
            self.capture()
        self.assertIsInstance(raised.exception, guard.OriginalChanged)
        self.assertEqual(str(raised.exception), "The original's inputs or environment changed during its baseline "
                         "capture (environment): only the kind of compute node its checks ran on")
        self.assertEqual(self.saved, {})

    def test_a_capture_under_which_anything_else_changed_too_is_not_one_that_only_changed_its_place(self):
        def another_kernel(environment):
            return {**environment, "platform": {**environment["platform"], "release": "another kernel"}}

        def rebuilt(environment):
            (self.original / "native.so").write_bytes(b"rebuilt while the checks ran")
            return environment
        self.ignore("*.so")
        (self.original / "native.so").write_bytes(b"first")
        for also, changed in ((another_kernel, "environment"), (rebuilt, "environment, native")):
            with self.subTest(changed=changed):
                observed, captured = self.placed(also)
                with observed, captured, self.assertRaises(guard.OriginalChanged) as raised:
                    self.capture()
                self.assertNotIsInstance(raised.exception, guard.PlaceChanged)
                self.assertEqual(str(raised.exception), "The original's inputs or environment changed during its "
                                 "baseline capture (" + changed + ")")
        self.assertEqual(self.saved, {})
        # Nor one whose place is all that a caller could not tell apart: the same place, another digest.
        self.assertFalse(guard._only_place({"environment": 1}, {"environment": 2}, {}, {}))
        same = {"environment": {"check_executor": {"node": 1}, "runtime": 1}}
        self.assertFalse(guard._only_place({"environment": 1}, {"environment": 2}, same, same))
        self.assertTrue(guard._only_place({"environment": 1, "tree": 0}, {"environment": 2, "tree": 0}, same,
                                          {"environment": {"check_executor": {"node": 2}, "runtime": 1}}))

    def test_a_comparison_during_which_the_original_changed_is_an_error(self):
        self.ignore("*.so")
        (self.original / "native.so").write_bytes(b"first")
        first = self.capture()
        before = self.fingerprint()
        guard.unchanged(before, self.fingerprint(), "the comparison")  # nothing changed: no error
        (self.original / "native.so").write_bytes(b"rebuilt while the candidate's checks ran")
        with self.assertRaisesRegex(guard.OriginalChanged, r"during the comparison \(native\)"):
            guard.unchanged(before, self.fingerprint(), "the comparison")
        self.assertEqual(before, first["baseline"]["reuse_guard"])

    def test_fingerprinting_needs_execution_authorization_and_never_runs_a_check_or_imports_the_target(self):
        beside_the_tree(self)
        ran = self.base / "check-ran"
        (self.original / "core.py").write_text(
            "import pathlib\npathlib.Path(" + repr(str(self.base / "target-imported")) + ").write_text('1')\n"
            + (self.original / "core.py").read_text())
        self.git("-C", str(self.original), "commit", "--quiet", "-am", "A target that records its import")
        self.manifest["checks"][0]["argv"][-1] = ("import pathlib; pathlib.Path(" + repr(str(ran)) + ").write_text('1'); "
                                                 + self.manifest["checks"][0]["argv"][-1])
        self.replan()
        with self.assertRaises(PermissionError):  # the probe launches the checks' interpreter
            guard.fingerprint(self.original, self.plan, self.bound)
        self.assertTrue(self.fingerprint()["complete"])
        self.assertFalse(ran.exists() or (self.base / "target-imported").exists())
        self.capture()
        self.assertTrue(ran.exists() and (self.base / "target-imported").exists())  # only the capture runs it


if __name__ == "__main__":
    unittest.main()
