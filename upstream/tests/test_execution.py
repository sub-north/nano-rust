# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Git/worktree pipelines with fixed offline runners and no model calls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import re
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nanolize import execution, rewrite

GOOD = "def read(config, key, default):\n    return config.get(key, default)\n"
BAD = "def read(config, key, default):\n    return config.get(key) or default\n"


class Crash(BaseException):
    """A simulated kill at an exact point: no pipeline handler intercepts it."""


def crash_once(target, name, when=lambda *args, **kwargs: True):
    """Patch ``target.name`` to raise Crash on its first call that ``when`` selects."""
    original = getattr(target, name)
    fired = []

    def wrapper(*args, **kwargs):
        if not fired and when(*args, **kwargs):
            fired.append(name)
            raise Crash(name)
        return original(*args, **kwargs)

    return patch.object(target, name, wrapper)


def nth(count, predicate):
    """A ``when`` for crash_once that selects the count-th call matching ``predicate``."""
    seen = []

    def when(*args, **kwargs):
        if predicate(*args, **kwargs):
            seen.append(1)
            return len(seen) == count
        return False

    return when


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        # A controller job holds no round before its first full comparison has returned
        # (strategies.controller.admission; tests/test_first_comparison.py pins the rule). The tests written
        # before that rule script an agent from the job's first step, as their way to exercise answers,
        # conditions, delegations, receipts and the tools themselves; for them the rule is lifted here, so
        # the agent is asked from the first step as it was. A test class of the rule sets ROUNDS_FROM_START
        # to False. Jobs that run in a worker process of their own are not reached by this.
        if getattr(self, "ROUNDS_FROM_START", True):
            lifted = patch("nanolize.strategies.advice.compared", return_value=True)
            lifted.start()
            self.addCleanup(lifted.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "original"
        self.root.mkdir()
        (self.root / "core.py").write_text(
            "def read(config, key, default):\n    if key in config:\n        return config[key]\n    return default\n"
        )
        (self.root / "extra.py").write_text(
            "def export(value):\n    return str(value)\n"
            + "# Optional feature implementation.\n" * 60
        )
        tests = self.root / "tests"
        tests.mkdir()
        (tests / "test_core.py").write_text(
            "from core import read\nfor value in [0,False,'',None,5]:\n    assert read({'x':value},'x',9)==value\nassert read({},'x',9)==9\n"
        )
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.test")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Original")
        self.original_head = self.git("rev-parse", "HEAD")
        self.original_source = (self.root / "core.py").read_bytes()
        self.runner = self.base / "runner.py"
        self.write_runner()
        self.manifest = {
            "schema_version": 1,
            "name": "Tiny application",
            "goal": "Retain falsey values",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {
                    "id": "core",
                    "label": "Core",
                    "parent": "app",
                    "required": True,
                    "paths": ["core.py"],
                },
                {
                    "id": "extra",
                    "label": "Export",
                    "parent": "app",
                    "paths": ["extra.py"],
                    "depends_on": ["core"],
                },
            ],
            "checks": [
                {
                    "name": "core-contract",
                    "argv": [
                        sys.executable,
                        "-B",
                        "-c",
                        "import runpy; runpy.run_path('tests/test_core.py',run_name='__main__')",
                    ],
                    "inputs": ["tests/test_core.py"],
                    "capabilities": ["core"],
                    "compare": "output",
                    "runtime": {"python": True, "modules": ["core"]},
                }
            ],
        }
        self.state = self.base / "private-state"

    def git(self, *arguments):
        return subprocess.check_output(
            ["git", *arguments], cwd=self.root, stderr=subprocess.PIPE, text=True
        ).strip()

    def test_candidate_and_commit_exclude_private_namespaces(self):
        for directory in (".nanolize", ".nanolize-previous", ".lma"):
            path = self.root / directory / "private.py"
            path.parent.mkdir()
            path.write_text("SECRET = 1\n")
        (self.root / "new.py").write_text("VALUE = 2\n")
        self.assertEqual(set(execution._candidate_tree(self.root)["files"]),
                         {"core.py", "extra.py", "tests/test_core.py", "new.py"})
        execution._commit(self.root)
        self.assertEqual(set(self.git("ls-files").splitlines()),
                         {"core.py", "extra.py", "tests/test_core.py", "new.py"})

    def vendor_submodule(self):
        """Commit a vendored submodule; new worktrees hold it as an empty directory."""
        library = self.base / "library"
        library.mkdir()
        (library / "lib.py").write_text("VALUE = 1\n")
        for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c",
                                                       "user.email=fixture@example.test", "commit", "-qm", "Library"]):
            subprocess.run(["git", *arguments], cwd=library, check=True, capture_output=True)
        self.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(library), "vendor/library")
        self.git("commit", "-qm", "Vendor a library")
        self.original_head = self.git("rev-parse", "HEAD")

    def test_candidate_tree_binds_an_uninitialized_submodule_but_not_a_populated_one(self):
        self.vendor_submodule()
        worktree = self.base / "linked"
        self.git("worktree", "add", "-q", "--detach", str(worktree))
        self.assertEqual(list((worktree / "vendor/library").iterdir()), [])
        tree = execution._candidate_tree(worktree)
        self.assertEqual(tree["files"]["vendor/library"],
                         {"kind": "gitlink", "commit": self.git("rev-parse", "HEAD:vendor/library")})
        self.assertTrue(tree["tracked_clean"])
        (worktree / "vendor/library/lib.py").write_text("VALUE = 2\n")
        with self.assertRaisesRegex(ValueError, "non-file candidate resource"):
            execution._candidate_tree(worktree)

    def test_job_with_an_uninitialized_vendored_submodule_completes(self):
        # Before: every checkpoint of such a job crashed binding the empty submodule directory.
        self.vendor_submodule()
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), GOOD)
        self.assert_original_unchanged()

    def nest_demo_package(self, package_path="packages/demo"):
        repository = self.root
        package = repository / package_path
        package.mkdir(parents=True)
        for name in ("core.py", "extra.py", "tests"):
            shutil.move(repository / name, package / name)
        carried = package / "common/README.md"
        carried.parent.mkdir()
        carried.write_text("Package notes\n")
        (package / ".gitignore").write_text("support.py\n")
        (repository / "sibling.py").write_text("VALUE = 1\n")
        self.git("add", "--all")
        self.git("commit", "-qm", "Move the example into a package")
        self.original_head = self.git("rev-parse", "HEAD")
        self.root = package

    def test_job_uses_the_reviewed_package_root_in_a_monorepo(self):
        self.nest_demo_package()
        controller = self.controller(carry=["common/README.md"], scope_preset="all")
        self.assertEqual(controller.plan["manifest"]["carry"], ["common/README.md"])
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        worktree = self.private(job, "worktree")
        self.assertEqual((worktree / "packages/demo/core.py").read_text(), GOOD)
        self.assertEqual((worktree / "packages/demo/common/README.md").read_text(), "Package notes\n")
        self.assertEqual((worktree / "sibling.py").read_text(), "VALUE = 1\n")
        self.assertEqual(execution._text_git(worktree, "diff", "--name-only", self.original_head, "HEAD").splitlines(),
                         ["packages/demo/core.py", "packages/demo/extra.py"])
        exported = Path(self.read(job, "export.json")["path"])
        self.assertEqual((exported / "packages/demo/core.py").read_text(), GOOD)
        self.assert_original_unchanged()

    def test_controller_delivers_the_reviewed_package_from_separate_worktrees(self):
        from nanolize.job_tools import begin_session, freeze, invoke

        self.nest_demo_package()
        with self.runner.open("a") as stream:
            stream.write("(root/'support.py').write_text('VALUE = 1\\n')\n")
        controller = self.controller(carry=["common/README.md"], scope_preset="all", strategy="controller",
                                     controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        job, config = self.direct_job(controller)
        begin_session(config["job_dir"], "test")
        for name in freeze.NEXT_ORDER:
            self.assertNotEqual(invoke(config, name, {})["outcome"], "blocked", name)
        self.assertEqual(Path(self.read(job, "plan.json")["root"]),
                         self.private(job, "original-worktree/packages/demo"))
        self.assertEqual(invoke(config, "run_agent", {})["outcome"], "completed")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "Keep the draft"})["outcome"], "done")
        invoke(config, "run_checks", {})
        self.assertEqual(invoke(config, "compare_behavior", {})["outcome"], "checks_passed")
        delivered = invoke(config, "deliver", {"reason": "The package comparison passed"})
        self.assertEqual(delivered["outcome"], "completed_with_gaps", delivered)
        exported = Path(self.read(job, "export.json")["path"])
        self.assertEqual((exported / "packages/demo/support.py").read_text(), "VALUE = 1\n")
        self.assertEqual((exported / "packages/demo/common/README.md").read_text(), "Package notes\n")
        self.assert_original_unchanged()
        # What the delivery lacks is compared in the package, under the names its files have there.
        lacks = controller.status(job["job_id"])["result"]["lacks"]
        self.assertEqual((lacks["compared"]["selected_files"], lacks["other_files_gone"]), (1, []))
        # A fork takes each tree's private files from the package, where the job keeps them.
        from nanolize import job_debug
        fork = Path(job_debug.fork(self.private(job, ""), self.base / "fork")["fork"])
        self.assertTrue(any((fork / "original-worktree/packages/demo/.nanolize/baselines").iterdir()))
        # A check its owner authorizes later is read in the package: its author is asked for what its test imports.
        again = {"name": "again", "capabilities": ["core"], "compare": "exit",
                 "argv": [sys.executable, "tests/test_core.py"], "test_nodes": ["tests/test_core.py"]}
        job_debug.authorize(self.private(job, ""), {"reason": "Once more", "checks": [again]},
                            expected_revision="initial", allow_execution=True)
        self.assertEqual(self.read(job, "authoring/.nanolize-rewrite/required-imports.json"),
                         [{"module": "core", "names": ["read"]}])

    def test_leaf_baseline_exports_the_reviewed_package(self):
        from nanolize.leaf_test_design import _private_repository
        from nanolize.leaf_test_validity import export
        from nanolize.repository import collect_snapshot

        self.nest_demo_package(" demo")
        spaced_name = " extra.py"
        (self.root / spaced_name).write_bytes(b"VALUE = 1\n")
        (self.root / ".gitattributes").write_text("*.py text eol=crlf\n")
        self.git("add", ".gitattributes", spaced_name)
        self.git("commit", "-qm", "Preserve the package checkout's line endings")
        head = self.git("rev-parse", "HEAD")
        design = _private_repository(self.root, head, self.base / "tree")
        self.assertEqual(design, self.base / "tree/ demo")
        snapshot = collect_snapshot(design)
        tree = self.base / "baseline-export"
        self.assertIsNone(export(design, head, snapshot, tree, time.monotonic() + 30))
        checkout_source = self.original_source.replace(b"\n", b"\r\n")
        self.assertEqual((tree / "core.py").read_bytes(), checkout_source)
        self.assertEqual((tree / spaced_name).read_bytes(), b"VALUE = 1\r\n")
        self.assertFalse((tree / "sibling.py").exists())

    def test_nested_worktree_restores_a_newly_protected_file(self):
        from nanolize.leaf_test_design import _private_repository
        from nanolize.repository import collect_snapshot

        self.nest_demo_package()
        tree = _private_repository(self.root, self.original_head, self.base / "tree")
        snapshot = collect_snapshot(tree)
        (tree / "core.py").write_text(BAD)
        self.assertEqual(rewrite._original_in_place(tree, {"core.py"}, {"snapshot": snapshot}), ["core.py"])
        self.assertEqual((tree / "core.py").read_bytes(), self.original_source)

    def test_a_design_tree_of_a_package_reads_and_restores_the_packages_files(self):
        from nanolize import leaf_assignment, own_releases
        from nanolize.leaf_test_design import _private_repository, _resources, _restore

        self.nest_demo_package()
        # An original test is found at the provenance commit under its name in the package.
        test = "tests/test_core.py"
        check = {"name": "core-contract", "argv": [sys.executable, test], "inputs": [test]}
        blobs = leaf_assignment._blobs(self.root, self.original_head)
        self.assertEqual(leaf_assignment._provenance(self.root, check, check, {test}, blobs, self.original_head),
                         {"provenance": "original_verified", "role_mismatch": False})
        # So is a file of the original that a baseline's tree no longer holds.
        original = own_releases._Original(self.root, self.original_head, {"files": {"core.py": {"sha256": ""}}})
        self.assertEqual(original.text("core.py"), (self.root / "core.py").read_text())
        # After a trial the tree holds the files it had: one that was there before stays, one a test left goes.
        tree = _private_repository(self.root, self.original_head, self.base / "tree")
        (tree / "lent.py").write_text("VALUE = 1\n")
        before = _resources(tree)
        (tree / "left.txt").write_text("left by a test\n")
        _restore(tree, before)
        self.assertEqual(((tree / "lent.py").exists(), (tree / "left.txt").exists()), (True, False))

    def test_nested_checks_see_the_enclosing_checkout(self):
        from nanolize import check_executor, check_sandbox, verification
        from nanolize.leaf_test_design import _private_repository

        self.nest_demo_package()
        checkout = self.base / "tree"
        tree = _private_repository(self.root, self.original_head, checkout)
        checks = verification._checks([
            {"name": name, "argv": [sys.executable, "-c",
             "from pathlib import Path; raise SystemExit(7 if Path('../../sibling.py').is_file() else 0)"],
             "compare": "exit"} for name in ("first", "second")])
        with patch.object(check_executor, "workers", return_value=2):
            results = verification._run_checks_here(tree, checks, {}, set(), repeat_output=False, repeat_light=None,
                                                    timeouts=None, parallel=[], probe_copies=True, expected=None)
        self.assertEqual([result["exit_code"] for result in results], [7, 7])

        with patch.object(check_sandbox, "program", return_value="bwrap"), \
             patch.object(check_sandbox.confinement, "processes", return_value="own"), \
             patch.object(check_sandbox.git_view, "binds", return_value=([], [])) as binds:
            command, _, done = check_sandbox.confine(tree, checks[0], {})
        try:
            self.assertEqual(binds.call_args.args[0], checkout)
            mounts = list(zip(command, command[1:], command[2:]))
            self.assertIn(("--ro-bind", str(checkout), str(checkout)), mounts)
            self.assertIn(("--bind", str(tree), str(tree)), mounts)
            self.assertEqual(command[command.index("--chdir") + 1], str(tree))
        finally:
            done()

    def test_preparation_cannot_change_a_tracked_workspace_file(self):
        self.nest_demo_package()
        self.git("config", "diff.relative", "true")
        controller = self.controller(prepare_checks=[{"name": "edit-workspace-file", "argv": [sys.executable, "-c",
            "from pathlib import Path; Path('../../sibling.py').write_text('VALUE = 2\\n')"], "sandbox": "none"}])
        _, config = self.direct_job(controller)
        with self.assertRaisesRegex(RuntimeError, "Preparation changed original source or verification inputs"):
            execution._pipeline(config)
        self.assert_original_unchanged()

    @unittest.skipUnless(shutil.which("node"), "Needs Node.js")
    def test_installation_checks_see_a_clean_checkout_at_the_package(self):
        from nanolize import workflow
        from nanolize.leaf_test_design import _private_repository

        self.nest_demo_package()
        tree = _private_repository(self.root, self.original_head, self.base / "tree")
        program = ("const assert = require('node:assert/strict');"
                   "const path = require('node:path'); const repo = process.argv[1];"
                   "assert.equal(path.basename(repo), 'demo');"
                   "assert.equal(require('node:child_process').execFileSync('git', ['status', '--porcelain'],"
                   "{cwd: repo, encoding: 'utf8'}), '');")
        node_path = os.pathsep.join([str(Path(shutil.which("node")).parent), os.defpath])
        checks = [{"name": "clean-package", "argv": ["{node}", "-e", program, "{repo}"], "env": {"PATH": node_path}}]
        report = workflow.check_installation(tree, checks, allow_execution=True)
        self.assertEqual(report["status"], "passed", {key: report.get(key) for key in (
            "results", "installation_copy", "node_runtimes", "inventory_incomplete")})

    def submodule(self, path):
        """Commit a library as a submodule at ``path`` and leave it as a clone has it that did not fetch it:
        an empty directory, which is also what every new worktree holds. Returns the commit it is kept at."""
        library = self.base / "library"
        library.mkdir()
        (library / "lib.py").write_text("VALUE = 1\n")
        for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c",
                                                       "user.email=fixture@example.test", "commit", "-qm", "Library"]):
            subprocess.run(["git", *arguments], cwd=library, check=True, capture_output=True)
        self.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(library), path)
        self.git("commit", "-qm", "A library as a submodule")
        self.git("submodule", "deinit", "-q", "-f", path)
        self.original_head = self.git("rev-parse", "HEAD")
        return self.git("rev-parse", "HEAD:" + path)

    def assert_submodule_delivered(self, job, path, pinned):
        """The result branch and the delivered copy hold the submodule as the original does: the entry at
        the same commit, its empty directory, and the original's .gitmodules."""
        def run(tree, *arguments):
            return subprocess.run(["git", *arguments], cwd=tree, check=True, capture_output=True, text=True).stdout

        entry = "160000 commit " + pinned + "\t" + path
        worktree = self.private(job, "worktree")
        self.assertIn(entry, run(worktree, "ls-tree", "-r", "HEAD").splitlines())
        self.assertEqual(run(worktree, "show", "HEAD:.gitmodules"), (self.root / ".gitmodules").read_text())
        self.assertEqual(list((worktree / path).iterdir()), [])
        export = self.read(job, "export.json")
        self.assertEqual(export["status"], "saved", export)
        copy = Path(export["path"])
        self.assertIn(entry, run(copy, "ls-tree", "-r", "HEAD").splitlines())
        self.assertEqual((copy / ".gitmodules").read_text(), (self.root / ".gitmodules").read_text())
        self.assertEqual(list((copy / path).iterdir()), [])
        self.assertEqual(run(copy, "status", "--porcelain"), "")
        # Git reads the copy as a clone of the original that did not fetch the submodule.
        self.assertEqual(run(copy, "submodule", "status").strip(), "-" + pinned + " " + path)

    def test_job_with_an_unfetched_submodule_beside_the_source_delivers_it_as_the_original_holds_it(self):
        # Before: no review of such a repository started (the submodule's directory was a file the snapshot
        # could not take), unless the directory was one that is never inspected (vendor/).
        pinned = self.submodule("third_party/library")
        self.assertEqual(list((self.root / "third_party/library").iterdir()), [])
        self.scripted_runner(["gitmodules"])  # an author that writes a .gitmodules of its own beside its code
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), GOOD)
        self.assert_original_unchanged()
        self.assert_submodule_delivered(job, "third_party/library", pinned)
        # The author's own .gitmodules stayed in its drafts: what every candidate holds is the original's.
        self.assertIn("mine.git", self.private(job, "authoring/.gitmodules").read_text())
        # The record of what the delivery lacks says what it holds of the submodules, and lists no file for them.
        lacks = result["result"]["lacks"]
        self.assertEqual({key: lacks["submodules"][key] for key in ("original", "delivered", "gone", "moved", "added")},
                         {"original": 1, "delivered": 1, "gone": [], "moved": [], "added": []})
        self.assertEqual(lacks["other_files_gone"], [])  # before: [".gitmodules"]
        # What a stopped check left in the submodule's directory of the candidate goes with a rewind: Git
        # lists nothing there, so before no reset removed it and the checkpoint could never be bound again.
        directory = self.private(job, "worktree/third_party/library")
        (directory / "left.py").write_text("VALUE = 2\n")
        with self.assertRaisesRegex(ValueError, "the directory of a Git submodule, which a job holds as the empty"):
            execution._validate_checkpoint(config)
        execution._rewind_worktree(config, self.read(job, "checkpoint.json"))
        self.assertEqual(list(directory.iterdir()), [])
        execution._validate_checkpoint(config)

    def test_job_with_a_vendored_submodule_delivers_its_gitmodules_too(self):
        # Before: the result branch kept the entry (vendor/ is never walked) and lost .gitmodules, so
        # `git submodule status` failed there; the delivered copy held neither the entry nor a directory.
        self.vendor_submodule()
        pinned = self.git("rev-parse", "HEAD:vendor/library")
        self.git("submodule", "deinit", "-q", "-f", "vendor/library")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assert_submodule_delivered(job, "vendor/library", pinned)

    def directory_check(self, path):
        """A job whose check looks at the directory of the submodule at ``path``, the way a project guards
        a test that needs the submodule: it passes on the original, where the directory is empty."""
        self.submodule(path)
        self.manifest["checks"].append({
            "name": "submodule-directory",
            "argv": [sys.executable, "-B", "-c",
                     "import os; print('skipped: not fetched' if not os.listdir(%r) else 'ran')" % path],
            "capabilities": ["core"], "compare": "output"})
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        # Before: every candidate lacked the directory (integration removed it as an empty one), the check
        # failed on each, and the job ended delivered_with_failures after repairs no author could make.
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 1)
        self.assertEqual(list(self.private(job, "worktree/" + path).iterdir()), [])

    def test_a_check_that_looks_at_the_directory_of_a_submodule_beside_the_source_passes_on_the_candidate(self):
        self.directory_check("third_party/library")

    def test_a_check_that_looks_at_the_directory_of_a_submodule_among_the_tests_passes_on_the_candidate(self):
        self.directory_check("tests/data/lib")

    def test_an_authors_file_in_the_directory_of_a_submodule_is_sent_back_and_the_job_goes_on(self):
        # Before (wherever a review of such a repository started): the commit held the entry and not the
        # file, the checkpoint could not bind the tree, and the job ended with an error that no resume got
        # past, since no reset removes what lies in a submodule's directory.
        self.submodule("third_party/library")
        self.scripted_runner(["submodule", "good"])
        controller = self.controller(max_attempts=3)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 2)
        rejection = self.read(job, "attempts/1/rejection.json")
        self.assertEqual(rejection["reason"], "integration_rejected")
        self.assertEqual(rejection["categories"]["submodule_path"], ["third_party/library/hidden.py"])
        self.assertNotIn("frozen_path_conflict", rejection["categories"])
        self.assertIn("files at or below the path of a Git submodule of the original", rejection["message"])
        self.assertIn("third_party/library/hidden.py (the submodule at third_party/library)", rejection["message"])
        self.assertEqual(list(self.private(job, "worktree/third_party/library").iterdir()), [])
        self.assert_original_unchanged()

    def test_a_rewind_empties_the_directory_of_a_submodule(self):
        # What a stopped check or recipe left there is listed by no Git command, so no reset removed it and
        # the tree could never be bound again.
        pinned = self.submodule("third_party/library")
        worktree = self.base / "linked"
        self.git("worktree", "add", "-q", "--detach", str(worktree))
        (worktree / "third_party/library/left.py").write_text("VALUE = 2\n")
        with self.assertRaisesRegex(ValueError, "the directory of a Git submodule, which a job holds as the empty"):
            execution._candidate_tree(worktree)
        execution._rewind_original(worktree, self.original_head)
        self.assertEqual(list((worktree / "third_party/library").iterdir()), [])
        self.assertEqual(execution._candidate_tree(worktree)["files"]["third_party/library"],
                         {"kind": "gitlink", "commit": pinned})

    def track_ignored_resource(self):
        """Track data/defaults.json although .gitignore ignores data/."""
        (self.root / ".gitignore").write_text("data/\n")
        (self.root / "data").mkdir()
        (self.root / "data" / "defaults.json").write_text('{"retries": 1}\n')
        self.git("add", ".gitignore")
        self.git("add", "--force", "data/defaults.json")
        self.git("commit", "--quiet", "-m", "Track a resource below an ignored directory")
        self.original_head = self.git("rev-parse", "HEAD")

    def test_commit_stages_tracked_files_below_ignored_directories_but_not_ignored_ones(self):
        # Before: git add refused the tracked path with exit 1, so _commit crashed the job.
        self.track_ignored_resource()
        (self.root / "data" / "defaults.json").write_text('{"retries": 2}\n')
        (self.root / "data" / "cache.bin").write_text("untracked and ignored\n")
        execution._commit(self.root)
        self.assertEqual(self.git("show", "HEAD:data/defaults.json"), '{"retries": 2}')
        self.assertNotIn("data/cache.bin", self.git("ls-files").splitlines())
        (self.root / "data" / "defaults.json").unlink()  # A deletion there is staged too.
        execution._commit(self.root)
        self.assertNotIn("data/defaults.json", self.git("ls-files").splitlines())
        self.assertNotIn("data/cache.bin", self.git("ls-tree", "-r", "--name-only", "HEAD").splitlines())

    def test_job_changing_a_tracked_file_below_an_ignored_directory_completes(self):
        self.track_ignored_resource()
        with self.runner.open("a") as script:
            script.write("(root/'data').mkdir(exist_ok=True); "
                         "(root/'data'/'defaults.json').write_text('{\"retries\": 2}\\n')\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(self.git("show", job["branch"] + ":data/defaults.json"), '{"retries": 2}')
        self.assertEqual(self.git("show", "HEAD:data/defaults.json"), '{"retries": 1}')
        self.assert_original_unchanged()

    def test_delivered_candidate_is_exported_once_beside_the_original(self):
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        record = self.read(job, "export.json")
        self.assertEqual(set(record), {"schema_version", "name", "path", "commit", "created_at", "status", "url"})
        self.assertEqual((record["schema_version"], record["status"], record["url"]), (1, "saved", None))
        self.assertRegex(record["name"], r"\Aoriginal-nanolized-\d{8}-\d{6}\Z")
        export = Path(record["path"])
        self.assertEqual(export, self.base / record["name"])

        def exported(*arguments):
            return subprocess.check_output(["git", *arguments], cwd=export, text=True).strip()

        self.assertEqual(exported("rev-parse", "HEAD"), record["commit"])
        self.assertEqual((exported("rev-list", "--count", "HEAD"), exported("symbolic-ref", "--short", "HEAD")),
                         ("1", "main"))
        self.assertEqual(exported("log", "-1", "--format=%an <%ae>|%s"), "nanolize <nanolize@localhost>|"
                         "nanolize delivery of job " + job["job_id"] + " (completed_with_gaps)")
        self.assertEqual(exported("rev-parse", "HEAD^{tree}"), self.git("rev-parse", job["branch"] + "^{tree}"))
        self.assertEqual(exported("status", "--porcelain"), "")
        self.assertNotIn("nanolized", json.dumps(result))  # Private: nothing public, nothing pushed.
        # A delivery interrupted after the export is delivered again; the one export is kept.
        public = self.private(job, "public.json")
        public.write_text(json.dumps({**json.loads(public.read_text()), "status": "running", "result": None}))
        execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        self.assertEqual(self.read(job, "export.json"), record)
        self.assertEqual([path.name for path in self.base.glob("*nanolized*")], [record["name"]])
        self.assert_original_unchanged()

    def test_export_failure_is_recorded_and_never_changes_the_job_status(self):
        controller = self.controller()
        job, config = self.direct_job(controller)
        def unreadable(repository, commit, destination):  # the delivered tree, read only by the export
            raise RuntimeError("Git operation failed: tree unreadable")

        with patch.object(execution, "write_commit_tree", unreadable):
            execution._pipeline(config)
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")
        record = self.read(job, "export.json")
        self.assertEqual((record["status"], record["error"]), ("failed", "Git operation failed: tree unreadable"))
        self.assertEqual(list(self.base.glob("*nanolized*")), [])  # The staging folder is gone too.

    def test_the_local_copy_keeps_every_file_and_a_same_second_copy_gets_its_own_name(self):
        # git archive would drop export-ignore paths and rewrite export-subst files.
        delivered = self.base / "job" / "worktree"
        (delivered / "tests").mkdir(parents=True)
        (delivered / ".gitattributes").write_text("tests export-ignore\nversion.txt export-subst\n")
        (delivered / "version.txt").write_text("$Format:%H$\n")
        (delivered / "tests" / "run.sh").write_text("#!/bin/sh\n")
        (delivered / "tests" / "run.sh").chmod(0o755)
        for arguments in (["init", "--quiet"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "x"]):
            subprocess.run(["git", *arguments], cwd=delivered, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=delivered, text=True).strip()
        config = {"job_dir": str(self.base / "job"), "root": str(self.root), "job_id": "a" * 32}
        with patch("time.strftime", return_value="20260101-000000"):
            (self.base / "original-nanolized-20260101-000000").mkdir()  # an earlier delivery this second
            execution._export_delivery(config, commit, "succeeded")
        record = json.loads((self.base / "job" / "export.json").read_text())
        self.assertEqual(record["name"], "original-nanolized-20260101-000000-aaaaaaaa")
        export = Path(record["path"])
        self.assertEqual(subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=export, text=True).strip(),
                         subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=delivered, text=True).strip())
        self.assertEqual((export / "version.txt").read_text(), "$Format:%H$\n")
        self.assertTrue(os.access(export / "tests" / "run.sh", os.X_OK))

    def test_export_preserves_git_modes_when_the_filesystem_mode_is_ignored(self):
        job_dir = self.base / "job"
        delivered = job_dir / "worktree"
        delivered.mkdir(parents=True)
        (delivered / "start script.sh").write_bytes(b"#!/bin/sh\n")
        (delivered / "plain.sh").write_bytes(b"#!/bin/sh\n")
        (delivered / "readme.txt").write_bytes(b"Example\n")
        execution._git(delivered, "init", "--quiet", "--template=")
        execution._git(delivered, "add", "--chmod=-x", "--", "plain.sh", "readme.txt")
        execution._git(delivered, "add", "--chmod=+x", "--", "start script.sh")
        execution._git(delivered, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                       "commit", "--quiet", "-m", "Delivery")
        commit = execution._text_git(delivered, "rev-parse", "HEAD")
        config = {"job_dir": str(job_dir), "root": str(self.root), "job_id": "a" * 32}

        with patch.dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.filemode",
                        GIT_CONFIG_VALUE_0="false"):
            execution._export_delivery(config, commit, "succeeded")

        record = json.loads((job_dir / "export.json").read_text())
        self.assertEqual(record["status"], "saved", record)
        export = Path(record["path"])
        original_tree = execution._text_git(delivered, "ls-tree", "-r", commit)
        self.assertEqual(execution._text_git(export, "ls-tree", "-r", "HEAD"), original_tree)

    def test_commit_rejects_previously_staged_private_namespace(self):
        path = self.root / ".nanolize-previous" / "private.py"
        path.parent.mkdir()
        path.write_text("SECRET = 1\n")
        self.git("add", str(path))
        with self.assertRaisesRegex(ValueError, "Private analysis"):
            execution._commit(self.root)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.original_head)

    def write_runner(self, mode="success", delay=0):
        lines = [
            "from pathlib import Path",
            "import json, os, sys, time",
            "root=Path(sys.argv[1]); job=Path(sys.argv[2])",
            "sys.stdin.read()",
            "(job/'runner-entered').write_text('entered')",
            "(job/'environment-audit.json').write_text(json.dumps({'auth_present':any(key in os.environ for key in ['NANOLIZE_EXECUTION_TOKEN','NANOLIZE_RUNNER_SECRET','OPENAI_API_KEY'])}))",
            f"time.sleep({delay!r})",
        ]
        if mode != "budget":
            body = "def read(config, key, default):\n    return config.get(key, default)\n"
            if mode == "regression":
                body = "def read(config, key, default):\n    return config.get(key) or default\n"
            lines.extend(
                ["(root/'core.py').write_text(" + repr(body) + ")", "(root/'extra.py').unlink(missing_ok=True)"]
            )
        if mode == "candidate-failure":
            lines.append("(root/'artifact.bin').write_bytes(b'not allowed')")
        self.runner.write_text("\n".join(lines) + "\n")

    def controller(self, **kwargs):
        # These fixtures' offline runners exercise the fixed pipeline; controller jobs have their own tests.
        kwargs.setdefault("strategy", "fixed")
        return execution.ExecutionController(
            self.root,
            self.manifest,
            self.state,
            runner_argv=[sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"],
            allow_execution=True,
            **kwargs,
        )

    def selection(self, controller, percent=50):
        return {
            "schema_version": 3,
            "manifest_sha256": controller.plan["manifest_sha256"],
            "retain_percent": percent,
            "locked": [],
            "excluded": ["extra"],
        }

    def wait(self, controller, job, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = controller.status(job["job_id"])
            if result["status"] in execution.TERMINAL:
                return result
            time.sleep(0.05)
        self.fail("Background execution did not reach a terminal status")

    def cancel(self, controller, job, timeout=60):
        """Cancel and wait for the settled record. On a busy machine the first confirmation can
        come before the process group has exited; an owner then releases again (cleanup)."""
        result = self.wait(controller, controller.cancel(job["job_id"]), timeout)
        deadline = time.monotonic() + 30
        while result.get("cleanup_pending") and time.monotonic() < deadline:
            time.sleep(0.05)
            result = controller.cleanup(job["job_id"])
        return result

    def private(self, job, filename):
        directory = self.state / "jobs" / job["job_id"]
        if filename in {"runner-entered", "environment-audit.json", "count", "prompt-1", "prompt-2"}:
            return directory / "authoring/.nanolize-rewrite" / filename
        return directory / filename

    def assert_original_unchanged(self):
        self.assertEqual(self.git("rev-parse", "HEAD"), self.original_head)
        self.assertEqual(self.git("symbolic-ref", "--short", "HEAD"), "main")
        self.assertEqual((self.root / "core.py").read_bytes(), self.original_source)
        self.assertTrue((self.root / "extra.py").is_file())
        self.assertEqual(self.git("status", "--porcelain"), "")

    def scripted_runner(self, actions):
        """One action per author call; the last action repeats.

        nothing: exit 1 without output. limit: exit 1 after reporting an account usage limit
        the way `codex exec --json` does. tests: correct code plus a forbidden test
        file. good/bad: correct or regressing code after removing any tests/
        draft. plain: correct code, leaving other drafts alone. commit, remote,
        alternates and gitfile: correct code, then a commit, a remote, a link to
        another object store or a .git pointer file in the authoring repository.
        shadow: correct code plus a root module named like an installed package.
        submodule: correct code plus a file in third_party/library, which good removes again.
        gitmodules: correct code plus a .gitmodules of the author's own.
        Every call records its prompt and the feedback it saw.
        """
        self.runner.write_text(
            "from pathlib import Path\nimport json, shutil, subprocess, sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); (control / ('prompt-' + str(n))).write_text(prompt)\n"
            "feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"actions = {actions!r}\n"
            "action = actions[min(n, len(actions)) - 1]\n"
            "if action == 'nothing': sys.exit(1)\n"
            "if action == 'limit':\n"
            "    message = 'You have hit your usage limit. Try again at 2:49 PM.'\n"
            "    print(json.dumps({'type': 'error', 'message': message}))\n"
            "    print(json.dumps({'type': 'turn.failed', 'error': {'message': message}})); sys.exit(1)\n"
            "if action != 'plain': shutil.rmtree(root / 'tests', ignore_errors=True)\n"
            f"(root / 'core.py').write_text({BAD!r} if action == 'bad' else {GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n"
            "if action == 'tests':\n"
            "    (root / 'tests').mkdir(); (root / 'tests' / 'test_mine.py').write_text('assert True\\n')\n"
            "git = ['git', '-C', str(root), '-c', 'user.name=Runner', '-c', 'user.email=runner@example.test']\n"
            "if action == 'commit':\n"
            "    subprocess.run(git + ['add', 'core.py'], check=True)\n"
            "    subprocess.run(git + ['commit', '-qm', 'Agent habit'], check=True)\n"
            "if action == 'remote': subprocess.run(git + ['remote', 'add', 'origin', 'https://example.test/r.git'], check=True)\n"
            "if action == 'alternates': (root / '.git/objects/info').mkdir(parents=True, exist_ok=True); "
            "(root / '.git/objects/info/alternates').write_text('/elsewhere/objects\\n')\n"
            "if action == 'gitfile': shutil.rmtree(root / '.git'); (root / '.git').write_text('gitdir: /elsewhere\\n')\n"
            "if action == 'shadow': (root / 'regex.py').write_text('WORD = 1\\n')\n"
            "if action == 'submodule':\n"
            "    (root / 'third_party' / 'library').mkdir(parents=True, exist_ok=True)\n"
            "    (root / 'third_party' / 'library' / 'hidden.py').write_text('VALUE = 1\\n')\n"
            "if action == 'gitmodules':\n"
            "    (root / '.gitmodules').write_text('[submodule \"mine\"]\\n\\tpath = mine\\n\\turl = ../mine.git\\n')\n"
            "if action == 'good': shutil.rmtree(root / 'third_party', ignore_errors=True)\n"
        )

    def control(self, job, name):
        return self.private(job, "authoring/.nanolize-rewrite/" + name)

    def read(self, job, name):
        return json.loads(self.private(job, name).read_text())

    def explain(self, job):
        failure = self.private(job, "failure.json")
        return str(job) + (" " + failure.read_text() if failure.exists() else "")

    def direct_job(self, controller, key="direct"):
        with patch.object(controller, "_launch"):
            job = controller.submit(self.selection(controller), key)
        return job, json.loads(self.private(job, "config.json").read_text())

    def await_file(self, path, timeout=30):
        deadline = time.monotonic() + timeout
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.03)
        self.assertTrue(path.exists(), str(path))

    def await_job_exit(self, controller, job):
        resource = controller._resource(self.private(job, "."))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if controller._backend.poll(resource["handle"], owner=resource["owner"])["terminal"]:
                return
            time.sleep(.03)
        self.fail("The owned worker did not exit after saving its terminal result")

    def test_default_review_core_and_explicit_full_scope_keep_the_same_foundations(self):
        self.manifest["checks"].append({"name": "export-contract", "argv": [sys.executable, "-c",
            "from extra import export; print(export(7))"], "capabilities": ["extra"], "compare": "output"})
        core = self.controller()
        full = self.controller(scope_preset="all")
        self.assertEqual(core.plan["selection"]["kept"], ["app", "core"])
        self.assertEqual(full.plan["selection"]["kept"], ["app", "core", "extra"])
        self.assertEqual(core.plan["manifest"], full.plan["manifest"])
        self.assertFalse(next(n for n in full.plan["capabilities"] if n["id"] == "extra")["required"])
        with patch.object(core, "_launch"):
            chosen = {**self.selection(core), "excluded": []}
            job = core.submit(chosen, "custom-full")
        saved = json.loads(self.private(job, "config.json").read_text())
        self.assertEqual(saved["selection"]["excluded"], [])

    def test_full_pipeline_commits_only_new_branch_and_keeps_evidence_private(self):
        controller = self.controller()
        with patch.dict(
            os.environ,
            {"NANOLIZE_EXECUTION_TOKEN": "private-test-token", "OPENAI_API_KEY": "private-test-key"},
        ):
            accepted = controller.submit(self.selection(controller), "one")
        result = self.wait(controller, accepted)
        if result["status"] != "completed_with_gaps":
            details = self.private(result, "failure.json")
            self.fail(
                str(result)
                + " "
                + (
                    details.read_text()
                    if details.exists()
                    else self.private(result, "verification.json").read_text()
                )
            )
        self.assert_original_unchanged()
        self.assertEqual(result["result"]["budget_status"], "met")
        self.assertEqual(result["status_url"], "/api/jobs/" + result["job_id"])
        self.assertIn(
            "return config.get(key, default)", self.git("show", result["branch"] + ":core.py")
        )
        self.assertTrue(self.private(result, "baseline.json").is_file())
        self.assertTrue(self.private(result, "verification.json").is_file())
        self.assertTrue(self.private(result, "result.html").is_file())
        self.assertTrue(self.private(result, "worktree").is_dir())
        self.assertFalse(
            json.loads(self.private(result, "environment-audit.json").read_text())["auth_present"]
        )
        public = json.dumps(result)
        for value in (
            str(self.base),
            "runner.py",
            "argv",
            "private-test-token",
            "private-test-key",
            "baseline_path",
        ):
            self.assertNotIn(value, public)
        self.assertNotIn("published", result["result"])

    def test_runner_paths_beside_the_original_are_allowed(self):
        # A working root named after the repository shares its path as a text prefix; a
        # substring guard used to fail every such job at its first author call.
        self.state = self.base / "original-nanolize" / "state"
        controller = self.controller()
        result = self.wait(controller, controller.submit(self.selection(controller), "sibling"))
        failure = self.private(result, "failure.json")
        self.assertEqual(result["status"], "completed_with_gaps", failure.read_text() if failure.exists() else result)
        self.assertTrue(self.private(result, "runner-entered").is_file())
        self.assert_original_unchanged()

    def test_the_default_runner_loads_no_plugins_or_apps(self):
        # Before: codex exec loaded the owner's plugins, so the source-free author could call
        # nanolize's own MCP tools (which read the original) or connectors such as mail.
        argv = execution.DEFAULT_RUNNER
        flags = {argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--disable"}
        self.assertLessEqual({"plugins", "apps"}, flags)
        controller = execution.ExecutionController(self.root, self.manifest, self.state, allow_execution=True)
        with patch.object(execution.shutil, "which", return_value="/usr/bin/codex"):  # codex need not be installed
            job, config = self.direct_job(controller)
        self.assertEqual(config["runner_argv"][:7], ["codex", "exec", "--json", "--disable", "plugins", "--disable", "apps"])

    def test_a_large_resource_starts_a_review_and_the_total_limit_refusal_names_the_largest_files(self):
        # Before: a resource over 2 MiB (requests' ext/requests-logo.ai) made the snapshot incomplete
        # and the review refused to start with no word on which file or which limit.
        (self.root / "ext").mkdir()
        (self.root / "ext" / "logo.ai").write_bytes(b"\0" * (2 * 1024 * 1024 + 37344))
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Logo")
        execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        # A resource that is neither source, a test nor a dependency file counts nothing against the limit
        # (llm-awq: 190 MB, most of it demo media, did not start at the 128 MiB limit): it is hashed as it is
        # read. The limit is on the files a snapshot reads whole, and its refusal names those.
        with patch("nanolize.repository.MAX_TOTAL_BYTES", 2 * 1024 * 1024):
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        with patch("nanolize.repository.MAX_TOTAL_BYTES", 300), \
                self.assertRaisesRegex(ValueError, r"snapshot is incomplete: Total byte limit exceeded: \d+ bytes of "
                                       r"source, test and dependency files in scope, limit 300; \d of 3 such files "
                                       r"not read; largest: extra\.py \(\d+ bytes\)"):
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")

    def test_a_review_names_what_its_snapshot_noted_and_why_it_is_refused(self):
        # issue #64 (SWE-agent): a review was refused for a link under docs to a directory of images and a
        # Python 2 file among the tests' data. Neither is production source: the review starts, and its
        # controller holds what the snapshot noted, for the receipt and the page.
        (self.root / "tests" / "data").mkdir()
        (self.root / "tests" / "data" / "python2.py").write_text("print 'old'\n")
        (self.root / "assets").mkdir()
        (self.root / "assets" / "logo.svg").write_text("<svg/>\n")
        (self.root / "docs").mkdir()
        os.symlink("../assets", self.root / "docs" / "readme_assets")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Data and a link")
        controller = execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        self.assertEqual(controller.inventory_notes, [
            "Noted when the original was read, and no reason against it: 1 link to a directory without production "
            "source is kept as a link (docs/readme_assets).",
            "Noted when the original was read, and no reason against it: 1 Python file that is no production source "
            "does not parse (tests/data/python2.py)."])
        self.assertTrue(controller._config["original"]["complete"])
        # A production file that does not parse, which the selection uses (no capability owns it), refuses the
        # review, and the refusal names it. Before: the words were read from a second snapshot taken without
        # the analysis, which has none for a file that only failed to parse, and the message ended after
        # "its snapshot is incomplete: ".
        (self.root / "broken.py").write_text("def broken(\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Broken")
        with self.assertRaisesRegex(ValueError, r"^The selection uses files of the original that nanolize could not "
                                                r"read or parse: Python analysis unavailable for broken\.py: "
                                                r"SyntaxError \(a file of no capability, which every selection keeps: "
                                                r"give it to a capability outside the core\)\. Repair them"):
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        # What stops every review is still said as the snapshot's own reason: a link that leaves the repository.
        (self.root / "broken.py").unlink()
        os.symlink(self.runner, self.root / "outside.py")
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "A link out")
        with self.assertRaisesRegex(ValueError, r"its snapshot is incomplete: Skipped external symbolic link: "
                                                r"outside\.py$"):
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        # More reasons than the refusal names: it says how many more there are (review A-22). Before: the first
        # five and nothing else, so that an owner who cleared five was refused again.
        for index in range(5):
            os.symlink(self.runner, self.root / ("outside%d.py" % index))
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "Six links out")
        with self.assertRaisesRegex(ValueError, r"its snapshot is incomplete: (Skipped external symbolic link: "
                                                r"outside\d?\.py; ){5}and 1 more$"):
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        # A link among the tests that leads nowhere is used by every selection: the refusal says that, and does
        # not advise to leave a capability out, which no test file belongs to (review A-21).
        for link in self.root.glob("outside*.py"):
            link.unlink()
        os.symlink("gone", self.root / "tests" / "data" / "latest")
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "A link that leads nowhere among the tests")
        with self.assertRaisesRegex(execution.SelectionUnreadable, (
                r": Cannot resolve tests/data/latest: FileNotFoundError \(a test file, and every selection uses the "
                r"tests\)\. Repair them in the original and commit, or do what is said of each$")) as refused:
            execution.ExecutionController(self.root, self.manifest, self.state, strategy="fixed")
        self.assertEqual(refused.exception.public, (
            "This selection cannot start a job: it uses 1 file of the original that nanolize could not read or "
            "parse. 1 file is used by every selection: the owner of the review has to repair it in the original."))

    def test_a_file_that_does_not_parse_refuses_only_a_selection_that_uses_it(self):
        # mypy: test-data/unit/lib-stub/blocker.pyi is source by its name and written not to parse, and no
        # review of the repository started. A review is now refused for such a file only where the selection
        # uses it, and then by the file's name; left out, the job runs to its end and no baseline or
        # comparison calls the original incomplete.
        (self.root / "stubs").mkdir()
        (self.root / "stubs" / "blocker.py").write_text("def broken(\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A stub that does not parse")
        self.original_head = self.git("rev-parse", "HEAD")
        refusal = (r"^The selection uses files of the original that nanolize could not read or parse: Python analysis "
                   r"unavailable for stubs/blocker\.py: SyntaxError \(%s\)\. Repair them in the original and commit, "
                   r"or do what is said of each"
                   # And, for a Python file that does not parse: which Python read it, and that a file written for a
                   # newer one is no fault of the original.
                   + re.escape(execution.PARSED_BY % sys.version_info[:2]) + "$")
        carried = refusal % "carried into every candidate: take it off the carry list"
        # No capability owns it: it is kept with every selection.
        with self.assertRaisesRegex(ValueError, refusal % "a file of no capability, which every selection keeps: "
                                                          "give it to a capability outside the core"):
            self.controller()
        # Carried, a file of no capability is in every candidate of every selection (review A-2). Before: the
        # review started and said "does not use it", and its job ended failed, every comparison unverified for
        # the candidate's own incomplete snapshot.
        with self.assertRaisesRegex(execution.SelectionUnreadable, carried) as refused:
            self.controller(carry=["stubs/blocker.py"])
        self.assertEqual(refused.exception.public, (
            "This selection cannot start a job: it uses 1 file of the original that nanolize could not read or "
            "parse. 1 file is used by every selection: the owner of the review has to repair it in the original."))
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        controller = self.controller()  # the selection a review opens with leaves it out
        self.assertEqual(controller.inventory_notes, [
            "Not read or not parsed when the original was read, and no reason against this selection, which does "
            "not use it: stubs/blocker.py."])
        self.assertEqual((controller._config["original"]["complete"], controller.plan["complete"]), (False, True))
        # Kept, the refusal names the capability to leave out, and says the same without the file's name for
        # the review's page (review A-5).
        with self.assertRaisesRegex(execution.SelectionUnreadable,
                                    refusal % "a file of what the selection keeps: leave out stubs") as refused:
            controller.submit({**self.selection(controller), "excluded": ["extra"]}, "keeps-the-stub")
        self.assertEqual(refused.exception.public, (
            "This selection cannot start a job: it uses 1 file of the original that nanolize could not read or "
            "parse. 1 file belongs to capabilities the selection keeps: leave those out (stubs)."))
        # Carried, a file of a capability goes with it: it is in every candidate of a selection that keeps the
        # stubs and in none of a selection that leaves them out. A review that opens without the stubs starts
        # with the file on its carry list and says of it what it says of the file that is not carried; a
        # selection that keeps the stubs is refused for it, at a Submit and where a review opens with everything.
        # (Before, a carried file was in every candidate whatever was selected, and no such review started.)
        without = self.controller(carry=["stubs/blocker.py"])
        self.assertEqual((without.plan["selection"]["carry_left_out"], without.inventory_notes),
                         (["stubs/blocker.py"], controller.inventory_notes))
        # The refusal says what clears it for such a file: off the carry list, or its capability out. And the
        # sentence for the review's page no longer says "used by every selection", which is true only of a
        # carried file that no capability holds (above).
        with_stubs = refusal % ("kept as the original's with what the selection keeps: take it off the carry list, "
                                "or leave out stubs")
        with self.assertRaisesRegex(execution.SelectionUnreadable, with_stubs) as refused:
            without.submit({**self.selection(without), "excluded": ["extra"]}, "carries-the-stub")
        self.assertEqual(refused.exception.public, (
            "This selection cannot start a job: it uses 1 file of the original that nanolize could not read or "
            "parse. 1 file belongs to capabilities the selection keeps: leave those out (stubs)."))
        with self.assertRaisesRegex(execution.SelectionUnreadable, with_stubs):
            self.controller(carry=["stubs/blocker.py"], scope_preset="all")
        self.manifest["carry"] = ["stubs/blocker.py"]
        self.assertEqual(self.controller().plan["selection"]["carry_left_out"], ["stubs/blocker.py"])
        with self.assertRaisesRegex(ValueError, with_stubs):
            self.controller(scope_preset="all")
        del self.manifest["carry"]
        result = self.wait(controller, controller.submit(
            {**self.selection(controller), "excluded": ["extra", "stubs"]}, "leaves-the-stub-out"), timeout=180)
        failure = self.private(result, "failure.json")
        self.assertEqual(result["status"], "completed_with_gaps", failure.read_text() if failure.exists() else result)
        baseline = json.loads(self.private(result, "baseline-result.json").read_text())
        report = json.loads(self.private(result, "verification.json").read_text())
        for record in (baseline, report):
            self.assertFalse({issue["code"] for issue in record.get("issues", [])}
                             & {"incomplete_snapshot", "incomplete_baseline"}, record.get("issues"))
        self.assertIn("Not read or not parsed when the original was read, and no reason against this selection, which "
                      "does not use it: stubs/blocker.py.", report["limitations"])
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_a_job_has_no_task_assessment_to_configure(self):
        # A job assesses no tasks: its owner has no setting for one, and its configuration and record hold none.
        with self.assertRaisesRegex(TypeError, "task_effort"):
            self.controller(task_effort={"enabled": False})
        controller = self.controller()
        self.assertNotIn("task_effort", controller._config)
        job, config = self.direct_job(controller)
        self.assertNotIn("task_effort", config)
        self.assertNotIn("task_effort_enabled", config["selection"])
        self.assertNotIn("task_effort_enabled", job)
        # A selection that names the switch is refused like any field a selection does not have.
        with patch.object(controller, "_launch", side_effect=AssertionError("launched")), \
                self.assertRaisesRegex(ValueError, "Invalid selection fields for schema_version"):
            controller.submit({**self.selection(controller), "task_effort_enabled": False}, "switched")

    def test_runner_argv_naming_the_original_or_verifier_workspace_or_no_executable_is_refused_at_submit(self):
        # An ancestor of the original checkout exposes it too. Before: the job failed at its first
        # author call, after the baseline, facts and test design, with no resume.
        runner = [sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"]
        for argv in (runner + ["--add-dir=" + str(self.root)], runner + ["--add-dir=" + str(self.root.parent)],
                     [str(self.base / "missing-runner")]):
            with self.subTest(argv=argv[-1]):
                controller = execution.ExecutionController(self.root, self.manifest, self.state, allow_execution=True,
                                                           strategy="fixed", runner_argv=argv)
                with self.assertRaises(execution.RunnerArgvRefused):
                    controller.submit(self.selection(controller), "refused")
                self.assertFalse((self.state / "jobs").exists())
                self.assert_original_unchanged()

    def test_runner_argv_guard_refuses_ancestors_private_job_state_and_aliases(self):
        config = {"root": "/work/original", "job_dir": "/work/state/jobs/abc"}
        cwd = "/work/state/jobs/abc/authoring"
        exposed = ("--add-dir=/work", "/", "/work/state", "--cd=/work/state/jobs/abc", "/work/state/jobs/abc/",
                   "/work/state/jobs/abc/plan.json", "/work/state/jobs/other/worktree", "/work/./original",
                   "/work//original/core.py", "/work/state/jobs/abc/authoring/../worktree", "..",
                   "../baseline.json", "--add-dir=..", "PATH=/bin:/work", "/work/x/../original")
        allowed = ("/work/state/jobs/abc/authoring", "/work/state/jobs/abc/authoring/.nanolize-rewrite/contract.json",
                   "/work/original-nanolize/state", "/work/originals", "-", "--json", 'approval_policy="never"',
                   "gpt-5/mini", "./notes", "https://api.example.test/v1", "workspace-write", "original")
        for item in exposed:
            with self.subTest(exposed=item):
                self.assertTrue(execution._runner_argv_exposes([item], config, cwd))
        for item in allowed:
            with self.subTest(allowed=item):
                self.assertFalse(execution._runner_argv_exposes([item], config, cwd))

    def test_runner_argv_guard_refuses_what_the_harness_names_as_private_for_the_job(self):
        from nanolize import codex_boundary, confinement
        with tempfile.TemporaryDirectory(prefix="nanolize-argv-") as made:
            base = Path(made).resolve()
            root, partner = base / "original", base / "partner"
            # A review's state (its jobs beside its reviews, run pages and structure indexes) and a controller's own.
            for state, jobs in ((base / "run" / "state", base / "run" / "state" / "jobs"), (base / "own", base / "own")):
                job = jobs / "jobs" / ("ab" * 16)
                job.mkdir(parents=True)
                (jobs / "registry.lock").write_text("")
                config = {"root": str(root), "job_dir": str(job),
                          "pair": {"partner_root": str(partner), "partner_job_dir": str(base / "draft" / "jobs" / ("cd" * 16))}}
                cwd, trees = str(job / "authoring"), Path(os.path.realpath(confinement.scratch_of(job.name)))
                private = codex_boundary.private_paths(config)
                self.assertTrue({str(partner), str(trees)} <= set(private), private)
                self.assertTrue(any(Path(state / "code-index").is_relative_to(path) for path in private), private)
                exposed = (str(state / "code-index" / "0123" / "codegraph.db"), "--read=" + str(state / "code-index"),
                           str(state / "code-index") + "/", str(state / "runs" / "page" / "record.json"),
                           str(state / "reviews"), str(trees), str(trees / "copy" / "tests" / "test_it.py"),
                           "--add-dir=" + str(trees.parent), str(partner / "src"), str(base / "draft" / "jobs"),
                           # The whole reports of the scope checks of the run's plans, beside the indexes.
                           str(state / "scope-checks" / "0123456789abcdef.json"), "--read=" + str(state / "scope-checks"),
                           # Glued to an option, which is no path-like run by itself. Before: only the original's
                           # root and the job's worktree were looked for in the raw text, and these passed.
                           "-I" + str(state / "code-index"), "-I" + str(state / "code-index" / "0123" / "codegraph.db"),
                           "-L" + str(state / "scope-checks"), "x" + str(state / "scope-checks" / "0123456789abcdef.json"))
                allowed = (cwd, str(job / "authoring" / ".nanolize-rewrite" / "contract.json"),
                           str(base / "run" / "claude-runners.json"), str(base / "run" / "test-env" / "bin" / "python"),
                           str(state) + "-old/code-index", str(base / "partner-notes"), "code-index", "--json",
                           "-I" + str(state) + "-old/code-index", "-I" + str(state / "code-index") + "-old", "-Icode-index",
                           "-I" + str(state / "scope-checks") + "2", "-I" + cwd)
                for item in exposed:
                    with self.subTest(state=state.name, exposed=item):
                        self.assertTrue(execution._runner_argv_exposes(["runner", item], config, cwd))
                # For a fork too, which reads no store itself and whose sessions are kept from the one of the
                # job it was forked from: at its default place, and made with an output elsewhere.
                for directory in (jobs / "forks" / (job.name + "-0123abcd"), base / "forks-elsewhere" / state.name):
                    fork = {"root": str(root), "job_dir": str(directory), "fork_of": {"job_dir": str(job), "job_id": job.name}}
                    for item in ("-I" + str(state / "code-index"), "-L" + str(state / "scope-checks"),
                                 str(state / "code-index" / "0123" / "codegraph.db"), str(state / "scope-checks")):
                        with self.subTest(state=state.name, fork=directory.name, item=item):
                            self.assertTrue(execution._runner_argv_exposes(["runner", item], fork, str(directory / "authoring")))
                    for item in (str(directory / "authoring" / "x.py"), "-I" + str(state) + "-old/code-index", "--json"):
                        with self.subTest(state=state.name, fork=directory.name, allowed=item):
                            self.assertFalse(execution._runner_argv_exposes(["runner", item], fork, str(directory / "authoring")))
                for item in allowed:
                    with self.subTest(state=state.name, allowed=item):
                        self.assertFalse(execution._runner_argv_exposes(["runner", item], config, cwd))

    def test_runner_argv_guard_compares_whole_path_segments(self):
        root, worktree = "/work/original", "/work/state/jobs/abc/worktree"
        exposed = (root, root + "/core.py", root + "/", "--add-dir=" + root, "-C" + root, '["' + root + '"]',
                   "'" + root + "'", root + ":/usr/bin", "PATH=/bin:" + root + "/bin", root + " extra", worktree,
                   worktree + "/x", "/work/original-nanolize:" + root)
        beside = ("/work/original-nanolize/state", "/work/original-nanolize-2", "/work/original.bak",
                  "/work/original_old", "/work/originals", "/work/state/jobs/abc/authoring",
                  "/work/state/jobs/abc/worktree-notes", "--add-dir=/work/original2/x", "original")
        for item in exposed:
            with self.subTest(item=item):
                self.assertTrue(execution._mentions_path(item, root) or execution._mentions_path(item, worktree))
        for item in beside:
            with self.subTest(item=item):
                self.assertFalse(execution._mentions_path(item, root) or execution._mentions_path(item, worktree))

    def test_allow_execution_and_selection_schema_are_strict(self):
        controller = execution.ExecutionController(
            self.root, self.manifest, self.state, allow_execution=False
        )
        with self.assertRaises(PermissionError):
            controller.submit(self.selection(controller), "no")
        self.assertFalse(self.state.exists())
        controller = self.controller()
        selection = self.selection(controller)
        variants = [
            {**selection, "repo": "/other"},
            {**selection, "argv": ["bad"]},
            {**selection, "prompt": "bad"},
            {**selection, "schema_version": True},
            {**selection, "manifest_sha256": "0" * 64},
            {**selection, "retain_percent": -1},
            {**selection, "retain_percent": 101},
            {**selection, "retain_percent": float("nan")},
            {**selection, "locked": ["unknown"]},
            {**selection, "excluded": ["core"]},
            {**selection, "locked": None},
            {**selection, "excluded": None},
        ]
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                controller.submit(value, "invalid")
        self.assertFalse(self.state.exists())
        with self.assertRaises(ValueError):
            controller.status("../../config")

    def test_source_changes_after_review_are_rejected_before_job_creation(self):
        controller = self.controller()
        (self.root / "core.py").write_text("def read(config,key,default): return 1\n")
        with self.assertRaises(execution.SourceVersionChanged):
            controller.submit(self.selection(controller), "stale")
        self.assertFalse(list((self.state / "jobs").glob("*/config.json")))
        self.assertFalse(list((self.state / "jobs").glob("*/public.json")))
        self.assertFalse(list((self.state / "jobs").glob("*/worktree")))
        self.assertEqual(self.git("branch", "--list", "codex/nanolize-*"), "")

    def test_a_branch_that_stands_where_the_jobs_branch_has_to_be_is_said_before_a_job_is_made(self):
        # Git keeps the branch codex as a file where codex/nanolize-<job id> needs a directory: adding the job's
        # worktree failed, after the job was made. It is refused at submission now, and names the branch.
        controller = self.controller()
        self.git("branch", "codex")
        with self.assertRaisesRegex(ValueError, "branch named codex"):
            controller.submit(self.selection(controller), "blocked")
        self.assertFalse(list((self.state / "jobs").glob("*/config.json")))
        self.git("branch", "-m", "codex", "codex-notes")
        job = controller.submit(self.selection(controller), "free")
        self.assertEqual(job["branch"], "codex/nanolize-" + job["job_id"])
        self.cancel(controller, job)

    def test_concurrent_idempotent_submissions_create_one_job_and_branch(self):
        controller = self.controller()
        chosen = self.selection(controller)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = list(pool.map(lambda _: controller.submit(chosen, "same-key"), range(2)))
        self.assertEqual(jobs[0]["job_id"], jobs[1]["job_id"])
        result = self.wait(controller, jobs[0])
        self.assertEqual(result["status"], "completed_with_gaps", result)
        with self.assertRaises(execution.IdempotencyConflict):
            controller.submit(self.selection(controller, 100), "same-key")
        self.assertEqual(len(list((self.state / "jobs").iterdir())), 1)
        self.assertEqual(len(self.git("branch", "--list", "codex/nanolize-*").splitlines()), 1)
        self.assertEqual(controller.submit(chosen, "same-key")["job_id"], result["job_id"])

    def test_workers_are_serialized_and_second_job_waits_queued(self):
        self.write_runner(delay=0.6)
        controller = self.controller()
        first = controller.submit(self.selection(controller), "first")
        deadline = time.monotonic() + 30
        while not self.private(first, "runner-entered").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(self.private(first, "runner-entered").exists())
        second = controller.submit(self.selection(controller), "second")
        self.assertEqual(second["status"], "queued")
        self.assertEqual(self.wait(controller, first)["status"], "completed_with_gaps")
        self.assertEqual(self.wait(controller, second)["status"], "completed_with_gaps")
        self.assert_original_unchanged()

    def test_runner_regression_and_unmet_budget_cannot_publish(self):
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "nanolize", str(remote))
        for mode in ("regression", "budget"):
            with self.subTest(mode=mode):
                self.write_runner(mode)
                controller = self.controller(publish_remote="nanolize", max_attempts=1)
                job = controller.submit(self.selection(controller), mode)
                result = self.wait(controller, job)
                # The regression stops repair at the attempt limit and is delivered with its failures.
                self.assertEqual(result["status"], "delivered_with_failures" if mode == "regression" else "failed",
                                 result)
                self.assertEqual(
                    subprocess.check_output(
                        ["git", "--git-dir", str(remote), "for-each-ref"], text=True
                    ),
                    "",
                )
                self.assert_original_unchanged()
                # Use another dedicated state for the next fixed runner profile.
                self.state = self.base / ("state-" + mode)

    def test_a_runner_exit_status_never_decides_acceptance(self):
        # Before: correct code from a runner that exited 1 failed delivery (nonbehavior_delivery_failure).
        self.write_runner()
        with open(self.runner, "a") as stream:
            stream.write("sys.exit(1)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual((result["result"]["repair"]["reason"], result["result"]["rewrite_progress"]["behavior_acceptance"]),
                         ("no_executed_failures", "passed"))
        self.assertEqual(result["result"]["warnings"], {"runner_exit_code": 1})
        self.assertEqual(self.read(job, "attempts/1/runner.json")["exit_code"], 1)
        self.assert_original_unchanged()

    def test_the_runner_stops_at_the_work_deadline_and_its_output_is_delivered(self):
        # A 12 s budget keeps a 3 s reserve. The runner writes correct code and then hangs: it is
        # stopped at the work deadline, and its output is verified and delivered in the reserve.
        # Before: it ran into the job deadline and the job stopped with nothing delivered.
        self.write_runner()
        with open(self.runner, "a") as stream:
            stream.write("time.sleep(60)\n")
        controller = self.controller(job_timeout=12)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["warnings"], {"runner_exit_code": 124})
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), GOOD)
        self.assertLess(self.read(job, "attempts/1/runner.json")["duration_seconds"], 10)
        self.assert_original_unchanged()

    def test_candidate_checks_are_additional_and_never_rewrite_baseline(self):
        self.write_runner("candidate-failure")
        checks = [
            {
                "name": "artifact-policy",
                "argv": [
                    sys.executable,
                    "-B",
                    "-c",
                    "from pathlib import Path; assert not Path('artifact.bin').exists()",
                ],
            }
        ]
        controller = self.controller(candidate_checks=checks)
        result = self.wait(controller, controller.submit(self.selection(controller), "candidate"))
        self.assertEqual(result["status"], "failed", result)
        baseline = json.loads(self.private(result, "baseline-result.json").read_text())
        self.assertEqual([item["name"] for item in baseline["checks"]], ["core-contract"])
        candidate = json.loads(self.private(result, "candidate-checks.json").read_text())
        self.assertFalse(candidate["all_passed"])
        self.assertEqual(result["result"]["verification_status"], "checks_passed")
        self.assertEqual(result["result"]["budget_status"], "met")

    def test_preexisting_baseline_failure_stops_before_authoring(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "raise SystemExit(1)"]
        self.manifest["checks"][0].pop("runtime")
        controller = self.controller()
        result = self.wait(controller, controller.submit(self.selection(controller), "gaps"))
        self.assertEqual(result["status"], "failed", result)
        self.assertIn("Behavior baseline did not pass", self.private(result, "failure.json").read_text())
        self.assertFalse(self.private(result, "runner-entered").exists())
        self.assert_original_unchanged()

    def test_missing_original_contract_blocks_before_owner_preparation(self):
        added = "from core import read\nassert read({}, 'x', 7)==7\n"
        prepare = [
            {
                "name": "add-original-characterization",
                "sandbox": "none",  # it names the job's plan, which a check that runs confined does not see
                "argv": [
                    sys.executable,
                    "-B",
                    "-c",
                    "from pathlib import Path; import sys; assert Path(sys.argv[1]).is_file(); "
                    "Path('tests/extra_contract.py').write_text(" + repr(added) + ")",
                    "{plan_path}",
                ],
            }
        ]
        self.manifest["checks"].append(
            {
                "name": "added-contract",
                "argv": [
                    sys.executable,
                    "-B",
                    "-c",
                    "import runpy; runpy.run_path('tests/extra_contract.py')",
                ],
                "inputs": ["tests/extra_contract.py"],
                "capabilities": ["core"],
                "role": "contract",
            }
        )
        controller = self.controller(prepare_checks=prepare)
        with self.assertRaisesRegex(ValueError, "check_inputs_unavailable"):
            controller.submit(self.selection(controller), "prepared")
        self.assertFalse(list((self.state / "jobs").glob("*/config.json")))
        self.assert_original_unchanged()

    def test_preparation_cannot_rewrite_original_source(self):
        changed = "def read(config,key,default): return default\n"
        prepare = [
            {
                "name": "invalid-preparation",
                "argv": [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; Path('core.py').write_text(" + repr(changed) + ")",
                ],
            }
        ]
        controller = self.controller(prepare_checks=prepare)
        result = self.wait(
            controller, controller.submit(self.selection(controller), "bad-preparation")
        )
        self.assertEqual(result["status"], "failed", result)
        self.assertFalse(self.private(result, "runner-entered").exists())
        self.assert_original_unchanged()

    def test_runner_cannot_rewrite_or_recapture_the_original_baseline(self):
        with self.runner.open("a") as stream:
            stream.write("(job/'contract.json').write_text('{}')\n")
        controller = self.controller()
        result = self.wait(
            controller, controller.submit(self.selection(controller), "tampered-baseline")
        )
        self.assertEqual(result["status"], "failed", result)
        self.assertFalse(self.private(result, "verification.json").exists())
        self.assertTrue(self.private(result, "baseline-result.json").exists())
        self.assert_original_unchanged()

    @unittest.skipUnless(os.name == "posix", "process crash recovery uses POSIX signals")
    def test_restart_marks_a_killed_queued_worker_failed(self):
        import signal

        self.write_runner(delay=1)
        controller = self.controller()
        first = controller.submit(self.selection(controller), "hold-slot")
        deadline = time.monotonic() + 30
        while not self.private(first, "runner-entered").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(self.private(first, "runner-entered").exists())
        second = controller.submit(self.selection(controller), "queued-crash")
        self.assertEqual(second["status"], "queued")
        os.kill(controller._workers[second["job_id"]].pid, signal.SIGKILL)
        controller._workers[second["job_id"]].wait(timeout=5)
        restarted = self.controller()
        failed = restarted.status(second["job_id"])
        self.assertEqual(failed["status"], "failed")
        self.assertNotIn(str(self.base), json.dumps(failed))
        self.assertEqual(self.wait(controller, first)["status"], "completed_with_gaps")

    def test_job_git_ignores_inherited_repository_variables(self):
        # Before: GIT_DIR, GIT_WORK_TREE and GIT_INDEX_FILE from the caller redirected job Git.
        other = self.base / "other"
        subprocess.run(["git", "init", "--quiet", str(other)], check=True)
        redirect = {"GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other),
                    "GIT_INDEX_FILE": str(other / ".git" / "index")}
        with patch.dict(os.environ, redirect):
            self.assertEqual(execution._text_git(self.root, "rev-parse", "HEAD"), self.original_head)
            tree = execution._candidate_tree(self.root)
        self.assertEqual((tree["head"], tree["tracked_clean"]), (self.original_head, True))
        self.assertIn("core.py", tree["files"])

    def test_github_result_urls_strip_credentials_and_reject_unknown_hosts(self):
        expected = "https://github.com/ORG/REPO/tree/codex%2Fresult"
        for url in (
            "git@github.com:ORG/REPO.git",
            "https://github.com/ORG/REPO.git",
            "https://private-test-token@github.com/ORG/REPO.git",
            "ssh://git@github.com/ORG/REPO.git",
        ):
            with self.subTest(url=url):
                self.assertEqual(execution._github_branch_url(url, "codex/result"), expected)
        for url in (
            "/tmp/local.git",
            "https://github.com.evil/ORG/REPO.git",
            "https://example.org/ORG/REPO",
            "git@example.org:ORG/REPO",
        ):
            with self.subTest(url=url):
                self.assertIsNone(execution._github_branch_url(url, "codex/result"))

    def test_idempotent_replay_returns_the_old_job_after_the_source_changes(self):
        controller = self.controller()
        selection = self.selection(controller)
        accepted = controller.submit(selection, "replay")
        self.assertEqual(self.wait(controller, accepted)["status"], "completed_with_gaps")
        (self.root / "core.py").write_text("# a later owner edit\n")
        self.assertEqual(controller.submit(selection, "replay")["job_id"], accepted["job_id"])
        with self.assertRaises(execution.SourceVersionChanged):
            controller.submit(selection, "new-run")

    def test_only_authorized_result_branch_is_pushed(self):
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "nanolize", str(remote))
        from test_execution_installation import ExecutionInstallationTests
        controller = self.controller(publish_remote="nanolize", installation_checks=ExecutionInstallationTests.installation_checks(self))
        result = self.wait(controller, controller.submit(self.selection(controller), "publish"))
        self.assertEqual(result["status"], "succeeded", result)
        refs = subprocess.check_output(
            ["git", "--git-dir", str(remote), "for-each-ref", "--format=%(refname)"], text=True
        ).splitlines()
        self.assertEqual(refs, ["refs/heads/" + result["branch"]])
        self.assert_original_unchanged()

    def test_job_survives_controller_owner_process_exit(self):
        self.write_runner(delay=0.3)
        payload = json.dumps(self.manifest)
        code = (
            "import json,sys; from nanolize.execution import ExecutionController; "
            "controller=ExecutionController(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3],"
            'runner_argv=[sys.executable,"-B",sys.argv[4],"{worktree}","{job_dir}"],allow_execution=True,strategy="fixed"); '
            'plan=controller.plan; selection={"schema_version":3,"manifest_sha256":plan["manifest_sha256"],"retain_percent":50,"locked":[],"excluded":["extra"]}; '
            'print(json.dumps(controller.submit(selection,"detached")))'
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(execution.__file__).resolve().parent.parent)
        accepted = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    code,
                    str(self.root),
                    payload,
                    str(self.state),
                    str(self.runner),
                ],
                env=env,
                text=True,
            )
        )
        controller = self.controller()
        result = self.wait(controller, accepted)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assert_original_unchanged()


class RejectedOutputTests(unittest.TestCase):
    """Rejected author output is a counted attempt with feedback, never a job crash."""

    setUp = ExecutionTests.setUp
    git = ExecutionTests.git
    write_runner = ExecutionTests.write_runner
    scripted_runner = ExecutionTests.scripted_runner
    controller = ExecutionTests.controller
    selection = ExecutionTests.selection
    wait = ExecutionTests.wait
    private = ExecutionTests.private
    control = ExecutionTests.control
    read = ExecutionTests.read
    explain = ExecutionTests.explain
    direct_job = ExecutionTests.direct_job
    await_job_exit = ExecutionTests.await_job_exit
    assert_original_unchanged = ExecutionTests.assert_original_unchanged

    def rejection_events(self, job):
        return [event for event in self.read(job, "public.json")["events"] if event["phase"] == "output_rejected"]

    def test_runner_without_output_is_a_rejected_attempt_with_feedback(self):
        # Before: the job failed, advertised resume, and resume always refused.
        self.scripted_runner(["nothing", "good"])
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "no-output"))
        self.assertEqual(job["status"], "completed_with_gaps", self.explain(job))
        self.assertEqual(job["result"]["attempts"], 2)
        self.assertEqual(job["result"]["rewrite_progress"]["rejected_attempts"], 1)
        self.assertEqual(self.read(job, "attempts/1/rejection.json")["reason"], "runner_failed_without_output")
        seen = json.loads(self.control(job, "seen-2.json").read_text())
        self.assertEqual(seen["rejected_output"]["attempt"], 1)
        self.assertIn("feedback.json", self.control(job, "prompt-2").read_text())
        # The public timeline names the rejection by code, never by path.
        events = self.rejection_events(job)
        self.assertEqual([event["codes"] for event in events], [["runner_failed_without_output"]])
        self.assertIn("tries again", events[0]["message"])
        self.assertNotIn(str(self.base), json.dumps(events))
        self.assert_original_unchanged()

    def test_forbidden_test_output_is_rejected_and_never_enters_the_candidate(self):
        # The second runner, like a fixed one, never deletes the earlier forbidden draft:
        # a rejected call's output is discarded, so it cannot block later attempts.
        self.scripted_runner(["tests", "plain"])
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "writes-test"))
        self.assertEqual(job["status"], "completed_with_gaps", self.explain(job))
        self.assertEqual(job["result"]["attempts"], 2)
        rejection = self.read(job, "attempts/1/rejection.json")
        self.assertEqual(rejection["reason"], "integration_rejected")
        self.assertIn("verifier-owned tests", rejection["message"])
        self.assertNotIn(str(self.base), json.dumps(rejection))
        self.assertIn("verifier-owned tests", json.loads(self.control(job, "seen-2.json").read_text())
                      ["rejected_output"]["message"])
        self.assertFalse(self.private(job, "worktree/tests/test_mine.py").exists())
        self.assertNotIn("tests/test_mine.py", self.git("ls-tree", "-r", "--name-only", job["branch"]))
        self.assertTrue(self.private(job, "attempts/1/rejected-output/tests/test_mine.py").is_file())
        self.assertFalse(self.private(job, "authoring/tests").exists())
        self.assertNotIn("tests/test_mine.py", json.dumps(self.rejection_events(job)))
        self.assert_original_unchanged()

    def test_rejections_count_against_an_owner_attempt_limit(self):
        self.scripted_runner(["nothing"])
        controller = self.controller(max_attempts=1)
        job = self.wait(controller, controller.submit(self.selection(controller), "limit"))
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["phase"], "budget_exhausted")
        self.assertFalse(job["resume_available"])
        self.assertIn("rejected", self.private(job, "failure.json").read_text())
        self.assertEqual(self.control(job, "count").read_text(), "1")
        # The public reason names the rejection; the private one keeps its message.
        self.assertEqual(job["error"], "The rewrite runner output was rejected (runner_failed_without_output) "
                                       "and the configured attempt limit was reached.")
        self.assertIn("without changing any generated file", self.read(job, "failure.json")["message"])
        self.assertIn("no author attempt remains", self.rejection_events(job)[-1]["message"])
        # Before: each resume made another author call past the owner's limit.
        self.await_job_exit(controller, job)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaises(execution.ResumeUnavailable):
            loaded.resume(job["job_id"])
        self.assertEqual(self.control(job, "count").read_text(), "1")
        self.assert_original_unchanged()

    def test_rejection_at_the_attempt_limit_delivers_the_last_verified_candidate(self):
        self.scripted_runner(["bad", "tests"])
        controller = self.controller(max_attempts=2)
        job = self.wait(controller, controller.submit(self.selection(controller), "limit-after-verified"))
        self.assertEqual(job["status"], "delivered_with_failures", self.explain(job))
        self.assertFalse(job["resume_available"])
        result = job["result"]
        self.assertEqual((result["attempts"], result["repair"]["reason"], result["stop_reason"]),
                         (2, "attempt_limit_reached", "attempt_limit_reached"))
        self.assertEqual(result["repair"]["failed_checks"], ["check-1"])
        self.assertEqual(result["rewrite_progress"]["rejected_attempts"], 1)
        verified = self.read(job, "attempts/1/candidate.json")["git_head"]
        self.assertEqual(self.git("rev-parse", job["branch"]), verified)
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), BAD)
        self.assertFalse(self.private(job, "worktree/tests/test_mine.py").exists())
        self.assert_original_unchanged()

    def test_a_final_rejection_is_sealed_so_a_resume_never_runs_it_again(self):
        # Before: recovery restored the progress saved before the rejected attempt and reran it.
        base = self.base
        cases = (("verified candidate", ["bad", "tests"], 2, crash_once(execution, "_result_view")),
                 ("no candidate", ["nothing"], 1, crash_once(
                     execution, "_event", lambda directory, phase, *args, **kwargs: phase == "output_rejected")))
        for label, actions, limit, crash in cases:
            with self.subTest(label):
                self.state = base / ("sealed-" + str(limit))
                self.scripted_runner(actions)
                controller = self.controller(max_attempts=limit)
                job, config = self.direct_job(controller, "sealed-" + str(limit))
                with crash, self.assertRaises(Crash):
                    execution._pipeline(config)
                sealed = self.read(job, "checkpoint.json")
                self.assertEqual((sealed["phase"], sealed["attempt"]), ("frozen", limit))
                self.assertEqual(sealed["progress"]["author_attempts"], limit)
                if limit == 1:
                    with self.assertRaises(execution.RejectedOutputLimit):
                        execution._pipeline(config)
                else:
                    execution._pipeline(config)
                    result = controller.status(job["job_id"])
                    self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
                    self.assertEqual((result["result"]["attempts"], result["result"]["repair"]["reason"]),
                                     (2, "attempt_limit_reached"))
                    self.assertEqual(self.git("rev-parse", job["branch"]),
                                     self.read(job, "attempts/1/candidate.json")["git_head"])
                self.assertEqual(self.control(job, "count").read_text(), str(limit))
                self.assert_original_unchanged()

    def test_repeated_rejections_pause_an_unbounded_job_and_resume_after_the_runner_is_fixed(self):
        # The status record invites a resume; it must work once the runner is fixed.
        self.scripted_runner(["nothing"])
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "pause-on-rejections"))
        self.assertEqual(job["status"], "failed", job)
        self.assertTrue(job["resume_available"], job)
        self.assertEqual(self.read(job, "failure.json")["type"], "RunnerOutputRejected")
        self.assertEqual(self.control(job, "count").read_text(), str(execution.MAX_CONSECUTIVE_REJECTIONS))
        self.assertEqual(job["error"], "The rewrite runner output was rejected repeatedly "
                                       "(last: runner_failed_without_output); fix the runner, then resume.")
        self.assertIn("pauses until the owner resumes it", self.rejection_events(job)[-1]["message"])
        self.scripted_runner(["good"])
        self.await_job_exit(controller, job)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], execution.MAX_CONSECUTIVE_REJECTIONS + 1)
        self.assert_original_unchanged()

    def test_a_runner_at_its_account_limit_pauses_at_once_and_resumes_cleanly(self):
        # Before: a usage-limit failure looked like "no output", spent three attempts in seconds
        # and told the owner to fix the runner.
        self.scripted_runner(["limit", "good"])
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "usage-limit"))
        self.assertEqual((job["status"], job["resume_available"]), ("failed", True), job)
        self.assertEqual(self.control(job, "count").read_text(), "1")
        self.assertEqual(job["error"], "The rewrite runner could not run: its account is at a usage or rate limit, or the "
                                       "model service refused or failed the session. What it said is in the job's private "
                                       "failure.json. Resume the job once the runner can run again.")
        self.assertIn("usage limit. Try again at 2:49 PM", self.read(job, "failure.json")["message"])
        rejection = self.read(job, "attempts/1/rejection.json")
        self.assertEqual(rejection["reason"], "runner_unavailable")
        self.assertIn("usage limit. Try again at 2:49 PM", rejection["message"])
        self.assertNotIn("consecutive_rejections", self.read(job, "checkpoint.json")["progress"])
        self.await_job_exit(controller, job)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assert_original_unchanged()

    def test_a_resume_after_the_pause_does_not_grant_another_run_of_rejections(self):
        # Before: the count lived for one launch, so every resume allowed three more.
        self.scripted_runner(["nothing"])
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "pause-twice"))
        self.assertEqual(self.read(job, "failure.json")["type"], "RunnerOutputRejected")
        self.await_job_exit(controller, job)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        paused = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual((paused["status"], self.read(job, "failure.json")["type"]), ("failed", "RunnerOutputRejected"))
        self.assertTrue(paused["resume_available"], paused)
        self.assertEqual(self.control(job, "count").read_text(), str(execution.MAX_CONSECUTIVE_REJECTIONS + 1))
        self.assertEqual(self.read(job, "checkpoint.json")["progress"]["consecutive_rejections"],
                         execution.MAX_CONSECUTIVE_REJECTIONS + 1)
        self.assert_original_unchanged()

    def test_each_frozen_checkpoint_is_sealed_once(self):
        # Before: the loop resealed the frozen checkpoint a rejection had just sealed.
        self.scripted_runner(["nothing", "good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        sealed, real = [], execution._checkpoint

        def record(config, phase, frozen_hashes, attempt, *args, **kwargs):
            sealed.append((phase, attempt))
            return real(config, phase, frozen_hashes, attempt, *args, **kwargs)

        with patch.object(execution, "_checkpoint", side_effect=record):
            execution._pipeline(config)
        self.assertEqual(sealed, [("frozen", 0), ("frozen", 1), ("edited", 2), ("verified", 2)])
        self.assertIn("control_feedback", self.read(job, "checkpoints/1-frozen.json"))
        self.assertEqual(controller.status(job["job_id"])["status"], "completed_with_gaps")

    def test_runner_history_remotes_and_links_are_rejected_attempts(self):
        # Before: the job failed with a resume offer that raised the same error forever.
        base = self.base
        for action in ("commit", "remote", "alternates", "gitfile"):
            with self.subTest(action=action):
                self.state = base / ("state-" + action)
                self.scripted_runner([action, "good"])
                controller = self.controller()
                job, config = self.direct_job(controller, action)
                execution._pipeline(config)
                result = controller.status(job["job_id"])
                self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
                self.assertEqual(result["result"]["attempts"], 2)
                self.assertEqual(result["result"]["rewrite_progress"]["rejected_attempts"], 1)
                rejection = self.read(job, "attempts/1/rejection.json")
                self.assertEqual(rejection["reason"], "authoring_repository_changed")
                self.assertIn("Do not commit", rejection["message"])
                self.assertNotIn(str(self.base), rejection["message"])
                seen = json.loads(self.control(job, "seen-2.json").read_text())
                self.assertEqual(seen["rejected_output"]["reason"], "authoring_repository_changed")
                authoring = self.private(job, "authoring")
                self.assertTrue((authoring / ".git").is_dir())
                self.assertIsNone(execution._authoring_repository_problem(authoring))
                self.assertEqual([event["codes"] for event in self.rejection_events(job)],
                                 [["authoring_repository_changed"]])
                self.assert_original_unchanged()

    def test_recovery_gives_the_author_a_fresh_repository_after_a_killed_call(self):
        # Before: validation refused the commit a killed runner left, on every resume.
        self.scripted_runner(["commit", "good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        original = execution._run_runner

        def killed_after_the_runner(config, deadline, **_):
            original(config, deadline)
            raise Crash("worker killed right after the runner committed")

        with patch.object(execution, "_run_runner", side_effect=killed_after_the_runner), self.assertRaises(Crash):
            execution._pipeline(config)
        authoring = self.private(job, "authoring")
        self.assertEqual(execution._authoring_repository_problem(authoring), "added Git commits")
        execution._pipeline(config)  # What a relaunched worker runs on resume.
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 1)
        self.assertEqual(self.control(job, "count").read_text(), "2")
        self.assertIsNone(execution._authoring_repository_problem(authoring))
        self.assert_original_unchanged()

    # Every category rewrite.integrate reports, NoImplementationFiles' included.
    CATEGORIES = ("symbolic_link", "linked_file", "verifier_owned", "kept_file", "frozen_path_conflict", "unmeasured", "shadow",
                  "invalid_configuration", "unseparable_test_runner_settings",
                  "unrestorable_test_runner_settings", "not_delivered")

    def test_typed_integration_rejections_reach_the_author_whole(self):
        config = {"job_dir": "/state/jobs/abc", "root": "/work/original"}
        reasons = {"unmeasured": ["pkg/env/m%d.py" % index for index in range(60)],
                   "shadow": ["unittest.py"], "unseparable_test_runner_settings": ["pyproject.toml"]}
        message = "Generated output was rejected. " + "It contains files in unmeasured directories; " * 20 \
                  + "see /work/original/core.py"
        error = rewrite.GeneratedOutputRejected(message, reasons)
        rejection = execution._rejection(config, error)
        self.assertEqual(rejection["reason"], "integration_rejected")
        self.assertEqual(rejection["categories"], error.reasons)  # Every path, in its category.
        self.assertEqual(len(rejection["categories"]["unmeasured"]), 60)
        self.assertGreater(len(rejection["message"]), 500)  # Before: cut at 500 characters.
        self.assertTrue(rejection["message"].endswith("see <private>/core.py"))
        self.assertEqual(execution._rejection_codes(rejection),
                         ["integration_rejected", "shadow", "unmeasured", "unseparable_test_runner_settings"])
        every = execution._rejection(config, rewrite.GeneratedOutputRejected(
            "Generated output was rejected.", {category: ["x/" + category + ".py"] for category in self.CATEGORIES}))
        self.assertEqual(execution._rejection_codes(every)[1:], sorted(self.CATEGORIES))  # All public, no paths.
        nothing = execution._rejection(config, rewrite.NoImplementationFiles(
            "Nothing deliverable was generated", {"not_delivered": ["notes.md"]}))
        self.assertEqual((nothing["reason"], nothing["categories"]),
                         ("no_implementation_files", {"not_delivered": ["notes.md"]}))
        # The class decides, not the wording; other integration or commit errors keep only their text.
        plain = execution._rejection(config, ValueError("The rewrite runner produced no implementation files"))
        self.assertEqual(plain, {"reason": "integration_rejected",
                                 "message": "The rewrite runner produced no implementation files"})

    def test_typed_rejection_categories_reach_feedback_and_only_codes_reach_the_timeline(self):
        self.scripted_runner(["good"])
        controller = self.controller()
        job, config = self.direct_job(controller)
        real, calls = rewrite.integrate, []

        def integrate(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise rewrite.GeneratedOutputRejected("Generated output was rejected: pkg/env/a.py, unittest.py.",
                                                      {"shadow": ["unittest.py"], "unmeasured": ["pkg/env/a.py"]})
            return real(*args, **kwargs)

        with patch.object(rewrite, "integrate", side_effect=integrate):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        seen = json.loads(self.control(job, "seen-2.json").read_text())["rejected_output"]
        self.assertEqual(seen["categories"], {"shadow": ["unittest.py"], "unmeasured": ["pkg/env/a.py"]})
        events = self.rejection_events(job)
        self.assertEqual([event["codes"] for event in events], [["integration_rejected", "shadow", "unmeasured"]])
        self.assertNotIn("unittest.py", json.dumps(result))
        self.assertNotIn("pkg/env", json.dumps(result))
        self.assert_original_unchanged()

    @unittest.skipUnless(importlib.util.find_spec("regex"), "needs an installed third-party package")
    def test_module_shadowing_an_installed_package_is_a_rejected_attempt(self):
        # Before: integration let it through, then verification reported import shadowing
        # as changed frozen evidence and ended the job without feedback.
        self.scripted_runner(["shadow", "good"])
        controller = self.controller(max_attempts=3)  # Bounded, should the module ever be integrated.
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(result["result"]["attempts"], 2)
        rejection = self.read(job, "attempts/1/rejection.json")
        self.assertEqual(rejection["reason"], "integration_rejected")
        self.assertIn("regex.py", json.dumps(rejection["categories"]))
        self.assertFalse(self.private(job, "worktree/regex.py").exists())
        self.assert_original_unchanged()

    def test_unstable_output_oracle_stops_before_authoring(self):
        # Before: the job rewrote although no candidate could ever be accepted.
        self.manifest["checks"][0]["argv"] = [
            sys.executable, "-B", "-c",
            "import runpy, uuid; runpy.run_path('tests/test_core.py', run_name='__main__'); print(uuid.uuid4())"]
        controller = self.controller()
        job, config = self.direct_job(controller)
        with self.assertRaisesRegex(execution.BaselineUnusable, "No stable output comparison"):
            execution._pipeline(config)
        self.assertFalse(self.private(job, "runner-entered").exists())
        self.assertFalse(self.private(job, "authoring").exists())
        self.assertFalse(execution._has_checkpoint(self.private(job, ".")))
        self.assert_original_unchanged()


if __name__ == "__main__":
    unittest.main()
