# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A job of a bound manifest: on which trees it plans, how it ends, and what the job's own work leaves there.

A manifest with an understanding block is held to its commit wherever it is planned
(understanding.validate_understanding_source, from capabilities.plan_capabilities) and wherever a
test design moves its binding (leaf_test_design._with_tests). On a checkout that is the bind's own
check, which refuses any file that is neither a test nor in a directory nanolize skips and that is
not exactly what the commit holds. A job plans on trees of its own, after its own steps ran there:
in those a file Git does not hold is compared only where it is production source
(understanding.held_source), so that what a job's own steps leave does not stop the job of a bound
manifest where the job of an unbound one goes on. These tests drive real jobs with stand-in authors
(no model, no network) and record every tree a bound plan was checked on.

ShapeTests, ContractTests, PairTests, ParallelTests
    A bound manifest through each job shape ends as the same fixture's unbound job ends, and plans
    on its own worktrees only: the shared layout's one worktree (a fixed job), the original's
    worktree (a controller job, also with parallel authors, and its contract tools), for a pair
    each job's original's worktree (the draft job's is a worktree of the second clone).
OwnerCheckoutTests
    The kinds of file a job leaves, in the owner's checkout: which of them leave a bind unbound and
    stop a plan of the bound manifest there, and what a job does that starts with one. This is the
    part that has to stay as it is.
PreparationTests
    An owner's preparation recipe that leaves a file, in both layouts, bound and unbound. Both jobs
    stop at the same step or both go on; where both stop, the bound job's text is its own.
LeftoverTests
    The places where a bound job stops, or loses its test design without a word, and the unbound
    job goes on: a file the commit does not hold lies in a tree the JOB made, at a plan that follows
    a test design (the design's private tree is planned there too). That was so while every plan
    of a bound manifest ran the bind's own check on its tree; each test says what was raised then,
    and asserts that the bound job now goes on as the unbound one does.

The record of checked trees patches ``nanolize.understanding.validate_understanding_source`` where
``plan_capabilities`` looks it up (at each call); a plan that reached it another way would leave
the record empty and fail the assertions on it.
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
import test_leaf_test_design as design
import test_next_candidates as candidates
import test_pair_jobs as pairs
import test_parallel_mainline as parallel
import understanding_fixture as shapes
from nanolize import execution, leaf_test_design, pair, understanding
from nanolize.capabilities import _test_file, plan_capabilities
from nanolize.job_tools import begin_session, invoke, read_journal
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import _lend_built, validate_policy
from nanolize.repository import collect_snapshot
from nanolize.understanding import bind_understanding

PASS = [sys.executable, "-c", "pass"]
EGG, BUILT, COVERAGE, NATIVE = "sample.egg-info/PKG-INFO", "build/lib/sample.py", ".coverage", "native.so"
GENERATED = "generated.py"
DESIGNED = "tests/nanolize_contracts/extra/test_export.py"  # where the scripted designer of a job writes its test
# What stops a job whose tree holds a file the commit does not, by who says it.
BLOCK_SAYS = "Understanding source has uncommitted changes: "               # the block's own check, with the file
SHARED_SAYS = "Preparation changed the original source and configuration token budget"  # the shared layout's replan
SEPARATE_SAYS = "Preparation changed the original's source or resources"    # the separate layout's own comparison
OWNER_SAYS = "The reviewed source and configuration token inventory changed"  # a job's first plan
# A command that leaves the files named after it in the directory it runs in, then imports a module.
LEAVE = ("import pathlib, sys\nfor name in sys.argv[2:]:\n    path = pathlib.Path(name)\n"
         "    path.parent.mkdir(parents=True, exist_ok=True)\n    path.write_text('generated\\n')\n"
         "__import__(sys.argv[1])\n")


def leaving(*files, then="json"):
    return [sys.executable, "-B", "-c", LEAVE, then, *files]


def recipe(*files):
    """An owner's preparation recipe that leaves ``files`` in the tree it runs in."""
    return [{"name": "build", "argv": leaving(*files)}]


class Bound:
    """What these tests add to a fixture's jobs: the block, and the record of the trees it was checked on."""

    def bind(self):
        """The fixture's manifest bound to an index of its project as it is committed now."""
        head = self.git("rev-parse", "HEAD")
        index = shapes.written_index(self.base / ("index-" + head[:12] + ".db"), self.root, head,
                                     {"read": ("core.py", 1), "export": ("extra.py", 1)},
                                     [("export", "read", "calls", "import", 2)])
        result = bind_understanding(self.root, self.manifest, index)
        self.assertEqual(result["status"], "bound", result)
        return result["manifest"]

    @contextlib.contextmanager
    def source_checks(self):
        """While the block runs: the tree of every check of a bound manifest's source, in order."""
        real, trees = understanding.validate_understanding_source, []

        def recorded(path, *arguments, **options):
            trees.append(Path(path))
            return real(path, *arguments, **options)

        with patch.object(understanding, "validate_understanding_source", recorded):
            yield trees

    def places(self, trees, **jobs):
        """``trees`` as the tests name them: "checkout" for the owner's, else the tree's place in its
        job's directory, after the job's name where ``jobs`` names its id (a pair's two jobs)."""
        names = {identity: name + ":" for name, identity in jobs.items()}
        root, jobs_directory = self.root.resolve(), (self.state / "jobs").resolve()
        found = []
        for tree in trees:
            tree = tree.resolve()  # a controller resolves its root; a temporary directory may lie behind a link
            if tree == root:
                found.append("checkout")
                continue
            job, *rest = tree.relative_to(jobs_directory).parts
            found.append(names.get(job, "") + "/".join(rest))
        return found


class Fixture(Bound):
    """test_job_tools' project and jobs (a core capability and an optional one, one check, a stand-in author)."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    assert_original_unchanged = tools.JobToolTests.assert_original_unchanged

    def calls(self, job):
        return [(entry["tool"], entry["status"]) for entry in read_journal(self.private(job, "")) if entry["kind"] == "op"]

    def take(self, config, steps):
        """The outcome of each of the job's ``steps``, called in order; the error of the first that raised ends them."""
        taken = []
        for name in steps:
            try:
                taken.append((name, invoke(config, name)["outcome"]))
            except (RuntimeError, ValueError) as error:
                taken.append((name, error))
                break
        return taken


class ShapeTests(Fixture, unittest.TestCase):
    parts_contract = tools.JobToolTests.parts_contract
    body_runner = tools.JobToolTests.body_runner
    drive = tools.JobToolTests.drive
    follow = staticmethod(tools.JobToolTests.follow)

    def test_a_fixed_job_plans_three_times_on_its_one_worktree_and_delivers(self):
        self.manifest = self.bind()
        job, config = self.direct_job(self.controller())
        with self.source_checks() as checked:
            execution._pipeline(config)
        self.assertEqual(json.loads(self.private(job, "public.json").read_text())["status"], "completed_with_gaps")
        # The calls of the unbound job (test_job_tools: FIXED_ORDER), each ok.
        self.assertEqual(self.calls(job), [(name, "ok") for name in tools.FIXED_ORDER])
        # create_workspace (freeze._shared_worktree), prepare_environment (freeze._shared_preparation) and the
        # capture of the baseline, which computes the plan again. Nothing plans once the contract is sealed.
        self.assertEqual(self.places(checked), ["worktree"] * 3)
        self.assert_original_unchanged()

    def test_a_controller_job_plans_on_the_originals_worktree_and_delivers(self):
        self.manifest = self.bind()
        with self.source_checks() as checked:
            job, result, _ = self.drive(self.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.calls(job), [(name, "ok") for name in tools.FOLLOWED])  # as the unbound job
        # The review's plan on the owner's checkout, then create_workspace and the baseline's capture on the
        # original's worktree. The candidate's worktree and the author's repository are never planned.
        self.assertEqual(self.places(checked), ["checkout", "original-worktree", "original-worktree"])
        self.assert_original_unchanged()


class ContractTests(Bound, candidates.NextJob, unittest.TestCase):
    def test_the_contract_tools_plan_on_the_originals_worktree_after_the_seal(self):
        self.manifest = self.bind()
        self.start(max_attempts=3)
        with self.source_checks() as checked:
            saved = self.call("save_contract", reason="Diagnose the core", check_names=["check-1"])
            asked = self.call("request_revision", revision={"reason": "One more check", "checks": [
                {"name": "more", "argv": PASS, "capabilities": ["core"]}]})
        self.assertEqual((saved["outcome"], asked["outcome"]), ("saved", "requested"), (saved, asked))
        self.assertEqual(self.places(checked), ["original-worktree"] * 2)  # contract._planned, once for each


class PairTests(Bound, pairs.PairJobs, unittest.TestCase):
    def names(self):
        return {"main": self.main["job_id"], "draft": self.draft["job_id"]}

    def test_each_job_of_a_pair_plans_on_its_own_originals_worktree_and_the_draft_is_imported(self):
        self.manifest = self.bind()
        with self.source_checks() as checked:
            self.submit()
            ready = self.written()
            self.frozen(self.main)
            imported = self.step(self.main, "import_draft")
            compared = self.call(self.main, "compare_behavior")
        # As the unbound pair (test_pair_jobs.ImportTests).
        self.assertEqual((ready["outcome"], imported["outcome"], compared["outcome"]),
                         ("ready", "imported", "checks_passed"), (ready, imported, compared))
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")
        self.assertEqual(self.places(checked, **self.names()), [
            "checkout", "draft:original-worktree", "draft:original-worktree",
            "main:original-worktree", "main:original-worktree"])
        # The draft job's trees are worktrees of the second clone; the clone itself is never planned.
        clone, tree = Path(self.draft["root"]), Path(self.draft["job_dir"]) / "original-worktree"
        self.assertIn(self.state / pair.CLONES, clone.parents)
        self.assertEqual(Path(execution._text_git(tree, "rev-parse", "--path-format=absolute", "--git-common-dir")),
                         clone / ".git")
        self.assert_original_unchanged()

    def test_what_only_the_owners_exclude_file_ignores_is_not_ignored_in_a_draft_jobs_trees(self):
        # With or without a block: the second clone has no copy of the owner's .git/info/exclude, so a build
        # product that only that file ignores is a new resource of the draft job's trees and none of the main
        # job's, and the comparison each job makes around a preparation or a baseline sees it in one only.
        (self.root / ".git/info/exclude").write_text("*.so\n*.egg-info/\n")
        self.submit()
        changed = {}
        for name, config in (("draft", self.draft), ("main", self.main)):
            begin_session(Path(config["job_dir"]), "test")
            self.assertEqual(self.step(config, "create_workspace")["outcome"], "created")
            tree = Path(config["job_dir"]) / "original-worktree"
            before = execution._candidate_tree(tree)
            (tree / NATIVE).write_bytes(b"\x7fELF built")
            (tree / EGG).parent.mkdir()
            (tree / EGG).write_text("Name: sample\n")
            changed[name] = (execution._candidate_tree(tree) != before, sorted(set(collect_snapshot(tree)["files"])
                                                                               & {NATIVE, EGG}))
        self.assertEqual(changed, {"draft": (True, [NATIVE, EGG]), "main": (False, [])})


class ParallelTests(Bound, parallel.Job, unittest.TestCase):
    def author(self):
        parallel.Job.author(self)  # adds the check of the second capability
        self.manifest = self.bind()

    def test_a_job_whose_authors_write_at_the_same_time_plans_as_any_controller_job(self):
        with self.source_checks() as checked:
            self.begin(parallel.scoped((), ()))
            taken = self.walk()
        # As the unbound job (test_parallel_mainline.LayerTests): one split of two authors, then the comparison.
        self.assertEqual(taken, [("split", ["scope-1", "scope-2"]), "compare_behavior", "select_candidate", "deliver"])
        (split,) = self.groups()
        self.assertEqual([entry["status"] for entry in split["requests"]], ["completed", "completed"])
        # The authors' workspaces and the merge are never planned.
        self.assertEqual(self.places(checked), ["checkout", "original-worktree", "original-worktree"])
        self.assert_original_unchanged()


class Designing(Fixture):
    """Jobs that design leaf tests (test_leaf_test_design.JobFactTests' project): leaf extra has no valid test,
    and a scripted designer writes one."""

    def project(self, bound, left=()):
        """The project with a pytest stand-in and the manifest of a job that designs; returns its leaf test
        policy. The check of leaf extra leaves the files ``left`` where it runs."""
        (self.base / "facts.py").write_text(design.RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design.FAKE_PYTEST)
        (self.root / "tests/test_values.py").write_text("from core import read\n\n\ndef test_read():\n"
                                                        "    assert read({'x': 0}, 'x', 9) == 0\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["checks"] += [
            {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "bin/pytest", "tests/test_values.py"]},
            {"name": "extra-weak", "capabilities": ["extra"], "argv": leaving(*left, then="extra")}]
        if bound:
            self.manifest = self.bind()
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        return {**design.POLICY, "strict": False, "runner_argv": writer, "budget_seconds": 1200}

    def submitted(self, policy):
        """A fixed job that designs leaf tests under ``policy``, no worker started: the job and its configuration."""
        controller = self.controller(check_validation=policy)
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, "design")
        return job, json.loads(self.private(job, "config.json").read_text())

    def accepted(self, job):
        record = self.private(job, "designed-tests.json")
        return [item["path"] for item in json.loads(record.read_text())["accepted"]] if record.exists() else None

    def trial(self, tree, manifest, directory):
        """One design trial of a designed test of leaf extra in the private tree ``tree``, as a design makes it
        (leaf_test_design._trial): the files it accepted and the reasons of those it refused."""
        template = leaf_test_design._template({"argv": [sys.executable, "-B", "bin/pytest", "{test_file}",
                                                        "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}})
        test = {"path": DESIGNED, "content": design.JOB_TEST, "features": [], "knowledge_ids": []}
        test = {**test, "capability": "extra", "check": leaf_test_design._check(template, "extra", test, "trial-1")}
        leaf_test_design.commit_tests(tree, [test])
        plan = plan_capabilities(self.root, manifest, excluded=[])  # the job's plan, of the same commit
        passed, failed, _ = leaf_test_design._trial(tree, plan, [test], validate_policy(design.POLICY),
                                                    directory / "baseline-1.json", 1, time.time() + 600)
        return [item["path"] for item in passed], [item["reasons"] for item in failed]


# The freeze of a fixed job up to the baseline that holds its designed tests, and each step's outcome.
FIXED_FREEZE = ("create_workspace", "prepare_environment", "capture_baseline", "design_leaf_tests", "capture_baseline")
DESIGNED_OUTCOMES = ["created", "passed", "ready", "done", "ready"]


class OwnerCheckoutTests(Fixture, unittest.TestCase):
    """The same files in the owner's checkout, where a manifest is bound and a review plans it."""
    # A file of each kind a job's work leaves in a tree: (file, in the snapshot, a test, leaves a bind unbound).
    LEFT = (
        (EGG, True, False, True),                                   # an editable install's metadata
        (COVERAGE, True, False, True),                              # a data file a test run writes
        ("version.txt", True, False, True),                         # a generated resource
        (GENERATED, True, False, True),                             # generated production source
        (BUILT, False, False, False),                               # under build/: a directory nanolize skips
        ("dist/sample-1.0.tar.gz", False, False, False),
        (".venv/pyvenv.cfg", False, False, False),
        ("node_modules/x/index.js", False, False, False),
        ("__pycache__/core.cpython-311.pyc", False, False, False),
        (".pytest_cache/v/cache/lastfailed", False, False, False),
        (".nanolize/baselines/0123.json", False, False, False),     # where a capture keeps its record in the tree
        (".nanolize-rewrite/contract.json", False, False, False),   # an author's control files
        ("tests/nanolize_contracts/core/test_read.py", True, True, False),  # a designed test before its commit
        ("ignored.egg-info/PKG-INFO", False, False, False),         # what the project's .gitignore ignores
    )

    @contextlib.contextmanager
    def left(self, name):
        """The file ``name`` in the owner's checkout for the length of the block."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("assert True\n")
        try:
            yield
        finally:
            path.unlink()

    def test_which_files_a_job_leaves_keep_a_bind_from_the_owners_checkout(self):
        (self.root / ".gitignore").write_text("ignored.egg-info/\n")
        self.git("add", ".gitignore")
        self.git("commit", "--quiet", "-m", "Ignore one build product")
        bound = self.bind()
        index = next(self.base.glob("index-*.db"))
        for name, listed, test, refused in self.LEFT:
            with self.subTest(file=name), self.left(name):
                snapshot = collect_snapshot(self.root)
                self.assertEqual((name in snapshot["files"], _test_file(name, snapshot)), (listed, test))
                again = bind_understanding(self.root, self.manifest, index)
                if refused:
                    self.assertEqual((again["status"], again["reason"], again["detail"]),
                                     ("unbound", "source_untracked", BLOCK_SAYS + name))
                else:
                    # Neither a bind nor a plan of the manifest as it was bound sees the file.
                    self.assertEqual(again["status"], "bound", again)
                    self.assertEqual(again["manifest"]["understanding"], bound["understanding"])
                    plan_capabilities(self.root, bound)
        # Production source that the commit does not hold stops a plan of the bound manifest wherever it lies.
        with self.left(GENERATED), self.assertRaisesRegex(ValueError, BLOCK_SAYS + GENERATED):
            plan_capabilities(self.root, bound)

    def test_a_plan_on_the_owners_checkout_stops_for_an_untracked_file_that_is_no_source(self):
        # The half of the rule that stays: on the OWNER's checkout a plan of a bound manifest raises for the
        # file a bind answers "unbound" for, and names it. A check that leaves every file Git does not hold out
        # wherever it is made does not keep this (it fails here), and the next test says what the job of such
        # a review then does.
        bound = self.bind()
        for name in (EGG, COVERAGE, "version.txt"):
            with self.subTest(file=name), self.left(name), self.assertRaisesRegex(ValueError, BLOCK_SAYS + name):
                plan_capabilities(self.root, bound)

    def test_such_a_file_in_the_owners_checkout_stops_a_job_at_its_first_plan_bound_or_not(self):
        # Why a plan that refuses it protects a run. The review of an unbound manifest starts with such a file
        # (it is measured with the original), and the job, whose worktrees hold the commit alone, stops at
        # create_workspace without naming it. So does the run that goes on unbound after a bind answered
        # "unbound" for the file. A bound manifest ends there too once its plan on the owner's checkout no
        # longer raises; while it raises, the review does not start and the text names the file.
        unbound, bound = self.manifest, self.bind()
        (self.root / EGG).parent.mkdir()
        (self.root / EGG).write_text("Name: sample\n")
        layouts = ({}, {"strategy": "controller", "controller_policy": {"runner_argv": PASS}})
        cases = [(options, manifest) for options in layouts for manifest in (unbound, bound)]
        stopped = []
        for number, (options, manifest) in enumerate(cases):
            with self.subTest(layout=options.get("strategy", "fixed"), bound=manifest is bound):
                self.manifest = manifest
                if manifest is bound:  # the review of the bound manifest is refused by the block's check
                    with self.assertRaisesRegex(ValueError, BLOCK_SAYS + EGG):
                        self.controller(**options)
                    continue
                job, config = self.direct_job(self.controller(**options), key="job-" + str(number))
                with self.assertRaisesRegex(execution.SourceVersionChanged, OWNER_SAYS):
                    invoke(config, "create_workspace")
                stopped.append(options.get("strategy", "fixed"))
        self.assertEqual(stopped, ["fixed", "controller"])  # the unbound job of each layout was driven


class PreparationTests(Fixture, unittest.TestCase):
    """An owner's preparation recipe that leaves a file in the tree it prepares."""
    LAYOUTS = {"shared": {}, "separate": {"strategy": "controller", "controller_policy": {"runner_argv": PASS}}}

    def prepared(self, layout, bound, files, ignore=()):
        """A new project and a job of ``layout`` on it, taken through its preparation and, when that passed,
        the capture of its baseline (the next plan): each step's outcome or error, and the prepared tree."""
        tools.JobToolTests.setUp(self)
        if ignore:
            (self.root / ".gitignore").write_text("\n".join(ignore) + "\n")
            self.git("add", ".gitignore")
            self.git("commit", "--quiet", "-m", "Ignore build products")
            self.original_head = self.git("rev-parse", "HEAD")
        if bound:
            self.manifest = self.bind()
        job, config = self.direct_job(self.controller(prepare_checks=recipe(*files), **self.LAYOUTS[layout]))
        taken = self.take(config, ("create_workspace", "prepare_environment", "capture_baseline"))
        tree = self.private(job, "worktree" if layout == "shared" else "original-worktree")
        self.assertTrue(all((tree / name).is_file() for name in files), taken)  # the recipe ran there
        return taken, tree

    def stopped(self, taken):
        """The error that ended the job at its preparation."""
        self.assertEqual([name for name, _ in taken], ["create_workspace", "prepare_environment"], taken)
        return taken[-1][1]

    def test_an_untracked_file_that_is_not_ignored_stops_both_jobs_at_the_preparation(self):
        for layout in self.LAYOUTS:
            for bound in (False, True):
                with self.subTest(layout=layout, bound=bound):
                    taken, tree = self.prepared(layout, bound, [EGG])
                    error = self.stopped(taken)
                    self.assertIn(EGG, collect_snapshot(tree)["files"])
                    if layout == "separate":
                        # The tool compares every tracked and unignored file before and after, block or not.
                        self.assertEqual((type(error), str(error)), (RuntimeError, SEPARATE_SAYS))
                    elif not bound:
                        # The plan made after the preparation measures the new file with the original.
                        self.assertEqual((type(error), str(error)), (RuntimeError, SHARED_SAYS))
                    else:
                        # The block's check leaves the file to the job's own comparison (while it ran the
                        # bind's check here it answered first, inside that plan, with the file's name), so
                        # the bound job stops as the unbound one does.
                        self.assertEqual((type(error), str(error)), (RuntimeError, SHARED_SAYS))

    def test_a_file_under_a_skipped_directory_passes_the_shared_layout_and_stops_the_separate_one(self):
        for bound in (False, True):
            with self.subTest(layout="shared", bound=bound):
                taken, tree = self.prepared("shared", bound, [BUILT])
                self.assertEqual([outcome for _, outcome in taken], ["created", "passed", "ready"], taken)
                self.assertNotIn(BUILT, collect_snapshot(tree)["files"])  # no plan and no block sees it
            with self.subTest(layout="separate", bound=bound):
                error = self.stopped(self.prepared("separate", bound, [BUILT])[0])
                self.assertEqual((type(error), str(error)), (RuntimeError, SEPARATE_SAYS))

    def test_an_ignored_file_and_a_cache_pass_both_layouts(self):
        files = [EGG, "__pycache__/core.cpython-311.pyc", ".pytest_cache/v/cache/lastfailed"]
        for layout in self.LAYOUTS:
            for bound in (False, True):
                with self.subTest(layout=layout, bound=bound):
                    taken, tree = self.prepared(layout, bound, files, ignore=["*.egg-info/"])
                    self.assertEqual([outcome for _, outcome in taken], ["created", "passed", "ready"], taken)
                    self.assertFalse(set(files) & set(collect_snapshot(tree)["files"]))


class LeftoverTests(Designing, unittest.TestCase):
    """A file the commit does not hold, in a tree the job made, at a plan that follows a test design.

    Nothing of the job compares its tree with the reviewed measurement at these plans (a design commits
    files, so the measurement moves), which is why the unbound job goes on with such a file. Every tree
    here is one a real job made (its worktree after create_workspace, the design's private tree in its
    place), so the tests hold however a plan comes to know that its tree is a job's. Each test first
    asserts that a bind on the owner's checkout with the same file answers unbound (owner_unbound); what a
    plan there does is OwnerCheckoutTests'."""

    def owner_unbound(self, bound, name):
        """The same file in the owner's checkout: a bind of the manifest answers unbound."""
        path = self.root / name
        path.write_text("generated\n")
        try:
            again = bind_understanding(self.root, {key: value for key, value in bound.items() if key != "knowledge"},
                                       next(self.base.glob("index-*.db")))
            self.assertEqual((again["status"], again["reason"], again["detail"]),
                             ("unbound", "source_untracked", BLOCK_SAYS + name))
        finally:
            path.unlink()

    def workspace(self, bound, **project):
        """A new project and a fixed job on it that designs, after its create_workspace: the job, its
        configuration and its one worktree."""
        tools.JobToolTests.setUp(self)
        job, config = self.submitted(self.project(bound, **project))
        self.assertEqual(invoke(config, "create_workspace")["outcome"], "created")
        return job, config, self.private(job, "worktree")

    def test_the_plan_after_a_design_on_a_worktree_where_a_check_left_a_file(self):
        # The two calls of execution._freeze_designed_tests after its commit, on the job's worktree, which
        # holds what a baseline check left there (the shared layout: the checks run in the one worktree).
        for bound in (False, True):
            with self.subTest(bound=bound):
                job, config, tree = self.workspace(bound)
                if bound:
                    self.owner_unbound(self.manifest, COVERAGE)
                (tree / COVERAGE).write_text("generated\n")
                (tree / "latest").symlink_to("nowhere")  # a link that leads nowhere makes a snapshot incomplete
                self.assertFalse(collect_snapshot(tree)["complete"])
                test = {"path": DESIGNED, "content": design.JOB_TEST}
                head = leaf_test_design.commit_tests(tree, [test])  # on the job's branch, as the design commits
                check = {"name": "designed-extra", "argv": [sys.executable, "-B", "bin/pytest", DESIGNED],
                         "env": {"PYTHONPATH": "."}, "capabilities": ["extra"], "role": "contract", "test_nodes": [DESIGNED]}
                # Held to the bind's check, _with_tests raised understanding.SourceRefusal "Understanding
                # source has uncommitted changes: .coverage" for the bound manifest (the unbound one passed).
                designed = leaf_test_design._with_tests(config["manifest"], [{"check": check}], tree)
                plan = execution._replan(config, tree, designed)
                self.assertEqual(plan["git_head"], head)
                self.assertIn("designed-extra", [item["name"] for item in plan["manifest"]["checks"]])
                if bound:  # the binding moved to the commit of the tests and names the files it named
                    self.assertEqual(plan["manifest"]["understanding"]["source"],
                                     {**config["manifest"]["understanding"]["source"], "git_head": head})
                    # Production source that Git does not hold still stops the plan of that tree, by name:
                    # no block covers it. So does a change of a file the block is bound to.
                    (tree / GENERATED).write_text("VALUE = 1\n")
                    for held in (lambda: execution._replan(config, tree, designed),
                                 lambda: leaf_test_design._with_tests(config["manifest"], [{"check": check}], tree)):
                        with self.assertRaisesRegex(ValueError, BLOCK_SAYS + GENERATED):
                            held()
                    (tree / GENERATED).unlink()
                    execution._replan(config, tree, designed)
                    (tree / "core.py").write_text("def read(config, key, default):\n    return default\n")
                    with self.assertRaisesRegex(ValueError, BLOCK_SAYS + "core.py"):
                        execution._replan(config, tree, designed)

    def test_a_fixed_job_designs_after_a_baseline_check_left_a_file_in_its_worktree(self):
        # The freeze of a fixed job of a bound manifest whose check of leaf extra writes .coverage where it
        # runs. The file is no source, test or dependency file, so the baseline is safe and the design runs.
        # (The unbound job of this project takes every step and goes on to its author; the test above holds
        # the unbound plan.)
        job, config, tree = self.workspace(True, left=[COVERAGE])
        self.owner_unbound(self.manifest, COVERAGE)
        with self.source_checks() as checked:
            taken = self.take(config, FIXED_FREEZE[1:])
        self.assertTrue((tree / COVERAGE).is_file())
        self.assertEqual(self.accepted(job), [DESIGNED])
        # Held to the bind's check, design_leaf_tests raised understanding.SourceRefusal "Understanding source
        # has uncommitted changes: .coverage" after it had committed the accepted test on the job's branch, and
        # a worker ended such a job as failed ("The execution pipeline could not complete."), without a resume.
        self.assertEqual([outcome for _, outcome in taken], DESIGNED_OUTCOMES[1:], taken)
        # Where a job that designs plans: after the preparation and for the baseline on its worktree; for the
        # trial of the designed file in the design's private tree (the trial's plan and its capture); with
        # the committed tests and for the baseline captured again on its worktree.
        self.assertEqual(self.places(checked), ["worktree"] * 2 + ["design/tree"] * 2 + ["worktree"] * 2)
        self.assertEqual(execution._text_git(tree, "log", "-1", "--format=%s"), "Add designed leaf tests")
        self.assert_original_unchanged()

    def test_a_trial_in_the_designs_tree_with_a_file_its_commit_does_not_hold(self):
        # The design's private tree is a repository of its own: the owner's .git/info/exclude does not reach
        # it. A native binary a build left in the job's worktree, ignored there by that file alone, is lent to
        # the tree (leaf_test_validity._lend_built) and is untracked and not ignored in it. So is what a check
        # of the project leaves there when a design is made by hand (design_leaf_tests runs them in the tree).
        for name, bound in ((NATIVE, False), (NATIVE, True), (COVERAGE, True)):
            with self.subTest(file=name, bound=bound):
                job, config, worktree = self.workspace(bound)
                if bound:
                    self.owner_unbound(self.manifest, name)
                (self.root / ".git/info/exclude").write_text("*.so\n")
                (worktree / NATIVE).write_bytes(b"\x7fELF built")
                self.assertNotIn(NATIVE, collect_snapshot(worktree)["files"])  # ignored where the job runs
                directory = self.private(job, "design")  # where the job's first design has its tree
                directory.mkdir()
                tree = leaf_test_design._private_repository(worktree, self.original_head, directory / "tree")
                _lend_built(worktree, tree)
                if name != NATIVE:
                    (tree / name).write_text("generated\n")
                self.assertIn(name, collect_snapshot(tree)["files"])  # not ignored in the design's tree
                # Held to the bind's check, the trial's _with_tests raised understanding.SourceRefusal
                # "Understanding source has uncommitted changes: <file>" for the bound manifest. In a job that
                # error ended the design, not the job ("Test design stopped; leaves without a valid test stay
                # gaps: SourceRefusal", the message in design-failure.json); a design by hand raised it.
                passed, refused = self.trial(tree, config["manifest"], directory)
                self.assertEqual((passed, refused), ([DESIGNED], []))


if __name__ == "__main__":
    unittest.main()
