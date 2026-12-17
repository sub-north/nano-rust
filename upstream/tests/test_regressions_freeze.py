# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the freeze, the leaf test design and the contract: each test names the defect it pins."""

from __future__ import annotations

import json
import sys
import time
import unittest
from unittest.mock import patch

import test_leaf_test_design as design
import test_next_freeze as next_freeze
from nanolize import check_executor, effort_runner, execution, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze, invoke
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import selected_leaves, validate_policy

DESIGNED = "tests/nanolize_contracts/extra/test_export.py"  # where the scripted designer of a job writes its test
# A designed test that writes a file in its working directory: the project's, when it runs in a worktree.
WRITES = ("import extra\nimport pathlib\n\n\ndef test_export():\n    value = extra.export(5)\n"
          "    pathlib.Path('export-note.txt').write_text(value)\n    assert value == '5'\n")
# One that writes it only where an ignored local file exists: in the original's worktree, not in a private copy.
WRITES_THERE = ("import extra\nimport os\nimport pathlib\n\n\ndef test_export():\n"
                "    if os.path.exists('local.cfg'):\n        pathlib.Path('export-note.txt').write_text('x')\n"
                "    assert extra.export(5) == '5'\n")


class TrialSelectionTests(unittest.TestCase):
    """B02: a design trial judges the leaves of the job's selection, as the job's baseline does.

    The trial planned every capability (excluded=[]), whatever the job selected. A capability whose
    children the selection excludes is a selected leaf with files of its own, but no leaf in such a
    plan: no knockout pair existed for its tests, and every good test of it was rejected. A file
    that an excluded capability shares was no leaf's own there: a weak test of the leaf counted as
    valid without any knockout, and the job's baseline then found it weak."""
    setUp = design.LeafTestDesignTests.setUp
    runner = design.LeafTestDesignTests.runner
    git = design.LeafTestDesignTests.git

    def manifest_with(self, capability):
        """The fixture's manifest with ``capability`` beside core and extra, and its file fmt.py."""
        (self.root / "fmt.py").write_text("def fancy(value):\n    return '<' + str(value) + '>'\n")
        self.git("add", "fmt.py")
        self.git("-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "fmt")
        python = [sys.executable, "-B", "-c"]
        self.manifest = build_agent_knowledge(self.root, {
            "schema_version": 1, "name": "Fixture", "goal": "Design leaf tests",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
                capability],
            "checks": [
                {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                 "test_nodes": ["tests/check_core.py"], "argv": [sys.executable, "-B", "tests/check_core.py", "{junit_path}"]},
                {"name": "core-output", "capabilities": ["core"], "compare": "output",
                 "argv": [*python, "from core import run; print(run(3))"]},
                {"name": "extra-weak", "capabilities": ["extra"], "argv": [*python, "import extra"]}]})["manifest"]

    def design(self, mode, deadline, excluded=()):
        """design_tests for leaf extra in a private copy, with the job's selection excluding ``excluded``."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        runner = effort_runner.normalize_runner_config
        plan = plan_capabilities(tree, self.manifest, excluded=list(excluded))
        return plan, leaf_test_design.design_tests(
            tree, base, plan, ["extra"], validate_policy(design.POLICY), leaf_test_design._template(self.template),
            directory, identity, runner({"runner_argv": self.runner(mode)}), None, 1, deadline, None)

    def test_a_leaf_whose_children_the_selection_excludes_gets_its_good_tests(self):
        self.manifest_with({"id": "fmt", "label": "Fancy format", "parent": "extra", "paths": ["fmt.py"]})
        plan, (accepted, rejected, _, _) = self.design("good", time.time() + 3000, excluded=["fmt"])
        self.assertEqual(selected_leaves(plan), ["core", "extra"])
        # Before: both were rejected with no_behavioral_knockout_failure (no knockout of extra was planned).
        self.assertEqual([test["path"].rsplit("/", 1)[1] for test in accepted], ["test_export.py", "test_zero.py"])
        self.assertEqual(rejected, [])

    def test_a_file_an_excluded_capability_shares_is_knocked_out_with_the_leaf(self):
        self.manifest_with({"id": "other", "label": "Other", "parent": "app", "paths": ["extra.py", "fmt.py"]})
        plan, (accepted, rejected, _, _) = self.design("design", time.time() + 3000, excluded=["other"])
        self.assertEqual(selected_leaves(plan), ["core", "extra"])
        # Before: the weak test (assert extra) was accepted: extra.py was no leaf's own in the trial.
        self.assertEqual(accepted, [])
        self.assertEqual({item["path"].rsplit("/", 1)[1]: item["reasons"][0] for item in rejected},
                         {"test_weak.py": "no_behavioral_knockout_failure", "test_private.py": "private_name"})


class DesignJob(unittest.TestCase):
    """Jobs of the final tool set (test_next_freeze's fixture), one whose leaf extra has no valid test."""
    setUp = next_freeze.NextFreezeTests.setUp
    git = next_freeze.NextFreezeTests.git
    write_runner = next_freeze.NextFreezeTests.write_runner
    controller = next_freeze.NextFreezeTests.controller
    selection = next_freeze.NextFreezeTests.selection
    private = next_freeze.NextFreezeTests.private
    direct_job = next_freeze.NextFreezeTests.direct_job
    start = next_freeze.NextFreezeTests.start
    op = next_freeze.NextFreezeTests.op
    head = next_freeze.NextFreezeTests.head
    ignore = next_freeze.NextFreezeTests.ignore

    def repository(self, test=design.JOB_TEST):
        """The fixture's original with a pytest stand-in, and checks that leave leaf extra without a
        valid test; its scripted designer answers with ``test`` for extra (writer, its argv)."""
        (self.base / "facts.py").write_text(design.RUNNER.replace(repr(design.JOB_TEST), repr(test)))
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
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]

    def design_job(self, test=design.JOB_TEST, **options):
        """A submitted job of repository(test) that designs leaf tests: its config and directory."""
        self.repository(test)
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS},
                                     check_validation={**design.POLICY, "strict": False, "runner_argv": self.writer,
                                                       "budget_seconds": 1200}, **options)
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, "design")
        return json.loads(self.private(job, "config.json").read_text()), self.private(job, "")

    def designed(self, directory):
        return json.loads((directory / "designed-tests.json").read_text())


class DesignedTestLeavingFileTests(DesignJob):
    """B03: a designed test that leaves a file ended a separate-layout job for good.

    Its trial ran in a private tree that nothing checked afterwards, so the test was accepted and
    committed on the original; its run in the second baseline then changed the original's worktree
    under the guard (OriginalChanged from design_leaf_tests, which no resume continues), and the
    original was left with the file and a commit the job had not sealed. The second baseline is now the
    capture_baseline step after the design, which drops the design when the original changes under it."""

    def test_the_trial_refuses_a_test_that_leaves_a_file_and_the_job_goes_on(self):
        config, directory = self.design_job(WRITES)
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        designed = invoke(config, "design_leaf_tests")  # before: raised OriginalChanged
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", False))
        record = self.designed(directory)
        self.assertEqual(record["accepted"], [])
        refused = [item["reasons"] for item in record["rejected"] if item["path"] == DESIGNED]
        self.assertTrue(refused and all(reasons[0] == leaf_test_design.LEAVES_FILES for reasons in refused), refused)
        self.assertIn("export-note.txt", refused[0][1])
        original = directory / freeze.ORIGINAL
        self.assertFalse((original / "export-note.txt").exists())
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), self.original_head)
        self.assertFalse((directory / "design/tree/export-note.txt").exists())  # the trial gave its tree back
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def tried_together(self, count=False):
        """One trial of two files of leaf extra, a clean test file and one that writes a file in its working
        directory (a test file; with ``count`` a count file, as a design with performance acceptance makes one),
        held to what every such trial owes: only the second is refused, and the tree is given back."""
        self.repository()
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.base / "design-state", "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        template = leaf_test_design._template({"argv": [sys.executable, "-B", "bin/pytest", "{test_file}",
                                                        "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}})
        tests, writer = [], "count_writes.py" if count else "test_writes.py"
        for index, (name, text) in enumerate((("test_clean.py", design.JOB_TEST), (writer, WRITES)), 1):
            test = {"path": "tests/nanolize_contracts/extra/" + name, "content": text, "features": [],
                    "knowledge_ids": []}
            counts = count and name == writer
            check = (leaf_test_design._count_check if counts else leaf_test_design._check)(
                template, "extra", test, identity[:6] + "-" + str(index))
            tests.append({**test, "capability": "extra", "check": check, **({"performance": "count"} if counts else {})})
        head = leaf_test_design._commit(tree, base, tests)
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        passed, failed, survived = leaf_test_design._trial(tree, plan, tests, validate_policy(design.POLICY),
                                                           directory / "baseline-1.json", 1, time.time() + 600)
        self.assertEqual([test["path"].rsplit("/", 1)[1] for test in passed], ["test_clean.py"])
        self.assertEqual([(item["path"].rsplit("/", 1)[1], item["reasons"][0]) for item in failed],
                         [(writer, leaf_test_design.LEAVES_FILES)])
        self.assertIn("export-note.txt", failed[0]["reasons"][1])
        self.assertEqual(survived, [])
        self.assertEqual(execution._text_git(tree, "rev-parse", "HEAD"), head)
        self.assertFalse((tree / "export-note.txt").exists())

    def test_of_tests_tried_together_only_the_one_that_leaves_a_file_is_refused(self):
        self.tried_together()

    def three_workers(self):
        """For a block: the checks run under a job's setting of three check workers on this machine."""
        job = self.base / "workers-job"
        job.mkdir()
        return check_executor.active({"job_dir": str(job), "root": str(self.root),
                                      "check_executor": {"kind": "local", "workers": 3}})

    def test_the_one_that_leaves_a_file_is_refused_whatever_the_number_of_check_workers(self):
        # With more than one check worker a baseline settles its test files in private copies, and a copy is
        # held to its monitored files alone. The two files of a trial were settled there too: the note was
        # written in a copy, the trial's tree held nothing afterwards, and the test that writes it was accepted.
        with self.three_workers():
            self.tried_together()

    def test_a_count_file_that_leaves_a_file_is_refused_like_a_test_file_with_several_workers_too(self):
        # A count file is tried in the same trial as the test files, as one more of them. The documents say
        # that a file a count check leaves behind is found: in a trial that holds at any number of workers.
        with self.three_workers():
            self.tried_together(count=True)

    def test_a_baseline_the_designed_tests_changed_drops_them_and_the_job_goes_on(self):
        # The test writes its file only where the original's worktree has an ignored local file: its trial,
        # in the private tree, leaves nothing, and its run in the original's second baseline does.
        config, directory = self.design_job(WRITES_THERE)
        self.ignore("local.cfg")
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        original = directory / freeze.ORIGINAL
        (original / "local.cfg").write_text("present in the original only\n")
        sealed = self.head(config)["original"]
        designed = invoke(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"], designed["recapture_owed"]), ("done", True, True))
        # The capture the design owes is the step that meets the change (before the design ended at its commit, the
        # design itself did, and before that it raised OriginalChanged, for good): the design is dropped there.
        self.assertEqual(self.op(config, "capture_baseline")["designed_tests_dropped"],
                         {"tests": 1, "performance": 0, "reason": "original_changed_in_baseline"})
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), self.original_head)
        self.assertFalse((original / "export-note.txt").exists())
        self.assertTrue((original / "local.cfg").exists())  # ignored: kept
        self.assertEqual(freeze._sealed(original), sealed)
        record = self.designed(directory)
        self.assertEqual(record["accepted"], [])
        dropped = [item for item in record["rejected"] if item["round"] == "baseline"]
        self.assertEqual([(item["path"], item["reasons"][0]) for item in dropped],
                         [(DESIGNED, "original_changed_in_baseline")])
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertTrue(self.op(config, "capture_baseline")["reused"])  # the first baseline holds


class FingerprintSaidTests(DesignJob):
    """A2: a capture says whether its baseline's fingerprint is complete, and why not. Before, a directory
    link a build had left in the original made every fingerprint incomplete without a word: the job
    captured its baseline four times (116 minutes of repeats) and its owner saw why after the run."""

    def test_a_capture_says_what_its_fingerprint_could_not_measure_and_that_it_will_be_captured_again(self):
        self.ignore("outside", "pkg/")
        config, directory = self.start()
        original = directory / freeze.ORIGINAL
        (original / "outside").symlink_to(self.base, target_is_directory=True)
        first = self.op(config, "capture_baseline")
        self.assertEqual({key: first[key] for key in ("fingerprint_complete", "unmeasured", "recapture_after_preparation")},
                         {"fingerprint_complete": False, "unmeasured": {"unfollowed_directory_symlink": 1},
                          "recapture_after_preparation": True})
        said = [event for event in json.loads((directory / "public.json").read_text())["events"]
                if event.get("codes") == ["baseline_fingerprint_incomplete"]]
        self.assertEqual(len(said), 1)
        self.assertIn("1 unfollowed_directory_symlink", said[0]["message"])
        self.assertNotIn("outside", said[0]["message"])  # an event names no file
        record = execution._read(directory / "baseline-result.json")
        self.assertEqual(record["unmeasured"], [{"kind": "tree", "name": "outside",
                                                 "reason": "unfollowed_directory_symlink"}])
        again = self.op(config, "capture_baseline")  # never reused: every capture runs the checks again
        self.assertEqual((again["reused"], again["fingerprint_complete"]), (False, False))

    def test_a_link_into_the_tree_leaves_the_fingerprint_complete_and_the_baseline_reusable(self):
        self.ignore("outside", "pkg/")
        config, directory = self.start()
        original = directory / freeze.ORIGINAL
        (original / "pkg").mkdir()
        (original / "pkg/tests").symlink_to(original / "tests", target_is_directory=True)  # as a build writes it
        first = self.op(config, "capture_baseline")
        self.assertEqual((first["reused"], first["fingerprint_complete"]), (False, True))
        self.assertNotIn("unmeasured", first)
        self.assertNotIn("recapture_after_preparation", first)
        self.assertTrue(self.op(config, "capture_baseline")["reused"])
        codes = [code for event in json.loads((directory / "public.json").read_text())["events"]
                 for code in event.get("codes") or []]
        self.assertNotIn("baseline_fingerprint_incomplete", codes)


class OriginalLeftoverRecoveryTests(DesignJob):
    """B17: a stop while an original check ran after the seal made the job unresumable.

    A retained check keeps a scratch file in its working directory and removes it at the end. A
    cancel, the budget or a crash during a post-seal capture left the file, recovery rewound only
    the candidate's worktree, and every later use of the original raised CheckpointInvalid. A
    preparation recipe that changed the original's tree did the same to a job offered a resume."""

    def test_recovery_returns_the_original_worktree_to_its_sealed_tree(self):
        config, directory = self.start(seal=True)
        self.ignore("build-output.so")
        original = directory / freeze.ORIGINAL
        (original / "scratch-output.txt").write_text("what a stopped check left\n")
        (original / "nested/deeper").mkdir(parents=True)
        (original / "nested/deeper/left.txt").write_text("x\n")
        (original / "core.py").write_text("# changed\n")
        (original / "build-output.so").write_bytes(b"an ignored build output")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "original worktree changed"):
            invoke(config, "capture_baseline")
        execution._recover_checkpoint(config)  # what a resume does first
        self.assertFalse((original / "scratch-output.txt").exists())
        self.assertFalse((original / "nested").exists())
        self.assertEqual(execution._text_git(original, "status", "--porcelain", "--", ".", ":!.nanolize"), "")
        self.assertTrue((original / "build-output.so").exists())  # ignored files stay
        self.assertEqual(freeze._sealed(original), self.head(config)["original"])
        self.assertEqual(self.op(config, "capture_baseline")["outcome"], "ready")  # before: CheckpointInvalid

    def test_a_preparation_that_changed_the_original_is_resumable(self):
        writes = {"name": "writes-source", "argv": [sys.executable, "-c", "open('generated.py', 'w').write('x = 1')"]}
        config, directory = self.start(seal=True, prepare_checks=[writes])
        with self.assertRaisesRegex(RuntimeError, "changed the original's source"):
            invoke(config, "prepare_environment")
        execution._recover_checkpoint(config)
        self.assertFalse((directory / freeze.ORIGINAL / "generated.py").exists())
        self.assertEqual(self.op(config, "capture_baseline")["outcome"], "ready")  # before: CheckpointInvalid


class DesignNativeOutputsTests(DesignJob):
    """B18: design trials ran without the build outputs the baseline's knockouts lend.

    A preparation recipe builds a native library in place in the original (git-ignored). The
    original's checks pass and are knocked out with it lent, but the design's private tree, a clean
    checkout, had none: every designed test failed there (not_passing_on_original), and a designer
    could not run its drafts either."""

    def test_designed_tests_run_with_the_originals_native_build_outputs(self):
        # export reads a git-ignored library that the owner's preparation builds in the original's worktree.
        (self.root / "extra.py").write_text(
            "import os\n\n\ndef export(value):\n    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "
            "'libsuffix.so')) as stream:\n        return str(value) + stream.read().strip()\n")
        self.ignore("*.so")
        build = {"name": "build-native", "argv": [sys.executable, "-c", "open('libsuffix.so', 'w').write('')"]}
        config, directory = self.design_job(prepare_checks=[build])
        self.op(config, "create_workspace")
        self.op(config, "prepare_environment")
        self.op(config, "capture_baseline")
        designed = invoke(config, "design_leaf_tests")
        record = self.designed(directory)
        # Before: rejected in every round (not_passing_on_original, not_repeated_identically).
        self.assertEqual([test["path"] for test in record["accepted"]], [DESIGNED], record["rejected"])
        self.assertEqual((designed["outcome"], designed["plan_changed"]), ("done", True))
        self.assertTrue((directory / "design/tree/libsuffix.so").is_file())  # lent to the private tree


class UnsafeBaselineSealTests(DesignJob):
    """B37: an unsafe baseline ended a controller job for good. capture_baseline returned failed
    without ending the batch, and the seal_contract after it in the same batch raised.

    Since no controller round is held before the first full comparison, what an agent chose at the
    stop (to capture again) is the mainline's rule: one forced capture, then the stop, which waits
    for the job's owner. The seal's own refusal is as it was."""
    ROUNDS_FROM_START = False  # under the rule of the first comparison (the shared setup lifts it for other tests)

    def test_seal_contract_refuses_an_unsafe_baseline(self):
        from nanolize import baseline_guard
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS})
        _, config = self.direct_job(controller)
        directory = execution.Path(config["job_dir"])
        capture = baseline_guard.capture

        def unsafe(*args, **kwargs):
            result = capture(*args, **kwargs)
            result["baseline"]["issues"].append({"code": "checks_modified_inputs", "detail": "changed"})
            return result
        self.op(config, "create_workspace")
        with patch.object(baseline_guard, "capture", side_effect=unsafe):
            self.assertEqual(self.op(config, "capture_baseline")["outcome"], "failed")
        self.op(config, "design_leaf_tests")
        readiness = (directory / "execution-readiness.json").read_bytes()
        sealed = invoke(config, "seal_contract")  # before: RuntimeError, and the job failed for good
        self.assertEqual(sealed["outcome"], "blocked")
        self.assertIn("unsafe", sealed["reason"])
        self.assertFalse(execution._has_checkpoint(directory))
        self.assertEqual((directory / "execution-readiness.json").read_bytes(), readiness)  # nothing written
        # Unasked, the job does not take seal_contract again (blocked, then an internal error). Before: it
        # stopped there, saying why, and a controller's agent could capture the baseline again instead. No
        # agent is asked before the first comparison now, so the mainline captures it again itself, once.
        from nanolize.job_tools import begin_session, read_state
        from nanolize.strategies import Step, Stop, advice, controller as rounds, fixed
        self.assertEqual(advice.step(read_state(config)), Step("capture_baseline", {"force": True}, caller=fixed.CALLER))
        with patch.object(baseline_guard, "capture", side_effect=unsafe):
            self.assertEqual(self.op(config, "capture_baseline", {"force": True})["outcome"], "failed")
        # Still unsafe: the step is the stop, saying why, and not one more capture. The seal refuses the
        # baseline as it did, so nothing is sealed on it.
        step = advice.step(read_state(config))
        self.assertIsInstance(step, Stop)
        self.assertTrue(step.overridable)
        self.assertIn("unsafe", str(step.error))
        sealed = invoke(config, "seal_contract")
        self.assertEqual(sealed["outcome"], "blocked")
        self.assertIn("unsafe", sealed["reason"])
        self.assertFalse(execution._has_checkpoint(directory))
        # No round is held here, so nobody but the owner can lift the stop: the job waits for its owner
        # (a worker pauses it), told that no round was held and not that an agent did not answer.
        waits = rounds._unanswered(read_state(config), step)
        self.assertIsInstance(waits.error, execution.ControllerUnanswered)
        self.assertIs(waits.error.stop, step.error)
        self.assertIn("where no controller round is held", waits.error.public_text)
        self.assertNotIn("did not answer", waits.error.public_text)
        # The owner resumes the job once the cause is gone: the new launch captures again once more, the
        # baseline is safe, and the freeze goes on to its seal.
        begin_session(directory, "resume")
        again = advice.step(read_state(config))
        self.assertEqual(again, Step("capture_baseline", {"force": True}, caller=fixed.CALLER))
        self.assertEqual(self.op(config, again.tool, again.params)["outcome"], "ready")
        self.assertEqual(advice.step(read_state(config)), Step("seal_contract", {}, caller=fixed.CALLER))
        self.assertNotEqual(self.op(config, "seal_contract")["outcome"], "failed")
        self.assertTrue(execution._has_checkpoint(directory))


class PreparationNetworkTests(DesignJob):
    """B40: the controller's prepare_environment ran recipes without the network the fixed path's
    preparation keeps (execution._checks_phase), so install recipes failed where a sandbox exists."""

    def test_recipes_keep_the_network_unless_they_say_otherwise(self):
        recipes = [{"name": "install", "argv": next_freeze.PASS},
                   {"name": "offline", "argv": next_freeze.PASS, "network": False}]
        config, _ = self.start(prepare_checks=recipes)
        seen, run = [], execution.checks_api._run_check

        def recorded(root, check):
            seen.append(check.get("network"))
            return run(root, check)
        with patch.object(execution.checks_api, "_run_check", side_effect=recorded):
            self.assertEqual(self.op(config, "prepare_environment")["outcome"], "passed")
        self.assertEqual(seen, [True, False])  # before: [None, False]


class ScenarioTargetsTests(unittest.TestCase):
    """B45: scenarios "all" gave a charged designer session to exempted leaves, which have no valid
    test (the owner's coverage_exemptions, a graph-contract manifest's internal capabilities), and
    the event said they had their valid tests."""

    def test_only_leaves_with_valid_tests_are_asked_for_scenarios_alone(self):
        import tempfile
        from pathlib import Path
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        nodes = [{"id": "app", "parent": None, "files": []}, {"id": "core", "parent": "app", "files": ["core.py"]},
                 {"id": "extra", "parent": "app", "files": ["extra.py"]}]
        plan = {"git_head": "0" * 40, "capabilities": nodes, "selection": {"kept": ["app", "core", "extra"]},
                "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        policy = validate_policy({"scenarios": "all", "test_template": {
            "argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}})
        config = {"check_validation": policy, "runner_argv": ["codex"], "job_id": "a" * 32,
                  "created_epoch": time.time(), "job_timeout": 36000}
        baseline = {"leaf_coverage": {"missing": [], "valid": ["core"], "exempted": ["extra"], "why_missing": {}}}
        with patch.object(execution, "_event") as event, patch("nanolize.leaf_test_design._private_repository"), \
                patch("nanolize.leaf_test_design.design_tests", return_value=([], [], [], None)) as designed:
            execution._freeze_designed_tests(config, plan, baseline, base, base)
        self.assertEqual((designed.call_args.args[3], designed.call_args.kwargs["covered"]), (["core"], ["core"]))
        said = [call.args[2] for call in event.call_args_list if call.args[2].startswith("Designing")]
        self.assertEqual(said, ["Designing scenario files for 1 selected leaves that have their valid tests."])


OLD = "tests/test_old.py::"


class SealedRecordsTests(DesignJob):
    """B46, B64 and B66: what decides acceptance is sealed, tests outside the selection are set aside
    without a design, and a checkpoint written on a change of contract keeps its artifacts' digests."""

    def job(self, **options):
        """A controller job without test design whose conversion left out a check: its test
        test_outside belongs to extra, which the selection excludes."""
        self.manifest["original_checks"] = [{
            "name": "old-tests", "files": ["tests/test_old.py"], "left_out": "split", "names": [],
            "check": {"name": "old-tests", "argv": [sys.executable, "-m", "pytest", "tests/test_old.py"],
                      "capabilities": ["core"]},
            "tests": [{"id": OLD + "test_inside", "coupled": True, "disposition": "migrate"},
                      {"id": OLD + "test_outside", "coupled": True, "disposition": "migrate", "capabilities": ["extra"]}]}]
        config, directory = self.start(seal=True, **options)
        return config, directory

    def test_original_tests_outside_the_selection_are_set_aside_without_a_design(self):
        from nanolize import original_checks
        config, directory = self.job()  # no check_validation: nothing is designed
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual(plan["excluded"], ["extra"])
        states = original_checks.states(original_checks.load(directory, plan))
        # Before: unverified (only a design that ran set it aside), and the job delivered one more gap.
        self.assertEqual(states, {OLD + "test_inside": "unverified", OLD + "test_outside": "excluded"})

    def test_the_record_of_the_original_checks_and_every_contracts_plan_are_sealed(self):
        from nanolize.job_tools import contract
        config, directory = self.job()
        sealed = json.loads((directory / "checkpoint.json").read_text())["frozen_hashes"]
        initial = contract.plan_path(directory, contract.INITIAL)
        for path in (directory / "original-checks.json", initial):
            self.assertIn(str(path), sealed)  # before: neither was
        self.assertEqual(initial.read_bytes(), (directory / "plan.json").read_bytes())
        saved = invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})
        sealed = json.loads((directory / "checkpoint.json").read_text())["frozen_hashes"]
        self.assertIn(str(contract.plan_path(directory, saved["contract"])), sealed)
        execution._validate_checkpoint(config)
        for path in (directory / "original-checks.json", initial, contract.plan_path(directory, saved["contract"])):
            with self.subTest(path=path.name):
                kept = path.read_bytes()
                path.write_bytes(kept.replace(b"unverified", b"excluded") if b"unverified" in kept
                                 else kept.replace(b'"core-contract"', b'"core-contract-x"'))
                self.assertNotEqual(path.read_bytes(), kept)
                with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence"):
                    execution._validate_checkpoint(config)
                path.write_bytes(kept)

    def test_a_change_of_contract_keeps_the_artifacts_the_checkpoint_sealed(self):
        config, directory = self.job()
        forced = self.op(config, "capture_baseline", {"force": True})  # an artifact sealed after the freeze
        artifact = str(directory / "artifacts" / (forced["artifact"] + ".json"))
        self.assertIn(artifact, json.loads((directory / "checkpoint.json").read_text())["artifact_hashes"])
        invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})
        hashes = json.loads((directory / "checkpoint.json").read_text())["artifact_hashes"]
        self.assertIn(artifact, hashes)  # before: the change of contract's checkpoint dropped it
        # A job prepares no task benchmark: it has no tool for one.
        with self.assertRaisesRegex(ValueError, "Unknown job tool: prepare_tasks"):
            invoke(config, "prepare_tasks")


class RecapturableTests(DesignJob):
    """B90: whether a job whose original changed under its first capture may wait for a resume was
    read off the journal's last op line, which a query answered after the capture can be."""

    def test_a_query_after_a_failed_background_capture_keeps_the_job_resumable(self):
        from nanolize.job_tools import background
        self.ignore("*.so")
        # A check that rebuilds an ignored native binary while it runs: the original's tree is the one sealed.
        self.manifest["checks"].append({"name": "rebuilds", "capabilities": ["core"], "argv": [
            sys.executable, "-c", "import time; open('build-cache.so', 'w').write(repr(time.time()))"]})
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS})
        _, config = self.direct_job(controller)
        directory = execution.Path(config["job_dir"])
        self.op(config, "create_workspace")
        self.assertEqual(invoke(config, "capture_baseline", background=True)["outcome"], "running")
        deadline = time.monotonic() + 120
        while background.busy(directory) and time.monotonic() < deadline:
            time.sleep(0.05)
        from nanolize import baseline_guard
        self.assertIsInstance(background.failure(directory), baseline_guard.OriginalChanged)
        self.assertTrue(execution._recapturable(config))  # the capture is the last step
        self.assertEqual(invoke(config, "get_run_state")["outcome"], "ok")  # a query the controller asked meanwhile
        self.assertTrue(execution._recapturable(config))  # before: False, and the job failed for good


if __name__ == "__main__":
    unittest.main()
