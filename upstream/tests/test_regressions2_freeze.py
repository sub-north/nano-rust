# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Second-round regressions of the freeze, the leaf test design and the checkpoints: each test names its defect."""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_leaf_test_design as design
import test_next_candidates as candidates
import test_next_freeze as next_freeze
from test_regressions_freeze import DESIGNED, DesignJob
from nanolize import execution, job_runner, leaf_test_design, verification
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import begin_session, freeze, invoke, ledger, read_state
from nanolize.leaf_coverage import awaiting_knockout, leaf_coverage
from nanolize.leaf_test_validity import not_run, test_problems, validate_policy
from nanolize.strategies import Step, advice, fixed

ASSETS = Path(execution.__file__).resolve().parent / "assets"  # the run page that ships with this nanolize
UNSEALED = freeze.NEXT_ORDER[:-1]  # every step of a controller job's freeze but the seal


class StaleBaselineSealTests(DesignJob):
    """B89: seal_contract sealed a baseline that a comparison would no longer use.

    A preparation of the original after the last capture advances the original's environment
    revision, and what the original's checks read can change without one (an installed
    distribution). seal_contract checked neither: it returned done, and baseline-result.json, the
    verification bundle and the protected files came from the stale capture, while every
    comparison refused it (no baseline for the revision in force)."""
    prepare = next_freeze.NextFreezeTests.prepare
    baseline = next_freeze.NextFreezeTests.baseline

    def frozen_until_the_seal(self, **options):
        """A controller job whose freeze ran up to the seal: (config, job directory)."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS},
                                     **options)
        _, config = self.direct_job(controller)
        for name in UNSEALED:
            self.op(config, name)
        return config, Path(config["job_dir"])

    def test_a_baseline_captured_before_the_original_was_prepared_again_is_not_sealed(self):
        config, directory = self.frozen_until_the_seal(prepare_checks=[self.prepare()])
        self.op(config, "prepare_environment")  # the original, after its last capture
        self.op(config, "prepare_environment", {"target": "candidate"})  # as the default freeze prepares both
        kept = kept_bytes(directory, ("baseline-result.json", "execution-readiness.json", "plan.json"))
        sealed = invoke(config, "seal_contract")  # before: done, on the capture of revision 0
        self.assertEqual(sealed["outcome"], "blocked", sealed)
        self.assertIn("revision 0 of the original's environment", sealed["reason"])
        self.assertIn("capture_baseline", sealed["reason"])
        self.assertEqual({name: (directory / name).read_bytes() for name in kept}, kept)
        self.assertFalse(execution._has_checkpoint(directory))
        self.assertFalse((directory / "authoring").exists())
        # Unasked, the job captures the baseline again before it seals (before: it took the seal). A plain
        # capture does: the guard reuses only a baseline whose fingerprint holds for the revision in force.
        step = advice.step(read_state(config))
        self.assertEqual((step.tool, step.params), ("capture_baseline", {}))
        captured = self.op(config, "capture_baseline")
        self.assertFalse(captured["reused"])
        self.assertEqual(advice.taken(read_state(config), advice.step(read_state(config))).tool, "seal_contract")
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        record = json.loads((directory / "baseline-result.json").read_text())
        head = ledger.revisions(read_state(config).checkpoint["progress"])
        self.assertEqual(record["reuse_guard"]["original_environment_revision"], head["original_environment_revision"])
        self.assertEqual(self.baseline(config), captured["artifact"])  # what a comparison uses is what was sealed

    def test_a_baseline_whose_fingerprint_no_longer_holds_is_not_sealed(self):
        config, directory = self.frozen_until_the_seal()
        observe = verification._environment

        def changed(*args, **kwargs):  # an installation every check's interpreter sees changed since the capture
            value = observe(*args, **kwargs)
            value["platform"]["dependency_revision"] = "new-shared-install"
            return value
        with patch.object(verification, "_environment", side_effect=changed):
            kept = kept_bytes(directory, ("baseline-result.json", "execution-readiness.json"))
            sealed = invoke(config, "seal_contract")  # before: done
            self.assertEqual(sealed["outcome"], "blocked", sealed)
            self.assertIn("changed since it was captured (environment)", sealed["reason"])
            self.assertEqual({name: (directory / name).read_bytes() for name in kept}, kept)
            self.assertFalse(execution._has_checkpoint(directory))
            # The records alone do not show it, so the advice the agent reads still names the seal; the
            # worker that takes it unasked fingerprints the original first and captures again.
            state = read_state(config)
            self.assertEqual(advice.step(state).tool, "seal_contract")
            self.assertEqual(advice.taken(state, advice.step(state)), Step("capture_baseline", caller=fixed.CALLER))
            self.assertFalse(self.op(config, "capture_baseline")["reused"])
            state = read_state(config)
            self.assertEqual(advice.taken(state, advice.step(state)).tool, "seal_contract")
            self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_a_candidates_preparation_leaves_the_originals_baseline_sealable(self):
        # As a comparison does, the seal takes a baseline of a complete fingerprint whatever the
        # candidate's environment revision: preparing the candidate never makes the original's stale.
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS},
                                     prepare_checks=[self.prepare()])
        _, config = self.direct_job(controller)
        directory = Path(config["job_dir"])
        for name in ("create_workspace", "prepare_environment", *UNSEALED[1:]):
            self.op(config, name)
        captured = json.loads((directory / "baseline-result.json").read_text())
        self.op(config, "prepare_environment", {"target": "candidate"})  # after the capture
        self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        self.assertEqual(json.loads((directory / "baseline-result.json").read_text()), captured)


def kept_bytes(directory, names):
    return {name: (directory / name).read_bytes() for name in names}


class KnockoutNotRunTests(unittest.TestCase):
    """B91: a knockout that never ran was reported as a test that survived it.

    test_problems mapped every pair that is not a kill by behavior, and not a budget stop, to
    no_behavioral_knockout_failure: also a check whose knockout control timed out or failed, an
    export that did not match or that a check changed, a check that does not pass in a pristine
    export and a heavy check, none of which a knockout ran on. Designers were asked for stronger
    assertions and owners told the test did not notice the knockout, of a test nothing is known of."""

    VALID = {"baseline_passed": True, "stability": "stable", "light": True}
    NOT_RUN = ({"outcome": "not_assessed", "reason": "timed_out"},  # the control
               {"outcome": "error", "reason": "frozen_tree_mismatch"},
               {"outcome": "error", "reason": "checks_modified_inputs"},
               {"outcome": "not_assessed", "reason": "export_control_not_passed"},
               {"outcome": "not_assessed", "reason": "heavy_check"},
               {"outcome": "error", "reason": "timed_out"},  # the run with the leaf knocked out
               {"outcome": "unconfirmed_kill", "reason": "timed_out"})  # the run that was to confirm a kill

    def test_a_knockout_that_never_ran_has_a_code_of_its_own(self):
        for pair in self.NOT_RUN:
            with self.subTest(pair=pair):
                self.assertEqual(test_problems(self.VALID, pair), ["knockout_not_run"])  # before: no_behavioral_...
        # What a knockout that ran showed, and the budget's stop, are as they were.
        for pair, code in (({"outcome": "survived"}, "no_behavioral_knockout_failure"),
                           ({"outcome": "unconfirmed_kill", "reason": "kill_not_reproduced"},
                            "no_behavioral_knockout_failure"),
                           ({"outcome": "killed", "kill_kind": "unknown"}, "no_behavioral_knockout_failure"),
                           ({"outcome": "not_assessed", "reason": "knockout_budget_exhausted"},
                            "knockout_not_assessed"),
                           ({"outcome": "unconfirmed_kill", "reason": "knockout_budget_exhausted"},
                            "knockout_not_assessed")):
            with self.subTest(pair=pair):
                self.assertEqual(test_problems(self.VALID, pair), [code])
        self.assertEqual(test_problems(self.VALID, {"outcome": "killed", "kill_kind": "behavior"}), [])

    def test_a_leaf_with_nothing_to_knock_out_is_no_knockout_that_never_ran(self):
        # main's rule beside B91 (they met in the merge): a test of a leaf whose own Python files define no
        # function, or that has no such file, is valid without the knockout, which is skipped. It is not a
        # test nothing is known of, and its designer is told nothing about its strength.
        for reason in ("no_function_bodies", "no_exclusive_python_source"):
            pair = {"outcome": "not_assessable", "reason": reason}
            with self.subTest(reason=reason):
                self.assertEqual((test_problems(self.VALID, pair), not_run(pair)), ([], False))
        # A knockout that only broke importing is no such leaf: its tests stay invalid, with its own code.
        self.assertEqual(test_problems(self.VALID, {"outcome": "not_assessable", "reason": "knockout_breaks_import"}),
                         ["knockout_breaks_import"])

    def test_a_test_of_a_leaf_with_nothing_to_knock_out_may_still_not_leave_a_file(self):
        # The designer's prompt: for such a leaf the knockout "is skipped and a file is accepted when it passes
        # the others". Leaving the project as it found it (B03) is one of the others.
        path = "tests/nanolize_contracts/extra/test_export.py"
        test = {"path": path, "capability": "extra", "check": {"name": "contract-extra-1"}}
        record = {"validity": {"checks": {"contract-extra-1": dict(self.VALID)},
                               "matrix": {"contract-extra-1": {"extra": {"outcome": "not_assessable",
                                                                         "reason": "no_function_bodies"}}}}}
        plan = {"manifest": {}, "retain_percent": 50, "locked": [], "excluded": []}

        def trial(left):
            with patch.object(leaf_test_design, "_with_tests", return_value={}), \
                    patch.object(leaf_test_design, "_resources", return_value={}), \
                    patch.object(leaf_test_design, "_captured", return_value=record), \
                    patch.object(leaf_test_design, "_leaving", return_value=left):
                return leaf_test_design._trial(Path("."), plan, [test], {}, Path("baseline.json"), 1, 0)
        self.assertEqual(trial({}), ([test], [], []))  # accepted without a knockout
        passed, failed, survived = trial({path: ["export-note.txt"]})
        self.assertEqual((passed, survived, failed[0]["reasons"][0]), ([], [], leaf_test_design.LEAVES_FILES))

    def test_the_leaves_test_design_is_asked_for_stay_the_same(self):
        matrix = {"a-slow": {"a": {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"}},
                  "b-heavy": {"b": {"outcome": "not_assessed", "reason": "heavy_check"}},
                  "c-flaky": {"c": {"outcome": "unconfirmed_kill", "reason": "kill_not_reproduced"}},
                  "d-hung": {"d": {"outcome": "error", "reason": "timed_out"}}}
        plan = {"capabilities": [{"id": leaf, "parent": None, "files": [leaf + ".py"]} for leaf in "abcd"],
                "selection": {"kept": list("abcd")},
                "checks": {"retained": [{"name": name, "capabilities": list(pairs)} for name, pairs in matrix.items()]}}
        result = leaf_coverage(plan, {"policy": validate_policy({"strict": True}), "matrix": matrix,
                                      "checks": {name: dict(self.VALID) for name in matrix}})
        self.assertEqual(result["why_missing"], {"a": ["knockout_not_assessed"], "b": ["knockout_not_run"],
                                                 "c": ["no_behavioral_knockout_failure"], "d": ["knockout_not_run"]})
        self.assertEqual(awaiting_knockout(result["why_missing"]), ["a"])  # design is asked for b, c and d, as before

    def test_the_designer_is_told_that_nothing_is_known_of_the_tests_strength(self):
        pair = {"outcome": "not_assessed", "reason": "heavy_check"}
        notes = leaf_test_design._knockout_notes("knockout_not_run", pair, ["extra.export"])
        self.assertEqual(len(notes), 1)
        self.assertIn("(heavy_check)", notes[0])
        self.assertIn("nothing is known", notes[0])
        self.assertNotIn("extra.export", notes[0])  # no word of the calls made while the file is loaded
        self.assertNotIn("None", leaf_test_design._knockout_notes("knockout_not_run", {})[0])  # no knockout planned

    def test_the_run_page_labels_it(self):
        self.assertIn('knockout_not_run: "knockout could not run"', (ASSETS / "run-graph.js").read_text())


# A designed test of the fixture's leaf that passes on the original.
EXPORTS = "import extra\n\n\ndef test_export():\n    assert extra.export(5) == '5'\n"
# A designed test whose run with its leaf knocked out never ends: it calls the leaf until a call returns.
HANGS = ("import time\n\nimport extra\n\n\ndef test_export():\n    while True:\n        try:\n"
         "            value = extra.export(5)\n            break\n        except Exception:\n"
         "            time.sleep(0.05)\n    assert value == '5'\n")


class DesignedKnockoutNotRunTests(DesignJob):
    """B91, the designer's part: a file whose knockout did not run was sent back as a weak test."""

    def test_a_file_whose_batch_got_no_gpu_is_sent_back_as_such_and_not_as_one_that_fails(self):
        # G2/G4: a designed file that asks for GPUs is tried in a batch that asks for them. Where the scheduler
        # gave that batch none, the file did not run. Before (had a designed check been able to ask): "fails
        # on the original, not repeated, knockout not run, not light", of a file nobody had run.
        from nanolize import check_executor, verification
        self.repository()
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.base / "design-state", "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        template = leaf_test_design._template({"argv": [sys.executable, "-B", "bin/pytest", "{test_file}",
                                                        "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."},
                                               "timeout": 4})
        test = {"path": DESIGNED, "content": EXPORTS, "features": [], "knowledge_ids": [], "gpus": 2}
        test = {**test, "capability": "extra",
                "check": leaf_test_design._check(template, "extra", test, identity[:6] + "-1")}
        self.assertEqual(test["check"]["gpus"], 2)  # the check asks for what the file's entry says
        leaf_test_design._commit(tree, base, [test])
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        sent = []

        class NoGpus:
            """The job's node executor, for a scheduler that gives no GPU: the checks of a batch that asks
            for some did not run (check_executor.SlurmExecutor.call), and the matrix runs here."""
            settings = {}

            def batch_seconds(self, seconds, measured=None):
                return 3600

            def call(self, function, seconds, **arguments):
                sent.append((function, [check.get("gpus") for check in (
                    arguments["checks"].values() if isinstance(arguments["checks"], dict) else arguments["checks"])]))
                return [check_executor.no_gpu(check) for check in arguments["checks"]] if function == "_run_checks" else None
        with patch.object(check_executor, "remote", return_value=NoGpus()):
            passed, failed, survived = leaf_test_design._trial(tree, plan, [test], validate_policy(design.POLICY),
                                                               directory / "baseline-1.json", 1, time.time() + 600)
        self.assertEqual((passed, survived, sent[0]), ([], [], ("_run_checks", [2])))
        self.assertEqual(failed[0]["reasons"], ["no_gpu_within_wait_limit", leaf_test_design.NO_GPU_NOTE])
        self.assertNotIn("failure", failed[0])  # nothing failed: there is nothing to say of a failure
        # Its pair of the knockout matrix says the same, and so does the record of the check.
        record = json.loads((directory / "baseline-1.json").read_text())  # it names the sealed baseline
        baseline = json.loads(Path(record["original_baseline"]["path"]).read_text())
        name = test["check"]["name"]
        self.assertEqual(baseline["validity"]["matrix"][name], {"extra": {"outcome": "not_assessed",
                                                                          "reason": "no_gpu_within_wait_limit"}})
        self.assertEqual(baseline["validity"]["checks"][name]["not_run"], "no_gpu_within_wait_limit")
        # The one code, whatever else the record of a check that never ran holds; and no other check has it.
        self.assertEqual(test_problems({"baseline_passed": False, "stability": "not_assessed", "light": False,
                                        "not_run": "no_gpu_within_wait_limit"}, {"outcome": "not_assessed"}),
                         ["no_gpu_within_wait_limit"])
        self.assertEqual(test_problems({"baseline_passed": False, "stability": "stable"}, {"kill_kind": "behavior"}),
                         ["not_passing_on_original"])
        # A file that ran, and whose knockout got no GPU (the matrix was sent again without it), has the same
        # code in the knockout's place and the same sentence: nothing kept it from a verdict but GPUs. (Review
        # F-13: it went back as "knockout could not run", with advice about the light limit and clean exports.)
        self.assertEqual(test_problems({"baseline_passed": True, "stability": "stable", "light": True},
                                       {"outcome": "not_assessed", "reason": "no_gpu_within_wait_limit"}),
                         ["no_gpu_within_wait_limit"])
        sent.clear()

        class NoGpusForTheMatrix(NoGpus):
            """The file's own batch got its GPUs (it runs here); the matrix that was to knock it out got none."""

            def call(self, function, seconds, **arguments):
                if function == "_run_checks":
                    return None
                sent.append(("knockouts", sorted(name for name, row in arguments["results"].items() if row["status"] == "passed")))
                if arguments["results"][name]["status"] == "passed":
                    raise check_executor._NotStarted("the batch did not start within 1200 s in the queue",
                                                     cause=check_executor.QUEUE_LIMIT)
                return None  # sent again without it: the matrix runs here, and knocks out nothing of the file

            def without_gpus(self, error, checks, results, policy=None, every=False):
                return {**results, **{key: check_executor.no_gpu(check) for key, check in checks.items() if check.get("gpus")}}
        with patch.object(check_executor, "remote", return_value=NoGpusForTheMatrix()):
            passed, failed, survived = leaf_test_design._trial(tree, plan, [test], validate_policy(design.POLICY),
                                                               directory / "baseline-2.json", 2, time.time() + 600)
        self.assertEqual((passed, survived, sent), ([], [], [("knockouts", [name]), ("knockouts", [])]))
        self.assertEqual(failed[0]["reasons"], ["no_gpu_within_wait_limit", leaf_test_design.NO_GPU_NOTE])

    def test_the_run_page_labels_a_leaf_whose_tests_got_no_gpu(self):
        text = (ASSETS / "run-graph.js").read_text()
        self.assertIn('no_gpu_within_wait_limit: "its batch got no GPU"', text)
        self.assertIn('"its batch got no GPU": "所在批次没有申请到 GPU"', text)

    def test_a_file_whose_knockout_timed_out_is_sent_back_as_such(self):
        self.repository()
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.base / "design-state", "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        template = leaf_test_design._template({"argv": [sys.executable, "-B", "bin/pytest", "{test_file}",
                                                        "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."},
                                               "timeout": 4})
        test = {"path": DESIGNED, "content": HANGS, "features": [], "knowledge_ids": []}
        test = {**test, "capability": "extra",
                "check": leaf_test_design._check(template, "extra", test, identity[:6] + "-1")}
        leaf_test_design._commit(tree, base, [test])
        plan = plan_capabilities(tree, self.manifest, excluded=[])
        passed, failed, survived = leaf_test_design._trial(tree, plan, [test], validate_policy(design.POLICY),
                                                           directory / "baseline-1.json", 1, time.time() + 600)
        self.assertEqual((passed, survived), ([], []))
        reasons = failed[0]["reasons"]
        self.assertEqual(reasons[0], "knockout_not_run", reasons)  # before: no_behavioral_knockout_failure
        self.assertEqual(len(reasons), 2, reasons)
        self.assertIn("nothing is known", reasons[1])


def ledger_sealed(job_dir):
    """The ledger artifacts the job's committed checkpoint seals, by id."""
    record = json.loads((Path(job_dir) / "checkpoint.json").read_text())
    return sorted(Path(name).stem for name in record["artifact_hashes"] if Path(name).parent.name == "artifacts")


class AuthoringCheckpointArtifactsTests(candidates.NextJob, unittest.TestCase):
    """N6, the author calls' and saves' part: their checkpoints dropped the digests of the artifacts the
    checkpoint before them sealed (an observation, a baseline captured after the freeze), so a resumed
    job no longer refused one that had changed."""

    def test_author_calls_saves_and_restores_keep_the_artifacts_sealed_before_them(self):
        self.start(max_attempts=4)
        kept = [self.call("capture_baseline", force=True)["artifact"]]  # sealed after the freeze
        self.assertEqual(ledger_sealed(self.job_dir), kept)
        self.assertEqual(self.call("run_agent")["outcome"], "completed")
        self.assertEqual(ledger_sealed(self.job_dir), kept)  # before: []
        self.assertEqual(self.call("save_candidate", reason="The first")["outcome"], "done")
        self.assertEqual(ledger_sealed(self.job_dir), kept)
        kept = sorted([*kept, self.call("compare_behavior")["artifact"]])
        self.assertEqual(self.call("run_agent", role="repair")["outcome"], "completed")
        self.assertEqual(ledger_sealed(self.job_dir), kept)
        self.assertEqual(self.call("save_candidate", reason="The second")["outcome"], "done")
        kept = sorted([*kept, self.call("compare_behavior")["artifact"]])
        restored = self.call("restore_candidate", candidate_id="candidate-1", reason="Back to the first")
        self.assertEqual(restored["outcome"], "done")
        self.assertEqual(ledger_sealed(self.job_dir), kept)  # a frozen checkpoint, then the save's edited one
        execution._validate_checkpoint(self.config)
        path = self.job_dir / "artifacts" / (kept[0] + ".json")
        path.write_bytes(path.read_bytes() + b"\n")  # the same record, other bytes
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence or checkpoint artifacts changed"):
            execution._recover_checkpoint(self.config)

    def test_a_save_stopped_after_it_replaced_the_jobs_records_stays_resumable(self):
        # Only the ledger's artifacts are carried: the records of the candidate before (the runner result,
        # the report mapping) are left to the save that writes them again before its own checkpoint.
        self.start(max_attempts=4)
        self.candidate()
        self.call("compare_behavior")
        self.assertEqual(self.call("run_agent", role="repair")["outcome"], "completed")
        with patch.object(ledger, "archive", side_effect=execution.JobStopped("Stopped after the records")), \
                self.assertRaises(execution.JobStopped):
            self.call("save_candidate", reason="The second")
        execution._recover_checkpoint(self.config)  # a resume: no CheckpointInvalid
        self.assertEqual(self.call("save_candidate", reason="The second")["outcome"], "done")


class FixedDecisionArtifactsTests(unittest.TestCase):
    """N6, a fixed job's decision: evaluate_acceptance(adopt=true) sealed the verified checkpoint without
    the observations the candidate's edited checkpoint sealed (its checks, comparison and installation),
    which deliver then carried no further."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def test_the_adopted_decision_keeps_the_observations_sealed_before_it(self):
        _, config = self.direct_job(self.controller())
        begin_session(config["job_dir"], "test")
        adopt = Step("evaluate_acceptance", {"adopt": True})
        for _ in range(20):
            if fixed.next_step(read_state(config)) == adopt:
                break
            job_runner.step(config, 1)
        observed = ledger_sealed(config["job_dir"])
        self.assertEqual([name.split("-")[0] for name in observed], ["checks", "installation", "verification"])
        taken = job_runner.step(config, 1)
        self.assertEqual(taken[0]["tool"], "evaluate_acceptance")
        self.assertEqual(json.loads((Path(config["job_dir"]) / "checkpoint.json").read_text())["phase"], "verified")
        self.assertEqual(ledger_sealed(config["job_dir"]), observed)  # before: []
        execution._validate_checkpoint(config)
        self.assertEqual(job_runner.step(config, 1)[0]["tool"], "deliver")
        self.assertEqual(ledger_sealed(config["job_dir"]), observed)


if __name__ == "__main__":
    unittest.main()
