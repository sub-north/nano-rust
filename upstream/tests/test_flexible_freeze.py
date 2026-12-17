# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The freeze of a controller job (implementation plan S6; controller-tools-design.md 6).

- freeze.order leaves out of a controller job's order the step its leaf test policy turns off:
  design_leaf_tests without check_validation or with its design false. It stays callable (not_run) and
  no step waits for it; the advice's freeze takes the same order. A fixed job's order has every step.
  No job has a step that writes test facts, and a baseline waits for the worktrees alone.
- design_leaf_tests(leaves) designs only for the named leaves among its targets and may be called again
  before the seal; each call designs only for what is still open, a call with no target returns
  not_run with the reason, and designed-tests.json keeps every call's record. A design captures nothing:
  one that committed files owes a capture, the step after it (tests/test_design_then_capture.py).
- No design is refused for the time the job has left (the freeze reserve refused a controller's second
  design; nothing designs a second time by its own choice any more)."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
import test_leaf_test_design as design
import test_next_loop as loop
import test_regressions_freeze as frozen
from nanolize import execution, leaf_test_design, run_dashboard
from nanolize.job_tools import freeze, invoke, ledger, lookup, read_state
from nanolize.leaf_test_validity import validate_policy
from nanolize.strategies import advice, controller

CONTROLLER = {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller"}}
ON = {"design": True}
# The scripted designer's answer for leaf extra that passes with extra knocked out: refused, so extra keeps no valid test.
WEAK = "import extra\n\n\ndef test_export():\n    assert extra\n"


def done(*names):
    return [tools.op(name) for name in names]


class OrderTests(unittest.TestCase):
    def test_a_controller_jobs_order_leaves_out_the_step_its_leaf_test_policy_turns_off(self):
        self.assertEqual(freeze.order(CONTROLLER), ("create_workspace", "capture_baseline", "seal_contract"))
        self.assertEqual(freeze.order({**CONTROLLER, "check_validation": {"design": False}}),
                         ("create_workspace", "capture_baseline", "seal_contract"))
        self.assertEqual(freeze.order({**CONTROLLER, "check_validation": ON}), freeze.NEXT_ORDER)
        # A fixed job keeps plugin's order, whatever its policy.
        for config in ({"job_dir": "/nonexistent"}, {"job_dir": "/nonexistent", "check_validation": {"design": False}}):
            self.assertEqual(freeze.order(config), freeze.SHARED_ORDER)

    def test_no_freeze_has_a_step_that_writes_test_facts(self):
        # The step, its tool and the policy's switch for it are gone: an author reads the original's source.
        self.assertEqual(freeze.NEXT_ORDER, ("create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"))
        self.assertEqual(freeze.SHARED_ORDER, ("create_workspace", "prepare_environment", "capture_baseline",
                                               "design_leaf_tests", "seal_contract"))
        self.assertIsNone(lookup("write_test_facts"))
        self.assertEqual(freeze.SWITCHED, {"design_leaf_tests": "design"})
        self.assertNotIn("facts", freeze.policy_summary({**CONTROLLER, "check_validation": validate_policy({})}))
        with self.assertRaisesRegex(ValueError, "check_validation.facts no longer exists: no step writes test facts"):
            validate_policy({"facts": False})
        self.assertNotIn("facts", validate_policy({}))

    def test_a_step_left_out_is_callable_where_its_order_had_it_and_waited_for_by_none(self):
        state = tools.state(config=CONTROLLER)
        requires = {name: lookup(name).requires for name in freeze.NEXT_ORDER}
        self.assertEqual(requires["capture_baseline"](state), "Run create_workspace first")
        state = tools.state(ops=done("create_workspace"), config=CONTROLLER)
        self.assertIsNone(requires["capture_baseline"](state))  # a baseline waits for the worktrees alone
        self.assertEqual(requires["design_leaf_tests"](state), "Run capture_baseline first")
        self.assertEqual(requires["seal_contract"](state), "Run capture_baseline first")
        state = tools.state(ops=done("create_workspace", "capture_baseline"), config=CONTROLLER)
        self.assertIsNone(requires["seal_contract"](state))  # the design is left out of this job's order
        self.assertIsNone(requires["design_leaf_tests"](state))  # and returns not_run when called
        # A fixed job still waits for each step, and designs once.
        fixed = {"job_dir": "/nonexistent", "job_id": "a" * 32}
        state = tools.state(ops=done("create_workspace"), config=fixed)
        self.assertEqual(requires["capture_baseline"](state), "Run prepare_environment first")
        state = tools.state(ops=done(*freeze.SHARED_ORDER[:3]), config=fixed)
        self.assertEqual(requires["seal_contract"](state), "Run design_leaf_tests first")
        state = tools.state(ops=done(*freeze.SHARED_ORDER[:4]), config=fixed)
        self.assertEqual(requires["design_leaf_tests"](state), "design_leaf_tests already ran for this job")
        # After the first checkpoint no freeze step runs again.
        sealed = tools.state("frozen", ops=done(*freeze.NEXT_ORDER), config=CONTROLLER)
        for name in ("create_workspace", "design_leaf_tests", "seal_contract"):
            self.assertEqual(requires[name](sealed), "The job's contract is already frozen")

    def test_the_advice_freezes_in_the_same_order(self):
        def taken(config, count):
            steps = []
            for _ in range(count):
                steps.append(advice.step(tools.state(ops=done(*steps), config=config)).tool)
            return steps
        self.assertEqual(taken(CONTROLLER, 3), ["create_workspace", "capture_baseline", "seal_contract"])
        self.assertEqual(taken({**CONTROLLER, "check_validation": ON}, 4),
                         ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"])
        fixed = {"job_dir": "/nonexistent", "job_id": "a" * 32}  # the fixed pipeline's, as before
        self.assertEqual(taken(fixed, len(freeze.SHARED_ORDER)), list(freeze.SHARED_ORDER))

    def test_a_policy_that_still_names_the_freeze_reserve_starts_a_job_without_it(self):
        # The setting bounded a controller's second test design by the time left. No design is refused for
        # that any more, so the setting is gone; a policy file written for an earlier build is not refused.
        runner = {"runner_argv": [sys.executable, "-c", "pass"]}
        self.assertNotIn("freeze_reserve", controller.normalize_policy(runner))
        for value in (0.25, 1, "half", None):
            self.assertEqual(controller.normalize_policy({**runner, "freeze_reserve": value}),
                             controller.normalize_policy(runner))
        with self.assertRaisesRegex(ValueError, "Unknown controller_policy settings: freeze_share"):
            controller.normalize_policy({**runner, "freeze_share": 0.5})
        self.assertFalse({"RESERVE", "reserve", "freeze_seconds"} & set(vars(freeze)))


class PlaceTests(unittest.TestCase):
    def test_each_design_call_has_a_directory_of_its_own_and_names_its_checks_apart(self):
        with tempfile.TemporaryDirectory() as name:
            job_dir, job_id = Path(name), "0123456789abcdef" * 2
            self.assertEqual(execution._design_place(job_dir, job_id), (job_dir / "design", job_id))
            (job_dir / "design").mkdir()  # a first call started (also one that stopped without a record)
            second = execution._design_place(job_dir, job_id)
            self.assertEqual(second, (job_dir / "design" / "call-2", "0123n2"))
            second[0].mkdir()
            self.assertEqual(execution._design_place(job_dir, job_id), (job_dir / "design" / "call-3", "0123n3"))
            self.assertNotEqual(second[1][:6], job_id[:6])


class DesignCallTests(frozen.DesignJob):
    """A controller job whose leaf extra has no valid test (test_regressions_freeze's), designed again and again."""

    def designer(self, test):
        """The scripted designer answers with ``test`` for leaf extra from the next session on."""
        (self.base / "facts.py").write_text(design.RUNNER.replace(repr(design.JOB_TEST), repr(test)))

    def baselines(self, config):
        return [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"]

    def test_a_design_names_its_leaves_and_designs_again_only_for_what_is_still_open(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        captured = self.baselines(config)
        refused = invoke(config, "design_leaf_tests", {"leaves": ["nowhere"]})
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("Not a selected leaf of this job: nowhere", refused["reason"])
        # core has its valid tests and nothing to migrate: no target, nothing designed or captured; the result says
        # why core was no target (decision 68), and what a call that names leaves left for a later one (I-10).
        self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["core"]}),
                         {"outcome": "not_run", "reason": "no_target", "plan_changed": False,
                          "not_targeted": {"has_valid_test": ["core"]}, "left": {"leaves_without_valid_test": ["extra"]}})
        self.assertFalse((directory / "designed-tests.json").exists())
        self.assertFalse((directory / "design").exists())
        self.assertEqual(self.baselines(config), captured)
        # A first design whose test is refused: extra stays without a valid test.
        self.designer(WEAK)
        first = invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((first["outcome"], first["plan_changed"]), ("done", False))
        record = self.designed(directory)
        self.assertEqual((record["leaves"], record["accepted"], "calls" in record), (["extra"], [], False))
        self.assertTrue(record["rejected"])
        self.assertEqual(self.baselines(config), captured)
        # Again: extra is still open, so it is designed again, in a directory of its own, and its test kept.
        self.designer(design.JOB_TEST)
        second = invoke(config, "design_leaf_tests")
        self.assertEqual((second["outcome"], second["plan_changed"]), ("done", True))
        self.assertTrue((directory / "design" / "call-2").is_dir())
        record = self.designed(directory)
        self.assertEqual([call["leaves"] for call in record["calls"]], [["extra"], ["extra"]])
        self.assertEqual(record["calls"][0]["rejected"], record["rejected"][:len(record["calls"][0]["rejected"])])
        accepted = record["calls"][1]["accepted"]
        self.assertEqual((record["accepted"], len(accepted)), (accepted, 1))
        self.assertEqual(accepted[0]["check"], "contract-extra-" + config["job_id"][:4] + "n2-1")
        # The design that accepted a test owes a capture, which is the step after it (before: it captured inside).
        self.assertTrue(second["recapture_owed"])
        self.assertEqual(self.baselines(config), captured)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        self.assertEqual(len(self.baselines(config)), len(captured) + 1)
        # What the run page reads of the design: both calls'.
        shown = run_dashboard._design_summary(directory / "designed-tests.json")
        self.assertEqual((shown["accepted"], shown["rejected"]), (1, len(record["rejected"])))
        # Nothing is open any more: a call returns not_run, writes nothing and captures nothing. Named, extra is no
        # target now that it has its valid test.
        before = (directory / "designed-tests.json").read_bytes()
        self.assertEqual(invoke(config, "design_leaf_tests")["reason"], "no_target")
        self.assertNotIn("not_targeted", invoke(config, "design_leaf_tests"))  # no leaves named
        self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["extra", "core"]}),
                         {"outcome": "not_run", "reason": "no_target", "plan_changed": False,
                          "not_targeted": {"has_valid_test": ["core", "extra"]}})
        self.assertEqual((directory / "designed-tests.json").read_bytes(), before)
        self.assertEqual(len(self.baselines(config)), len(captured) + 1)
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")
        sealed = json.loads((directory / "checkpoint.json").read_text())["frozen_hashes"]
        self.assertTrue(any(Path(name).name == "designed-tests.json" for name in sealed))
        self.assertEqual(invoke(config, "design_leaf_tests")["reason"], "The job's contract is already frozen")

    def test_a_leaf_that_awaits_a_knockout_is_named_as_no_target_beside_the_ones_designed(self):
        """Decision 68: capture_baseline lists a leaf whose test lacks only a knockout among the leaves without a valid
        test, and design_leaf_tests leaves it alone; named, it is listed with why, never dropped without a word."""
        from nanolize import leaf_coverage
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        with patch.object(leaf_coverage, "awaiting_knockout", return_value=["extra"]):
            alone = invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual(alone, {"outcome": "not_run", "reason": "no_target", "plan_changed": False,
                                 "not_targeted": {"awaiting_knockout": ["extra"]}})  # before: no word of extra
        self.assertFalse((directory / "design").exists())
        # A call that designs for some of the leaves it names lists the others.
        self.designer(design.JOB_TEST)
        mixed = invoke(config, "design_leaf_tests", {"leaves": ["core", "extra"]})
        self.assertEqual((mixed["outcome"], mixed["plan_changed"]), ("done", True))
        self.assertEqual(mixed["not_targeted"], {"has_valid_test": ["core"]})
        self.assertEqual([row["leaf"] for row in mixed["per_leaf"]], ["extra"])

    def test_why_a_named_leaf_is_no_target(self):
        coverage = {"valid": ["a", "b", "c"], "missing": ["d", "e"], "exempted": ["f"],
                    "why_missing": {"d": ["knockout_not_assessed"], "e": ["no_check"], "f": ["no_check"]}}
        found = execution._untargeted({"a", "b", "d", "f", "g"}, coverage, {"scenarios": "designed"}, {"b"}, True)
        self.assertEqual(found, {"has_valid_test": ["a", "b"], "awaiting_knockout": ["d"], "exempted": ["f"],
                                 "not_assessed": ["g"]})
        # With scenario files for leaves that have their valid tests: given once a leaf, and only where one can run.
        self.assertEqual(execution._untargeted({"b"}, coverage, {"scenarios": "all"}, {"b"}, True),
                         {"designed_before": ["b"]})
        self.assertEqual(execution._untargeted({"a", "b"}, coverage, {"scenarios": "all"}, {"b"}, False),
                         {"scenarios_not_offered": ["a"], "designed_before": ["b"]})
        self.assertEqual(execution._untargeted(set(), coverage, {}, set(), True), {})

    def test_a_workers_stop_while_tests_are_designed_ends_the_call(self):
        """Decision 77: the design's step goes on from a failure of its own (not_run: design_stopped) and took any
        RuntimeError for one. A worker's stop is raised wherever its main thread is, its watchdog's a RuntimeError
        (ResourceTrackingFailed), a hold one too: the call returned not_run, the job went on and the stop was
        lost. Now it ends the call, as a JobStopped always did; a failure of its own is as before."""
        from nanolize import leaf_test_design
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        stops = (execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                 execution.JobHeld("The owner held the job"), execution.JobCancelled("The owner stopped it"))
        for stop in stops:
            with self.subTest(stop=type(stop).__name__), \
                    patch.object(leaf_test_design, "design_tests", side_effect=stop), self.assertRaises(type(stop)):
                invoke(config, "design_leaf_tests")
        with patch.object(leaf_test_design, "design_tests", side_effect=RuntimeError("Git commit failed: no space")):
            failed = invoke(config, "design_leaf_tests")
        self.assertEqual((failed["outcome"], failed["reason"]), ("not_run", "design_stopped"))
        # The watchdog's stop says stopped on its line too, as the others do (decision 86; it said error).
        self.assertEqual([op["status"] for op in read_state(config).history if op["tool"] == "design_leaf_tests"],
                         ["stopped", "stopped", "stopped", "ok"])
        self.assertTrue(issubclass(execution.ResourceTrackingFailed, RuntimeError))  # caught where any RuntimeError is

    def test_a_design_after_one_that_ran_designers_is_not_refused_for_the_time_left(self):
        # Before: refused once less than half of the job's time was left (the setting freeze_reserve), which
        # kept a controller from exploring its freeze. No controller acts there any more; a later call is the owner's.
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        spec = lookup("design_leaf_tests")
        self.designer(WEAK)
        self.assertEqual(invoke(config, "design_leaf_tests")["outcome"], "done")
        late = time.time() + config["job_timeout"] * 0.1  # a tenth of the job's time left
        with patch.object(execution, "_deadline", return_value=late):
            self.assertIsNone(spec.requires(read_state(config)))
        # A fixed job still designs once.
        fixed = {"job_dir": "/nonexistent", "job_id": "a" * 32}
        self.assertEqual(spec.requires(tools.state(ops=done(*freeze.SHARED_ORDER[:4]), config=fixed)),
                         "design_leaf_tests already ran for this job")


class ScenarioLeavesTests(unittest.TestCase):
    def test_a_first_call_that_names_leaves_asks_only_them_for_scenario_files(self):
        # Package b's repro of F-1 (W/repros/b_on_a_performance_leaves_scenarios.py): performance acceptance on,
        # the policy's scenarios "all", every leaf with its valid tests, and a first design call for core alone.
        # The performance files are designed for all three leaves, so all three are handed to the design as
        # covered; only core is one that gets scenario files, and only core is in the call's record.
        from nanolize.leaf_test_validity import validate_policy
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        baseline = {"leaf_coverage": {"missing": [], "valid": ["core", "extra", "more"]}}
        seen = {}

        def designed(*arguments, **options):
            seen.update(targets=list(arguments[3]), **{key: options.get(key) for key in ("covered", "measure",
                                                                                      "scenario_leaves")})
            return [], [], [], None
        with tempfile.TemporaryDirectory() as base:
            config = {"check_validation": validate_policy({"budget_seconds": 60, "scenarios": "all",
                                                           "test_template": template}),
                      "runner_argv": ["codex"], "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000,
                      "performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
            with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_validity._lend_built"), \
                    patch("nanolize.leaf_test_design.performance_targets", return_value=(["core", "extra", "more"], {})), \
                    patch("nanolize.leaf_test_design.design_tests", side_effect=designed):
                call = {}
                try:
                    execution._freeze_designed_tests(config, plan, baseline, Path(base), Path(base),
                                                     leaves=["core"], call=call)
                except Exception:  # what follows the design with a stand-in tree is not what is shown here
                    pass
        self.assertEqual((seen["covered"], seen["measure"]), (["core", "extra", "more"], ["core", "extra", "more"]))
        self.assertEqual(seen["scenario_leaves"], ["core"])  # before: no such word, and all three were asked
        self.assertEqual((call.get("record") or {}).get("leaves", ["core"]), ["core"])


class BuiltCapabilityTests(frozen.DesignJob):
    """A controller job with a capability whose code a preparation recipe builds, from the baseline's record
    of what the recipe left to the design's record of the test that was accepted for it."""

    def test_a_recipe_that_says_what_it_builds_from_gets_the_capability_it_builds_a_valid_test(self):
        # Field report: the code of a capability was a CUDA extension that a recipe builds, and no file designed
        # for it could fail a knockout: no knockout of Python functions reaches such code, and every trial ran
        # with the built product. Here the recipe declares the directory it builds from, a capability alone
        # owns the source there and has no Python function, and the job says of the accepted file which
        # knockout made it fail, at the design, at the seal and in what its delivery would list.
        (self.root / "kernel").mkdir()
        (self.root / "kernel/values.c").write_text("3\n")
        (self.root / ".gitignore").write_text("kernel_built.py\n")  # tracked: the design's own repository reads it too
        self.manifest["capabilities"].append({"id": "kernel", "label": "Kernel", "parent": "app", "paths": ["kernel/values.c"]})
        # The owner's one check of it does not pass on the original: the capability has no valid test.
        self.manifest["checks"].append({"name": "kernel-broken", "capabilities": ["kernel"],
                                        "argv": [sys.executable, "-B", "-c", "raise SystemExit(1)"]})
        build = {"name": "build-kernel", "inputs": ["kernel"], "argv": [
            sys.executable, "-B", "-c", "from pathlib import Path; "
                                        "Path('kernel_built.py').write_text('def triple(value):\\n    return value * 3\\n')"]}
        config, directory = self.design_job(prepare_checks=[build])  # commits the files above with its own
        for name in ("create_workspace", "prepare_environment", "capture_baseline"):
            self.op(config, name)
        first = json.loads((directory / "baseline-result.json").read_text())
        self.assertEqual([(entry["path"], entry["from"]) for entry in first["prepared"]], [("kernel_built.py", ["kernel"])])
        self.assertEqual(first["leaf_coverage"]["missing"], ["extra", "kernel"])
        self.assertEqual(self.op(config, "design_leaf_tests")["outcome"], "done")
        path = "tests/nanolize_contracts/kernel/test_triple.py"
        accepted = {item["capability"]: item for item in self.designed(directory)["accepted"]}
        self.assertEqual((accepted["kernel"]["path"], accepted["kernel"]["knockout"]), (path, "built_product_withheld"))
        self.assertNotIn("knockout", accepted["extra"])  # a knockout of its function made that one fail
        asked = [json.loads(line)["payload"] for line in (self.base / "job.log").read_text().splitlines()]
        self.assertEqual({payload["leaf"]["id"]: payload.get("knockout") for payload in asked if "leaf" in payload},
                         {"extra": None, "kernel": "built_product"})
        self.assertEqual({test["capability"]: test["knockout"] for payload in asked for test in payload.get("tests", [])},
                         {"extra": "failed", "kernel": "built_product_withheld"})

        def said(code=None):
            events = json.loads((directory / "public.json").read_text())["events"]
            return [event["message"] for event in events if code is None or code in (event.get("codes") or [])]
        self.assertIn("1 of the accepted tests failed only without what the original's preparation built", " ".join(said()))
        # The baseline the job captures with the designed files knocks them out the same way, and says so.
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        baseline = json.loads((directory / "baseline-result.json").read_text())
        self.assertEqual(baseline["validity"]["matrix"][accepted["kernel"]["check"]]["kernel"], {
            "outcome": "killed", "kill_kind": "built_product_withheld", "withheld": ["kernel_built.py"]})
        self.assertEqual((baseline["leaf_coverage"]["missing"], baseline["leaf_coverage"]["validated_by_withheld_product"]),
                         ([], ["kernel"]))
        # Review H-1: the capability counts as tested, so nothing else of the job named it. The seal says in an
        # event of its own that its only valid test is one by the weaker knockout.
        self.assertEqual(said("capabilities_validated_by_withheld_product"), [])
        self.op(config, "seal_contract")
        told = said("capabilities_validated_by_withheld_product")
        self.assertEqual(len(told), 1, told)
        self.assertIn("(kernel)", told[0])
        self.assertIn("the delivery lists it under validated_by_withheld_product", told[0])


class LentTreeTests(unittest.TestCase):
    """What the job's baseline recorded of the entries its original's preparation left beside the source
    (baseline_guard._prepared) reaches the design: its tree is lent them, and so are the exports of its trials."""
    RECORDED = [{"path": "generated.py", "kind": "file", "bytes": 12, "sha256": "0" * 64}]

    def test_the_designs_tree_is_lent_what_the_baseline_recorded_and_the_design_is_given_it_for_its_trials(self):
        template = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        plan = {"git_head": "0" * 40, "capabilities": [], "checks": {"retained": [{"name": "suite"}]},
                "manifest": {"knowledge": {}, "checks": [{"name": "suite", "capabilities": ["core"],
                                                          "argv": ["pytest", "tests"]}]}}
        for recorded in (self.RECORDED, None):  # None: a baseline that was captured before there was such a record
            baseline = {"leaf_coverage": {"missing": [], "valid": ["core"]},
                        **({"prepared": recorded} if recorded else {})}
            seen = []

            def designed(*arguments, **options):
                seen.append(options.get("prepared", "not named"))
                return [], [], [], None
            with self.subTest(recorded=recorded), tempfile.TemporaryDirectory() as base:
                config = {"check_validation": validate_policy({"budget_seconds": 60, "scenarios": "all",
                                                               "test_template": template}),
                          "runner_argv": ["codex"], "job_id": "a" * 32, "created_epoch": time.time(),
                          "job_timeout": 36000}
                with patch.object(execution, "_event"), \
                        patch("nanolize.leaf_test_design._private_repository") as made, \
                        patch("nanolize.leaf_test_validity._lend_built") as lent, \
                        patch("nanolize.leaf_test_design.design_tests", side_effect=designed):
                    try:
                        execution._freeze_designed_tests(config, plan, baseline, Path(base), Path(base), call={})
                    except Exception:  # what follows the design with a stand-in tree is not what is shown here
                        pass
                self.assertEqual(lent.call_args.args, (Path(base), made.return_value, recorded))
                self.assertEqual(seen, [recorded or "not named"])  # a design without the record is called as it was

    def test_a_trial_gives_the_record_to_the_capture_whose_knockouts_export_the_tree(self):
        class Seen(Exception):
            pass
        seen, plan = [], {"manifest": {}, "retain_percent": 50, "locked": [], "excluded": []}
        test = {"path": "tests/nanolize_contracts/core/test_read.py", "capability": "core",
                "check": {"name": "contract-core-1"}}

        def captured(*arguments, **options):
            seen.append(options.get("prepared", "not named"))
            raise Seen
        with patch.object(leaf_test_design, "_with_tests", return_value={}), \
                patch.object(leaf_test_design, "_resources", return_value={}), \
                patch.object(leaf_test_design, "_captured", side_effect=captured):
            for recorded in (self.RECORDED, None):
                with self.assertRaises(Seen):
                    leaf_test_design._trial(Path("."), plan, [test], {}, Path("baseline.json"), 1, 0, prepared=recorded)
        self.assertEqual(seen, [self.RECORDED, "not named"])
        with patch.object(leaf_test_design, "plan_capabilities", return_value={}), \
                patch.object(leaf_test_design.scoped, "capture_capability_baseline", return_value={}) as kernel:
            leaf_test_design._captured(Path("."), {}, {}, Path("baseline.json"), time.time() + 60,
                                       prepared=self.RECORDED)
        self.assertEqual(kernel.call_args.kwargs["_prepared"], self.RECORDED)


class DesignLeftTests(unittest.TestCase):
    def test_scenario_leaves_are_left_only_where_a_command_can_run_a_scenario_file(self):
        # With the policy's scenarios "all" a leaf that has its valid tests gets a designer for scenario files.
        # Where the command for one test file starts no Python interpreter, a design call gives it none
        # (scenarios_not_offered) and writes no record of it, so it stayed "left" until the seal: a target
        # the controller was told of and no call could serve.
        targets = {"missing": [], "covered": ["core"], "migrate": {}, "given": set()}
        config = {"check_validation": {"design": True, "scenarios": "all"}}

        def left(template):
            with patch.object(execution, "design_targets", return_value=targets), \
                    patch.object(execution, "_test_template", return_value=template):
                return freeze.design_left(config, Path("."), {}, {})
        python = {"argv": [sys.executable, "-B", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        self.assertEqual(left(python), {"scenario_leaves": ["core"]})
        self.assertEqual(left({"argv": ["pytest", "{test_file}", "--junitxml={junit_path}"]}), {})  # before: core
        self.assertEqual(left(None), {})


class NarrowedDesignTests(frozen.DesignJob):
    """I-10 (a tqdm run of 2026-11-17): the advice said design_leaf_tests, the controller named the one leaf the
    baseline listed without a valid test, and the next advice was seal_contract: a design call counted as the
    step whatever it named, and nothing the controller was given named the leaves with original tests to
    migrate. 23 original tests of four leaves were given to no designer, a gap no tool closes after the seal."""

    OLD = "tests/test_structure.py"

    def repository(self, test=design.JOB_TEST):
        # An original test of leaf core that the conversion marked for migration, beside leaf extra without a valid test.
        (self.root / self.OLD).write_text("import core\n\n\ndef test_shape():\n    assert core._cache == {}\n")
        super().repository(test)
        self.manifest["original_checks"] = [{
            "name": "structure tests", "files": [self.OLD], "left_out": "private_structure", "names": ["core._cache"],
            "check": {"name": "structure tests", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
                      "argv": [sys.executable, "-B", "bin/pytest", self.OLD]},
            "tests": [{"id": self.OLD + "::test_shape", "coupled": True, "disposition": "migrate",
                       "reason": "The test reads the private attribute core._cache.", "names": ["core._cache"],
                       "capabilities": ["core"]}]}]

    def test_a_call_that_names_leaves_says_what_it_left_and_the_advice_designs_for_it_before_the_seal(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:1]:
            self.op(config, name)
        left = {"original_tests_to_migrate": {"tests": 1, "leaves": {"core": 1}}}
        # What the controller decides the rest of the freeze from names the tests to migrate too.
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["leaves_without_valid_test"], captured["original_tests_to_migrate"]),
                         (["extra"], left["original_tests_to_migrate"]))
        state = read_state(config)
        self.assertEqual(controller._context(state, advice.step(state), 1, 600, None)["design_left"],
                         {"leaves_without_valid_test": ["extra"], **left})
        first = invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.assertEqual((first["outcome"], first["plan_changed"]), ("done", True))
        # The call says what its leaves left for a later one, and so does every round's context until the seal.
        self.assertEqual(first["left"], left)
        state = read_state(config)
        self.assertEqual(controller._context(state, advice.step(state), 1, 600, None)["design_left"], left)
        # The design committed a file, so the job owes a capture; the mainline first designs for what the call
        # left, so that both designs pay one capture (before: the capture came between them; earlier: the seal).
        self.assertTrue(first["recapture_owed"])
        step = advice.step(state)
        self.assertEqual((step.tool, step.params), ("design_leaf_tests", {"leaves": ["core"]}))
        second = invoke(config, "design_leaf_tests", {"leaves": ["core"]})
        self.assertEqual(second["outcome"], "done")
        self.assertNotIn("left", second)
        self.assertEqual(self.designed(directory)["leaves"], ["core", "extra"])
        # Every target was given a designer once: the seal is next (after the capture a second commit owes),
        # though core's test is still unverified.
        state = read_state(config)
        if second["recapture_owed"]:
            self.assertEqual(advice.step(state).tool, "capture_baseline")
            self.op(config, "capture_baseline")
            state = read_state(config)
        self.assertEqual(advice.step(state).tool, "seal_contract")
        self.assertNotIn("design_left", controller._context(state, advice.step(state), 1, 600, None))
        self.assertEqual(self.op(config, "seal_contract")["outcome"], "done")

    def test_the_advice_seals_where_no_design_can_run_for_what_is_left(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["extra"]})["outcome"], "done")
        # A design that could not run (no runner, a stopped design) is not advised again: it would be advised for ever.
        with patch.object(execution, "_leaf_runner", return_value=None):
            self.assertEqual(invoke(config, "design_leaf_tests", {"leaves": ["core"]})["reason"], "no_runner")
        self.assertEqual(advice.step(read_state(config)).tool, "capture_baseline")  # what the first design owes
        self.op(config, "capture_baseline")
        self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")

    def test_the_advice_seals_where_a_design_is_refused(self):
        config, directory = self.design_job()
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        invoke(config, "design_leaf_tests", {"leaves": ["extra"]})
        self.op(config, "capture_baseline")  # the capture that design owes
        self.assertEqual(advice.step(read_state(config)).tool, "design_leaf_tests")
        # A design that would be refused (freeze._designable) is not advised: the seal is.
        with patch.object(freeze, "_designable", return_value="design_leaf_tests already ran for this job"):
            self.assertEqual(advice.step(read_state(config)).tool, "seal_contract")


class ContextTests(loop.Loop, unittest.TestCase):
    def test_the_context_counts_down_no_time_of_the_freeze(self):
        result = self.drive(loop.follow, max_attempts=1)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # The fixture has no leaf test policy: the mainline freezes in three steps (before: five).
        steps = [context["advice"]["step"]["tool"] for context in self.contexts]
        self.assertEqual(steps[:4], ["create_workspace", "capture_baseline", "seal_contract", "run_agent"])
        # Before: until the seal the budget said how long a later test design would still be allowed.
        self.assertFalse(any("freeze_seconds_left" in context["budget"] for context in self.contexts))


class Died(BaseException):
    """A worker that dies in the middle of a step."""


class SettleTests(loop.Loop, unittest.TestCase):
    """Whole controller jobs (the layout real runs have) that settle what they cannot verify here, through
    the strategy's own loop and under the rule that no round is held before the first comparison."""
    ROUNDS_FROM_START = False
    POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False}
    INSTALLATION = [
        {"name": "install-local-module", "argv": ["{python}", "-I", "-c",
         "import shutil,sysconfig; from pathlib import Path; "
         "shutil.copy2(Path('{repo}')/'core.py', Path(sysconfig.get_path('purelib'))/'core.py')"]},
        {"name": "exercise-installed-module", "argv": ["{python}", "-I", "-c",
         "import core,sys; from pathlib import Path; assert Path(core.__file__).is_relative_to(Path(sys.prefix)); "
         "assert core.read({'x':False},'x',9) is False"],
         "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["{environment}"]}}]

    def selection(self, controller, percent=50):
        return {**loop.Loop.selection(self, controller, percent), "excluded": []}

    def check(self, name, capabilities, body, **more):
        self.manifest = {**self.manifest, "checks": [*self.manifest["checks"], {
            "name": name, "capabilities": capabilities, "argv": [sys.executable, "-B", "-c", body], **more}]}

    def whole(self, answer=loop.follow, policy="drop", also=None, mode=None):
        """A whole job whose author writes core as the original has it (and the files ``also``), under
        ``policy`` (drop unless given, which most of these tests are about; None: a manifest that states no
        policy, which is keep). ``mode``: the owner's parallel mode, in the job's own controller policy."""
        if policy:
            self.manifest = {**self.manifest, "untested_capabilities": policy}
        self.runner.write_text("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
                               "(root / 'core.py').write_text(" + repr(loop.GOOD) + ")\n" + "".join(
                                   f"(root / {name!r}).write_text({text!r})\n" for name, text in (also or {}).items()))
        return self.drive(answer, check_validation=dict(self.POLICY), max_attempts=3,
                          installation_checks=self.INSTALLATION, **({"policy": {"parallel": mode}} if mode else {}))

    def steps(self):
        return [(entry["tool"], (entry.get("params") or {}).get("force")) for entry in self.ops() if entry["status"] == "ok"]

    def said(self, result, code):
        return [event["message"] for event in result["events"] if event.get("codes") == [code]]

    def test_with_no_policy_written_a_whole_job_keeps_what_it_cannot_verify_as_under_keep(self):
        # A manifest that states no policy: keep is the default (drop was before). extra, whose own check is no
        # valid test of it, is kept as the original's before the seal, nothing leaves the edition, and the
        # delivery has no gap.
        self.check("extra-own", ["extra"], "import extra")
        result = self.whole(policy=None)
        self.assertNotIn("untested_capabilities", self.manifest)
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])
        self.assertEqual(result["result"]["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"no_valid_test": ["extra"]},
            "carried_in_freeze": ["extra"]})
        self.assertNotIn("dropped_capabilities", result["result"])
        self.assertEqual(len(self.said(result, "untested_capabilities_carried_in_freeze")), 1)
        self.assertEqual((self.job_dir / "worktree" / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    # What a host writes with nothing typed for a capability whose checks need hardware this machine has not
    # (the skill's step 11, keep): its files under carry, the declaration, and its checks taken out.
    HOST_KEEPS = {"carry": ["extra.py"], "carried_capabilities": [
        {"capability": "extra", "reason": "needs_gpu", "note": "no GPU on this machine"}]}

    def test_a_capability_its_host_keeps_without_a_check_stops_the_job_unless_it_is_exempted(self):
        # extra is carried by its host and has no check left. A capability its host declared carried is not what
        # the job settles or exempts by itself, so the plan is not ready for the leaf, the baseline is no usable
        # oracle, and the job stops where no agent answers. Named under coverage_exemptions, as the step tells
        # the host, the same job delivers. (While drop was the default a host left such a capability out.)
        for exempted in (False, True):
            with self.subTest(exempted=exempted):
                if exempted:
                    self.setUp()
                    self.POLICY = {**self.POLICY, "coverage_exemptions": [
                        {"capability": "extra", "reason": "its checks need a GPU that cannot be had"}]}
                self.manifest = {**self.manifest, **self.HOST_KEEPS}
                if not exempted:
                    with self.assertRaisesRegex(execution.ControllerUnanswered,
                                                "Strict execution has no frozen usable behavior contract"):
                        self.whole(lambda context: None, policy=None)
                    readiness = json.loads((self.job_dir / "execution-readiness.json").read_text())
                    self.assertEqual((readiness["status"], [(issue["code"], issue.get("capabilities"))
                                                            for issue in readiness["issues"]]),
                                     ("blocked", [("selected_leaf_checks_missing", ["extra"])]))
                    self.assertNotIn(("settle_untested", None), self.steps())  # nothing of it is the job's to settle
                    continue
                result = self.whole(lambda context: None, policy=None)
                self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
                self.assertEqual(json.loads((self.job_dir / "execution-readiness.json").read_text())["status"], "ready")
                settled = result["result"]["untested_capabilities"]
                self.assertEqual((settled["policy"], settled["carried"], settled["exempted"]), ("keep", ["extra"], ["extra"]))
                self.assertEqual((self.job_dir / "worktree" / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    def test_a_check_of_two_capabilities_under_the_policy_drop(self):
        # Before: the job's own drop of extra left the check "both" with a capability on each side. The
        # capture after it had "no frozen usable behavior contract", the seal said the baseline unusable, and an
        # unattended job ended ControllerUnanswered at a stop only an agent may override. With keep the same
        # manifest ended succeeded. Now extra is kept, since a check that stays needs it, with any agent.
        self.check("both", ["core", "extra"], "import core, extra; print(core.read({'x': 1}, 'x', 9))",
                   compare="output", runtime={"python": True, "modules": ["core"]})
        for title, answer in (("the agent follows the advice", loop.follow), ("no agent answers", lambda context: None)):
            with self.subTest(title):
                if title != "the agent follows the advice":
                    self.setUp()
                    self.check("both", ["core", "extra"], "import core, extra; print(core.read({'x': 1}, 'x', 9))",
                               compare="output", runtime={"python": True, "modules": ["core"]})
                result = self.whole(answer)
                # succeeded: a delivery with a gap ends completed_with_gaps
                self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
                settled = result["result"]["untested_capabilities"]
                self.assertEqual((settled["carried"], settled["needed_by_kept"], settled.get("dropped")),
                                 (["extra"], ["extra"], None))
                steps = self.steps()
                self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                                 [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])
                self.assertEqual(json.loads((self.job_dir / "execution-readiness.json").read_text())["status"], "ready")

    def test_a_settle_that_keeps_every_capability_owes_no_run_of_the_checks_where_the_freeze_runs_wider(self):
        # The same job (extra is kept, since a check that stays needs it). Before, and in every job that does not
        # widen: the capture the settle owed ran every check and knockout again, though nothing a check reads had
        # changed. A job in parallel mode that widens binds what the capture before the settle observed to the plan
        # the settle made, and ends as the other one ends.
        self.check("both", ["core", "extra"], "import core, extra; print(core.read({'x': 1}, 'x', 9))",
                   compare="output", runtime={"python": True, "modules": ["core"]})
        result = self.whole(mode={"enabled": True})  # a job in the mode by its own configuration: nothing is patched
        self.assertTrue(execution._freeze_wide(self.config))
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        settled = result["result"]["untested_capabilities"]
        self.assertEqual((settled["carried"], settled["needed_by_kept"], settled.get("dropped")), (["extra"], ["extra"], None))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", None), ("seal_contract", None)])
        captures = [entry["result"] for entry in self.ops() if entry["tool"] == "capture_baseline" and entry["status"] == "ok"]
        self.assertGreater(captures[0]["executed_checks"], 0)
        self.assertEqual((captures[-1].get("rebound"), captures[-1]["reused"], captures[-1]["executed_checks"]), (True, True, 0))
        self.assertNotEqual(captures[-1]["artifact"], captures[0]["artifact"])  # a record of its own
        # The record the seal froze is the settled plan's, says where its observation is from, and holds the
        # checks' results and the knockouts as the capture before the settle observed them.
        from nanolize import capability_verification as scoped
        from nanolize import verification
        record, plan = (json.loads((self.job_dir / name).read_text()) for name in ("baseline-result.json", "plan.json"))
        self.assertEqual(record["plan_sha256"], scoped.plan_digest(plan))
        self.assertTrue(record["rebound_from"])
        sealed = verification.read_sealed(Path(record["original_baseline_path"]))
        self.assertEqual((sealed["capability_plan_sha256"], sealed["code_size"]), (scoped.plan_digest(plan), plan["size_measurement"]))
        # (The journal's result of a capture holds no checks: the first capture's own sealed record does.)
        wrappers = sorted((self.job_dir / "baselines").glob("*.json"), key=lambda path: path.stat().st_mtime)
        first = verification.read_sealed(Path(verification.read_sealed(wrappers[0], "Capability baseline")["original_baseline"]["path"]))
        self.assertNotEqual(first["baseline_id"], sealed["baseline_id"])
        self.assertEqual(first["capability_plan_sha256"] == sealed["capability_plan_sha256"], False)
        self.assertEqual((sealed["results"], sealed["validity"]["matrix"], record["checks"]),
                         (first["results"], first["validity"]["matrix"], first["results"]))
        self.assertTrue(any(pair.get("outcome") == "killed" for row in sealed["validity"]["matrix"].values() for pair in row.values()))
        self.assertEqual(json.loads((self.job_dir / "execution-readiness.json").read_text())["status"], "ready")

    def test_a_settle_that_leaves_a_capability_out_is_captured_again_also_where_the_freeze_runs_wider(self):
        # extra has a check of its own that is no valid test of it, and nothing that stays needs it: left out.
        self.check("extra-own", ["extra"], "import extra")
        result = self.whole(mode={"enabled": True})
        self.assertTrue(execution._freeze_wide(self.config))
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        self.assertEqual(result["result"]["untested_capabilities"]["dropped"], ["extra"])
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])

    def test_what_a_check_that_stays_fails_without_is_kept_before_the_seal(self):
        # core's only test needs extra in a way the settle does not see (here: it is made to see nothing of what
        # the checks need). Before: extra was left out, the capture after it said that the test fails on the
        # original once extra is taken out, and the job sealed all the same: the one capability it rewrote was
        # judged by nothing (completed_with_gaps, four gaps). Now the capture keeps what that check misses.
        (self.root / "tests" / "test_core.py").write_text(
            "from core import read\nfrom extra import export\nfor value in [0,False,'',None,5]:\n"
            "    assert read({'x':value},'x',9)==value\nassert export(read({},'x',9))=='9'\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "The test of core imports extra")
        self.original_head = self.git("rev-parse", "HEAD")
        self.check("extra-own", ["extra"], "import extra")
        from nanolize import untested
        with patch.object(untested, "check_needs", return_value=[]):
            result = self.whole()
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:4], [
            ("settle_untested", None), ("capture_baseline", True), ("capture_baseline", True), ("seal_contract", None)])
        first = next(entry for entry in self.ops() if entry["tool"] == "settle_untested")["result"]
        self.assertEqual((first["dropped"], first["carried"]), (["extra"], []))
        kept = [entry["result"] for entry in self.ops() if entry["tool"] == "capture_baseline"
                and (entry.get("result") or {}).get("kept_for_checks")]
        self.assertEqual([(found["kept_for_checks"], found["recapture_owed"]) for found in kept], [(["extra"], True)])
        said = self.said(result, "untested_capabilities_kept_for_checks")
        self.assertEqual(len(said), 1, said)
        self.assertTrue(said[0].startswith("1 retained check fails on the original without what the job had left out "
                                           "for want of verification: extra is kept as the original's code instead"), said)
        record = json.loads((self.job_dir / untested.RECORD).read_text())
        self.assertEqual((record["dropped"], record["kept_for_checks"], [
            (entry["capability"], entry["reason"], entry["cause"], entry["files"]) for entry in record["carried"]]),
            ([], ["extra"], [("extra", "needed_by_kept", "no_valid_test", ["extra.py"])]))
        settled = result["result"]["untested_capabilities"]
        self.assertEqual((settled["carried"], settled["needed_by_kept"], settled.get("dropped")), (["extra"], ["extra"], None))
        # The plan removes no source now: the findings of the plan the job no longer has are in no record.
        from nanolize import scope_baseline
        self.assertIsNone(scope_baseline.load(self.job_dir))
        self.assertEqual(result["result"]["verification_status"], "checks_passed")

    SHARED = "def norm(key):\n    return key\n"

    def shares(self):
        """The fixture with one file that core and extra both own, and a test of core that needs extra in a
        way the settle is made not to see (the callers patch untested.check_needs)."""
        (self.root / "shared.py").write_text(self.SHARED)
        (self.root / "tests" / "test_core.py").write_text(
            "from core import read\nfrom extra import export\nfor value in [0,False,'',None,5]:\n"
            "    assert read({'x':value},'x',9)==value\nassert export(read({},'x',9))=='9'\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A shared file, and the test of core imports extra")
        self.original_head = self.git("rev-parse", "HEAD")
        nodes = [dict(node) for node in self.manifest["capabilities"]]
        next(node for node in nodes if node["id"] == "core")["paths"] = ["core.py", "shared.py"]
        next(node for node in nodes if node["id"] == "extra")["paths"] = ["extra.py", "shared.py"]
        self.manifest = {**self.manifest, "capabilities": nodes}
        self.check("extra-own", ["extra"], "import extra")

    def test_what_the_capture_keeps_of_a_capability_that_shares_a_file_with_written_code_is_planned_again(self):
        # Before: the capture kept extra (a check that stays fails without it) with the one file it alone owns
        # and declared it carried; the manifest's validation refused a declared capability with a file that is
        # not carried (shared.py, which core's author writes), and the record stayed: this capture, and every
        # plan of the job after it, raised ValueError. The job could neither go on nor be resumed.
        self.shares()
        from nanolize import untested
        with patch.object(untested, "check_needs", return_value=[]):
            result = self.whole(also={"shared.py": self.SHARED})
        self.assertNotIn(result["status"], ("failed", "paused"), (result.get("error"), result["events"][-3:]))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:4], [
            ("settle_untested", None), ("capture_baseline", True), ("capture_baseline", True), ("seal_contract", None)])
        record = json.loads((self.job_dir / untested.RECORD).read_text())
        self.assertEqual((record["dropped"], record["carried"]), ([], [{
            "capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test", "group": "no_valid_test",
            "files": ["extra.py"], "shared": ["shared.py"]}]))
        plan = json.loads((self.job_dir / "plan.json").read_text())
        self.assertEqual((plan["manifest"]["carry"], plan["manifest"].get("carried_capabilities") or [],
                          "extra" in plan["selection"]["kept"]), (["extra.py"], [], True))  # kept in part: not declared
        # The candidate holds extra.py as the original's and the shared file as core's author wrote it, and
        # core's test, which needs both, passes on it.
        self.assertEqual((self.job_dir / "worktree" / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        self.assertEqual(result["result"]["verification_status"], "checks_passed")
        # The result says what the job kept at its freeze, also here, where the last capture leaves nothing
        # without a valid test (with extra.py kept, extra's own check is one): before, it said nothing of it.
        self.assertEqual(result["result"]["untested_capabilities"], {
            "policy": "drop", "carried": [], "rewritten": [], "carried_in_freeze": ["extra"], "needed_by_kept": ["extra"]})
        self.assertEqual(result["status"], "succeeded")

    def test_a_plan_that_cannot_be_made_with_what_the_capture_would_keep_leaves_the_record_as_the_settle_made_it(self):
        # Whatever makes the plan with the kept capability fail, the record of the settle stands again: it is
        # part of every plan the job makes, and one the planner refuses would stop the job for good. The job
        # goes on with what it left out, and says so.
        self.shares()
        from nanolize import untested
        declared = lambda record, names, plan: {**record, "dropped": [], "carried": [{  # as before the fix: no ``shared``
            "capability": "extra", "reason": "needed_by_kept", "cause": "no_valid_test", "group": "no_valid_test",
            "files": ["extra.py"]}]}
        with patch.object(untested, "check_needs", return_value=[]), patch.object(untested, "keep_for_checks", declared):
            result = self.whole(also={"shared.py": self.SHARED})
        self.assertNotIn(result["status"], ("failed", "paused"), (result.get("error"), result["events"][-3:]))
        said = self.said(result, "untested_capabilities_not_kept_for_checks")
        self.assertEqual(len(said), 1, said)
        self.assertIn("the plan that keeps it could not be made (ValueError)", said[0])
        record = json.loads((self.job_dir / untested.RECORD).read_text())
        self.assertEqual(([entry["capability"] for entry in record["dropped"]], record["carried"]), (["extra"], []))
        self.assertEqual(result["result"]["untested_capabilities"]["dropped"], ["extra"])
        self.assertEqual(result["status"], "completed_with_gaps")  # core's only test fails for the scope: said, as before

    def test_a_settle_that_stopped_after_it_saved_the_plan_is_taken_again_and_the_job_ends(self):
        # The worker dies after the settle saved its plan and before the step is on the journal (the same window
        # an owner's cancellation reaches: the first event after the plan is saved raises it). Before, with
        # keep, the resumed job found a capture owed and took a plain one; nothing a check reads had changed, so
        # the reuse guard handed back the baseline of the plan before, and the capture was owed again, forever.
        self.check("extra-own", ["extra"], "import extra")
        from nanolize import untested
        real, died = freeze._say_settled, []

        def dies(job_dir, record, **more):  # (as the step calls it: with what kind of job says the events)
            if not died:
                died.append(record)
                raise Died()
            return real(job_dir, record, **more)
        with patch.object(freeze, "_say_settled", dies):
            with self.assertRaises(Died):
                self.whole(policy="keep")
            self.assertEqual(json.loads((self.job_dir / "plan.json").read_text())["manifest"]["carry"], ["extra.py"])
            state = read_state(self.config)
            self.assertFalse(freeze._settled(state))
            self.assertTrue(freeze.settle_unfinished(state))
            self.assertEqual(advice.step(state).tool, "settle_untested")  # before: capture_baseline, with no force
            with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow)), \
                    patch.object(untested, "decide", side_effect=AssertionError("decided anew")):
                execution._pipeline(self.config)
        result = self.owner.status(self.job["job_id"])
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)]
                         + steps[steps.index(("seal_contract", None)) + 1:])
        self.assertEqual(steps.count(("settle_untested", None)), 1)
        self.assertEqual(result["result"]["untested_capabilities"]["carried_in_freeze"], ["extra"])
        # The seal lists no cap for the kept capability. Before: behavior_obligations_incomplete, no_valid_test,
        # extra ("a gap no tool of the job can close"), in every round's context and on the run page, while
        # the delivery of the same job had no gap.
        self.assertEqual(self.sealed()["caps"], [])

    def sealed(self):
        return next(entry for entry in self.ops() if entry["tool"] == "seal_contract" and entry["status"] == "ok")["result"]

    def test_the_capture_a_settle_owes_is_not_the_one_retry_of_an_unsafe_baseline(self):
        # The mainline captures an unsafe baseline again once (force) before it stops the job for its owner, and
        # knows that retry by the force of the newest capture. Before: the capture a settle owes, which is
        # forced for another reason, was taken for it, so an unsafe one stopped the job without its retry.
        from types import SimpleNamespace

        def forced(*steps):
            return advice._forced(SimpleNamespace(ops=tuple(
                {"tool": tool, "status": "ok", "params": {"force": True} if force else {}} for tool, force in steps)))
        capture, settle = "capture_baseline", "settle_untested"
        self.assertFalse(forced((capture, False)))
        self.assertTrue(forced((capture, False), (capture, True)))                     # the retry was taken
        self.assertFalse(forced((capture, False), (settle, False), (capture, True)))   # the settle's capture: none yet
        self.assertTrue(forced((capture, False), (settle, False), (capture, True), (capture, True)))  # now it was
        self.assertFalse(forced())

    def test_a_leaf_without_a_check_that_the_job_keeps_leaves_the_seal_a_usable_baseline(self):
        # extra has no check at all, as code has that no check of this machine can enter (in the run that showed
        # this: a file compiled only for another architecture). The reviewed plan is not ready for it
        # (selected_leaf_checks_missing), which a controller job observes, and its first baseline is no usable
        # oracle for that alone. Before: the job kept extra as the original's at the end of its freeze, and the
        # audit of the plan it then made still asked a check of extra. So the capture after the settle was no
        # usable oracle either (no_behavior_contract, though every check had passed and the baseline held no
        # issue), the contract was sealed on it with two caps, and an unattended job ended ControllerUnanswered
        # at its first comparison, at a stop only an agent may override.
        result = self.whole(lambda context: None, policy="keep")  # no agent answers
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        steps = self.steps()
        self.assertEqual(steps[steps.index(("settle_untested", None)):][:3],
                         [("settle_untested", None), ("capture_baseline", True), ("seal_contract", None)])
        captures = [entry["result"] for entry in self.ops() if entry["tool"] == "capture_baseline"]
        # The first capture is what it was (an author would still write extra then); the one after the settle is usable.
        self.assertEqual([(found["usable"], found["problems"], found["leaves_without_valid_test"]) for found in captures], [
            (False, ["Strict execution has no frozen usable behavior contract"], ["extra"]), (True, [], ["extra"])])
        self.assertEqual(len(self.said(result, "baseline_unusable")), 1)
        readiness = json.loads((self.job_dir / "execution-readiness.json").read_text())
        self.assertEqual((readiness["status"], readiness["issues"], readiness["coverage"]["exempted_source_leaves"],
                          readiness["coverage"]["uncovered_source_leaves"], readiness["coverage"]["covered_source_leaves"]),
                         ("ready", [], ["extra"], [], ["core"]))  # exempted, never covered
        sealed = self.sealed()
        self.assertEqual((sealed["caps"], sealed.get("baseline"), sealed.get("problems")), ([], None, None))
        self.assertEqual(self.said(result, "contract_sealed"),
                         ["The contract is sealed: 2 verifier-owned files; the verification bundle is exported."])
        # What the job says of extra is what it said: kept, not verified by a valid test.
        self.assertEqual(result["result"]["untested_capabilities"], {
            "policy": "keep", "carried": ["extra"], "rewritten": [], "by_cause": {"no_valid_test": ["extra"]},
            "carried_in_freeze": ["extra"]})
        self.assertEqual(json.loads((self.job_dir / "baseline-result.json").read_text())["leaf_coverage"]["missing"], ["extra"])

    def test_the_seal_lists_no_cap_for_a_check_of_kept_code_that_fails_on_the_original(self):
        # extra's own check fails on the original: the test environment's, so extra is kept whatever the policy.
        # Before: the seal listed behavior_obligations_incomplete, no_criterion, extra.
        self.check("extra-own", ["extra"], "import extra; raise SystemExit(3)")
        result = self.whole()
        self.assertEqual(result["status"], "succeeded", (result.get("error"), result["events"][-3:]))
        self.assertEqual(result["result"]["untested_capabilities"]["by_cause"], {"environment": ["extra"]})
        self.assertEqual(self.sealed()["caps"], [])
        # Where the baseline is no oracle for another reason, the caps name that reason and not the check of
        # kept code. Before: also original_coverage_incomplete, failed_on_original, with extra's check.
        from nanolize.job_tools import acceptance
        plan, baseline = (json.loads((self.job_dir / name).read_text()) for name in ("plan.json", "baseline-result.json"))
        caps = acceptance.seal_caps(self.config, plan, coverage={"outcome": "ready", "issues": []}, baseline=baseline,
                                    problems=["Another check gives no stable output"], original=None)
        self.assertEqual([(cap["gap"], cap["reason"]) for cap in caps], [("original_coverage_incomplete", "baseline_unusable")])
        named, _ = acceptance._baseline_reasons(plan, baseline)
        self.assertEqual((sorted(named), acceptance._of_kept_code(plan) >= set(named["failed_on_original"])),
                         (["failed_on_original"], True))


if __name__ == "__main__":
    unittest.main()
