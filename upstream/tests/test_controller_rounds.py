# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A controller's round limit follows the job's time limit when the owner names none."""
import unittest

from nanolize.strategies import normalize
from nanolize.strategies.controller import default_rounds, normalize_policy


class ControllerRoundsTests(unittest.TestCase):
    def test_rounds_scale_with_the_time_limit_within_their_bounds(self):
        # Before: 100 rounds for every job, so a job given two days was out of rounds after a hundred.
        self.assertEqual([default_rounds(hours * 3600) for hours in (0.5, 2, 4, 5, 6, 12, 24, 48, 168)],
                         [100, 100, 100, 100, 120, 240, 480, 960, 1000])

    def test_the_owners_number_stands_and_other_callers_keep_the_default(self):
        self.assertEqual(normalize_policy({}, job_timeout=48 * 3600)["max_rounds"], 960)
        self.assertEqual(normalize_policy({"max_rounds": 7}, job_timeout=48 * 3600)["max_rounds"], 7)
        self.assertEqual(normalize_policy({})["max_rounds"], 100)
        self.assertEqual(normalize("controller", None, ("codex",), 12 * 3600)["max_rounds"], 240)
        self.assertEqual(normalize("fixed", None, ("codex",), 12 * 3600), {"name": "fixed"})
        with self.assertRaises(ValueError):
            normalize_policy({"max_rounds": 1001}, job_timeout=3600)


class FreezeBudgetTests(unittest.TestCase):
    def plan(self, checks, leaves):
        names = ["leaf%d" % index for index in range(leaves)]
        return {"selection": {"kept": ["app", *names]},
                "capabilities": [{"id": "app", "parent": None, "files": []}]
                + [{"id": name, "parent": "app", "files": [name + ".py"]} for name in names],
                "manifest": {"checks": [{"name": "c%d" % index, "capabilities": [names[index % leaves]]} for index in range(checks)]
                             + [{"name": "retired", "capabilities": ["gone"]}]}}

    def test_the_freeze_steps_get_time_for_what_they_freeze(self):
        from nanolize.leaf_test_validity import sized_budget
        # Before: one hour for every repository.
        self.assertEqual(sized_budget(self.plan(3, 2), 4 * 3600), {"checks": 3, "leaves": 2, "budget_seconds": 3600.0})
        self.assertEqual(sized_budget(self.plan(160, 80), 48 * 3600), {"checks": 160, "leaves": 80, "budget_seconds": 19200.0})
        self.assertEqual(sized_budget(self.plan(160, 80), 12 * 3600)["budget_seconds"], 10800.0)  # a quarter of the job at most
        self.assertEqual(sized_budget(self.plan(2000, 500), 7 * 86400)["budget_seconds"], 86400.0)  # the policy's maximum

    def test_the_owner_sees_what_the_freeze_steps_cost_before_submitting(self):
        # Before: the estimate was kept with the job's configuration and shown nowhere.
        import json
        import sys
        import tempfile
        from pathlib import Path

        import test_execution as fixture
        from nanolize import execution_server
        from nanolize.leaf_test_design import freeze_estimate, freeze_note
        from nanolize.leaf_test_validity import DEFAULT_POLICY, sized_budget
        from nanolize.viewer import write_capability_view

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            for name in ("test_a.py", "test_b.py", "test_c.py"):
                (root / "tests" / name).write_text("def test_one():\n    assert True\n")
            pytest = [sys.executable, "-m", "pytest"]
            plan = self.plan(3, 2)
            plan["manifest"]["knowledge"] = {}
            plan["manifest"]["checks"] = [
                {"name": "c0", "capabilities": ["leaf0"], "argv": [*pytest, "tests/test_a.py", "tests/test_b.py"]},
                {"name": "c1", "capabilities": ["leaf1"], "argv": [*pytest, "tests/test_c.py"]},
                {"name": "c2", "capabilities": ["leaf1"], "argv": [*pytest, "tests/test_c.py"], "knowledge_ids": ["fact.x"]},  # has its facts
                {"name": "retired", "capabilities": ["gone"], "argv": [*pytest, "tests/test_a.py"]}]
            plan["checks"] = {"retained": [{"name": "c0"}, {"name": "c1"}, {"name": "c2"}]}
            sized = sized_budget(plan, 12 * 3600)
            found = freeze_estimate(root, plan, dict(DEFAULT_POLICY, budget_seconds=5400), sized)
            # No call of a fact writer is counted: no freeze step writes facts. (Before: "fact_units": 3 and
            # "test_facts": [6, 12], a writer and a reviewer for each of three test files, twice at most.)
            self.assertEqual(found, {"checks": 3, "leaves": 2, "budget_seconds": 5400.0,
                                     "model_calls": {"leaf_test_design": [0, 28]}})
            self.assertEqual(freeze_note(found),
                             "Freeze estimate for the default scope (3 retained checks, 2 selected leaves): "
                             "leaf test design takes at most 28 model calls for the "
                             "selected leaves that lack a valid test; each run of knockouts may take up to "
                             "1 h 30 min; leaf test design ends within half of the time the job has left when it "
                             "starts. The scope you submit decides the final numbers.")
            self.assertNotIn("fact", freeze_note(found))
            off = freeze_estimate(root, plan, dict(DEFAULT_POLICY, design=False), sized)
            self.assertEqual(off["model_calls"], {"leaf_test_design": [0, 0]})
            self.assertIn("): each run of knockouts may take up to 1 h. The scope", freeze_note(off))
            # A policy needs no word about facts for it, and none it has is read.
            bare = {key: value for key, value in DEFAULT_POLICY.items() if key != "facts"}
            self.assertEqual(freeze_estimate(root, plan, dict(bare, budget_seconds=5400), sized), found)
            self.assertIsNone(freeze_note(None))
            self.assertIsNone(freeze_note({"checks": 3, "leaves": 2, "budget_seconds": 3600.0}))  # a job saved before the estimate
            # Original tests to migrate: a session takes forty of a leaf's, so 90 for one leaf are two
            # further designer sessions in every round, and a reviewer reads what each session left out.
            # Such a leaf is asked in both rounds, so its sessions' files may need a reviewer more.
            # Before: the estimate did not know of them, and a leaf's tests beyond forty were given to nobody.
            plan["manifest"]["original_checks"] = [{
                "name": "old", "check": {"name": "old", "argv": [*pytest, "tests/test_old.py"], "capabilities": ["leaf0"]},
                "files": ["tests/test_old.py"], "left_out": "split", "names": [],
                "tests": [{"id": "tests/test_old.py::test_%d" % number, "coupled": True, "disposition": "migrate"}
                          for number in range(90)]}]
            more = freeze_estimate(root, plan, dict(DEFAULT_POLICY, budget_seconds=5400), sized)
            self.assertEqual((more["migration_sessions"], more["model_calls"]["leaf_test_design"]), (2, [0, 70]))
            self.assertIn("leaf test design takes at most 70 model calls for the selected leaves that lack a valid test, "
                          "2 designer sessions more in every round among them for the leaves with more than 40 original "
                          "tests to migrate; each run", freeze_note(more))
            plan["manifest"]["original_checks"][0]["tests"] = plan["manifest"]["original_checks"][0]["tests"][:40]
            few = freeze_estimate(root, plan, dict(DEFAULT_POLICY, budget_seconds=5400), sized)
            self.assertEqual(("migration_sessions" in few, few["model_calls"]["leaf_test_design"]), (False, [0, 34]))
            # Performance acceptance: every selected leaf that owns Python source gets a designer session at
            # least, and a reviewer reads up to three files more for a session. Only a job that has it on.
            del plan["manifest"]["original_checks"]
            timed = freeze_estimate(root, plan, dict(DEFAULT_POLICY, budget_seconds=5400), sized,
                                    performance={"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2})
            self.assertEqual((timed["performance_leaves"], timed["model_calls"]["leaf_test_design"]), (2, [2, 38]))
            self.assertIn("for the selected leaves that lack a valid test, and performance files for 2 selected leaves are "
                          "written in these sessions (a leaf that has its valid tests gets a session for them alone); each "
                          "run", freeze_note(timed))
            self.assertEqual(freeze_estimate(root, plan, dict(DEFAULT_POLICY, budget_seconds=5400), sized), found)

        # A review: the line is the first of the page's planning notes, and the page is written with it.
        case = fixture.ExecutionTests("test_default_review_core_and_explicit_full_scope_keep_the_same_foundations")
        case.setUp()
        self.addCleanup(case.doCleanups)
        controller = case.controller(check_validation={})
        self.assertEqual(controller._config["freeze_estimate"]["checks"], 1)
        shown = execution_server._review_plan(controller)
        self.assertTrue(shown["limitations"][1].startswith("Freeze estimate for the default scope (1 retained check, 1 selected leaf): "))
        self.assertEqual(shown["limitations"][:2], [controller.budget_note, controller.freeze_note])
        page = case.base / "review.html"
        write_capability_view(shown, page, execution={"mode": "api", "submit_url": "/api/jobs"})
        self.assertIn("Freeze estimate for the default scope", page.read_text())
        self.assertNotIn(str(case.root), page.read_text())
        # Validation off: no estimate, and the page's other notes are what they were.
        plain = case.controller()
        self.assertIsNone(plain.freeze_note)
        self.assertNotIn("freeze_estimate", plain._config)
        self.assertEqual(execution_server._review_plan(plain)["limitations"], [plain.budget_note, *shown["limitations"][2:]])

    def test_the_owner_sees_which_time_limits_the_job_gets_before_submitting(self):
        # Change 5.1: the review page says which tier this job uses (before: the limits were nowhere on it).
        import test_execution as fixture
        from nanolize import execution, execution_server
        from nanolize.viewer import write_capability_view
        self.assertEqual(execution.budget_note(30_000, 4 * 3600, 3600),
                         "Time limits: the job 4 h, one author call 1 h (the default for an original of 30,000 tokens; "
                         "--job-timeout and --runner-timeout set others).")
        self.assertEqual(execution.budget_note(600_000, 48 * 3600, 4 * 3600).split(" (")[0],
                         "Time limits: the job 48 h, one author call 4 h")
        self.assertEqual(execution.budget_note(600_000, 7200, 5400),
                         "Time limits: the job 2 h, one author call 1 h 30 min (set by the owner; the default for an original "
                         "of 600,000 tokens is 48 h and 4 h).")
        case = fixture.ExecutionTests("test_default_review_core_and_explicit_full_scope_keep_the_same_foundations")
        case.setUp()
        self.addCleanup(case.doCleanups)
        for options, said in (({}, "the default for an original of"), ({"job_timeout": 7200}, "set by the owner")):
            controller = case.controller(**options)
            shown = execution_server._review_plan(controller)
            self.assertEqual(shown["limitations"][0], controller.budget_note)
            self.assertIn(said, shown["limitations"][0])
            page = case.base / ("review-%d.html" % len(options))
            write_capability_view(shown, page, execution={"mode": "api", "submit_url": "/api/jobs"})
            self.assertIn("Time limits: the job ", page.read_text())


if __name__ == "__main__":
    unittest.main()
