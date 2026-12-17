# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pair: a job's part in it and what each job's progress says of the draft."""
from pathlib import Path
import unittest

from nanolize import pair
from nanolize.job_tools import JobState


def state(config, progress=None):
    return JobState(config, None, progress or {}, (), ())


def paired(role):
    return {"job_dir": "/state/jobs/" + "a" * 32, "pair": {
        "role": role, "partner_job_id": "b" * 32, "partner_job_dir": "/state/jobs/" + "b" * 32,
        "partner_root": "/state/pair-clones/1/project"}}


class PairRecordTests(unittest.TestCase):
    def test_a_single_job_has_no_role_no_partner_and_no_draft_records(self):
        for config in ({}, {"pair": None}, {"pair": {"role": "other"}}):
            self.assertIsNone(pair.role(config))
            self.assertIsNone(pair.partner(config))
            # Whatever its progress holds: only a pair's jobs have these records.
            both = {pair.DRAFT: {"ready": {"candidate_id": "candidate-1"}}, pair.IMPORT: {"outcome": "imported"}}
            self.assertIsNone(pair.draft_ready(state(config, both)))
            self.assertIsNone(pair.import_state(state(config, both)))

    def test_a_job_of_a_pair_names_its_role_and_its_partner(self):
        for role in pair.ROLES:
            config = paired(role)
            self.assertEqual(pair.role(config), role)
            self.assertEqual(pair.partner(config), {"job_id": "b" * 32, "job_dir": Path("/state/jobs/" + "b" * 32),
                                                    "root": Path("/state/pair-clones/1/project")})

    def test_a_draft_job_is_ready_once_its_progress_says_so(self):
        config = paired("draft")
        self.assertIsNone(pair.draft_ready(state(config)))
        self.assertIsNone(pair.draft_ready(state(config, {pair.DRAFT: {}})))
        ready = {"candidate_id": "candidate-2", "scopes": ["impl-scope-1"], "generated_sha256": "0" * 64}
        self.assertEqual(pair.draft_ready(state(config, {pair.DRAFT: {"ready": ready}})), ready)
        # The main job of a pair is never "ready", and a draft job imports nothing.
        self.assertIsNone(pair.draft_ready(state(paired("main"), {pair.DRAFT: {"ready": ready}})))
        self.assertIsNone(pair.import_state(state(config, {pair.IMPORT: {"outcome": "imported"}})))

    def test_a_main_job_reports_its_import_as_its_progress_sealed_it(self):
        config = paired("main")
        self.assertIsNone(pair.import_state(state(config)))
        for outcome in ("imported", "rejected", "unavailable"):
            self.assertEqual(pair.import_state(state(config, {pair.IMPORT: {"outcome": outcome}})),
                             {"outcome": outcome})

    def test_a_main_jobs_checks_run_on_a_node_and_a_draft_jobs_here(self):
        from nanolize.check_executor import normalize
        owners = normalize({"kind": "auto", "partition": "cpu", "queue_timeout": 600, "workers": 3})
        # A single job: the owner's setting, the very object.
        self.assertIs(pair.executor({}, owners), owners)
        # A main job: a node whatever the owner's auto or local, and an allocation that waits for the next batch.
        for kind in ("auto", "slurm", "local"):
            self.assertEqual(pair.executor(paired("main"), {**owners, "kind": kind}),
                             {**owners, "kind": "slurm", "keep_alive": pair.KEEP_ALIVE})
        self.assertEqual(pair.executor(paired("main"), {**owners, "keep_alive": 0})["keep_alive"], 0)  # the owner's stands
        # A draft job: this machine, with the owner's number of checks at once and nothing of a scheduler.
        self.assertEqual(pair.executor(paired("draft"), owners), {"kind": "local", "workers": 3})
        # The main job of a local pair (two jobs on a machine without a scheduler) has no node: its checks run
        # here with its owner's other settings, and nothing is said of an allocation.
        local = {"pair": {"role": "main", "place": "here"}}
        self.assertEqual(pair.executor(local, owners), {**owners, "kind": "local"})
        self.assertEqual((pair.here(local), pair.here(paired("main")), pair.here({})), (True, False, False))
        self.assertEqual(pair.executor(paired("draft"), normalize(None)), {"kind": "local"})
        self.assertEqual(owners["kind"], "auto")  # nothing given is changed

    def test_an_incomplete_draft_is_an_error_no_step_handler_takes_for_a_stop(self):
        from nanolize import execution
        self.assertTrue(issubclass(pair.DraftIncomplete, RuntimeError))
        self.assertFalse(issubclass(pair.DraftIncomplete, execution.WORKER_STOPS))


class RefusalTests(unittest.TestCase):
    """What a job of a pair refuses, whoever calls: nothing chosen with the draft in view reaches the tests."""

    SEALED = {"phase": "frozen"}

    MAINLINE = "strategy:fixed"  # who takes the mainline's steps (strategies.advice.CALLER)

    def refused(self, config, name, params=None, checkpoint=None, caller="owner"):
        from nanolize.job_tools import pair as tools
        return tools.refusal(config, JobState(config, checkpoint, {}, (), ()), name, params or {}, caller)

    def test_a_single_job_is_refused_nothing(self):
        for name, params in (("design_leaf_tests", {"leaves": ["core"]}), ("flag_check", {"check": "check-1"}),
                             ("deliver", {}), ("select_candidate", {})):
            self.assertIsNone(self.refused({"job_dir": "/state/jobs/x"}, name, params), name)

    def test_before_its_seal_only_a_main_jobs_own_steps_change_it(self):
        main = paired("main")
        # Every way a call by hand could choose what the tests and the baseline are made of: a design for chosen
        # leaves or for none, a flag, a preparation of chosen recipes, one more capture, an early seal.
        changing = (("design_leaf_tests", {"leaves": ["core"]}), ("design_leaf_tests", {"leaves": []}),
                    ("design_leaf_tests", {}), ("flag_check", {"check": "check-1", "reason": "x"}),
                    ("prepare_environment", {"check_names": ["prepare-1"]}), ("capture_baseline", {"force": True}),
                    ("create_workspace", {}), ("seal_contract", {}), ("import_draft", {}), ("record_unknown", {}))
        for name, params in changing:
            said = self.refused(main, name, params)
            self.assertIn("only the job's own steps change it", said, name)
            self.assertIn("can see what the draft job wrote", said, name)
            # The mainline's steps, and a controller's where one is asked, are the job's own.
            for caller in (self.MAINLINE, "strategy:controller"):
                self.assertIsNone(self.refused(main, name, params, caller=caller), (name, caller))
            # Once the contract is sealed the tests are fixed, and a call by hand is what it is in any job.
            self.assertIsNone(self.refused(main, name, params, checkpoint=self.SEALED), name)
        # Queries and the stop of an operation answer a call by hand before the seal too.
        for name in ("get_run_state", "get_operation_status", "get_operation_history", "get_workspace_status",
                     "cancel_operation"):
            self.assertIsNone(self.refused(main, name), name)

    def test_a_draft_job_never_selects_or_delivers(self):
        draft = paired("draft")
        for checkpoint in (None, self.SEALED):
            for name in ("deliver", "select_candidate"):
                self.assertIn("never delivers", self.refused(draft, name, {}, checkpoint=checkpoint))
                self.assertIn("b" * 32, self.refused(draft, name, {}, checkpoint=checkpoint))  # names its main job
        # It writes and saves as any job does, by its mainline or by hand, and is not held to the main job's
        # rule: it makes no test.
        for name in ("run_agent", "save_candidate", "run_parallel_agents", "flag_check", "capture_baseline"):
            for caller in ("owner", self.MAINLINE):
                self.assertIsNone(self.refused(draft, name, {}, caller=caller), name)
        # The main job delivers.
        self.assertIsNone(self.refused(paired("main"), "deliver", {}, checkpoint=self.SEALED))

    def test_the_import_waits_for_the_seal_and_comes_before_any_author_call(self):
        from nanolize.job_tools import pair as tools
        main, progress = paired("main"), {"author_attempts": 0}
        importable = lambda checkpoint=self.SEALED, **more: tools._importable(
            JobState(main, checkpoint, {**progress, **more}, (), ()))
        self.assertIsNone(importable())  # right after the seal: nothing else comes before the import
        self.assertIn("before its tests are fixed", importable(checkpoint=None))
        self.assertIn("before any author call", importable(author_attempts=1))
        self.assertIn("a candidate of its own already", importable(run={"candidate": "candidate-1"}))
        self.assertIn("it is made once", importable(**{pair.IMPORT: {"outcome": "unavailable"}}))
        for config in (paired("draft"), {"job_dir": "/state/jobs/x"}):
            self.assertEqual(tools._importable(JobState(config, self.SEALED, progress, (), ())),
                             "Only the main job of a pair imports a draft")

    def test_the_two_steps_of_a_pair_are_the_mainlines_and_no_controller_agent_sees_them(self):
        from nanolize import job_tools
        from nanolize.strategies import controller
        for name in ("import_draft", "finish_draft"):
            self.assertIn(name, controller.HIDDEN_TOOLS)
            self.assertIsNone(job_tools.lookup(name).available)  # every job's registry has them; their state refuses
            self.assertNotIn(name, [spec.name for spec in controller.visible_tools()])

    def test_the_agent_of_a_draft_job_in_parallel_mode_is_shown_the_end_of_its_job_and_no_delivery(self):
        # Such a draft job holds rounds, and ending it is its agent's decision: that agent's table has finish_draft,
        # and neither of the two tools a draft job refuses whoever calls. No job's table has a tool that runs a task.
        from nanolize.job_tools import pair as tools
        from nanolize.strategies import controller
        mode = {"name": "controller", "parallel": {**controller.PARALLEL, "enabled": True}}
        shown = {spec.name for spec in controller.visible_tools({**paired("draft"), "strategy": mode})}
        self.assertEqual(({"finish_draft", "import_draft", "deliver", "select_candidate"} & shown,
                          [name for name in shown if "task" in name]), ({"finish_draft"}, []))
        self.assertEqual(shown - {"finish_draft"}, {spec.name for spec in controller.visible_tools()}
                         - {"deliver", "select_candidate"})
        self.assertEqual(tools.DRAFT_REFUSES, {"deliver", "select_candidate"})
        # Without the mode a draft job holds no round, and its table is every job's; so is its main job's with it.
        for config in ({**paired("draft"), "strategy": {"name": "controller", "parallel": dict(controller.PARALLEL)}},
                       {**paired("main"), "strategy": mode}):
            self.assertEqual(controller.visible_tools(config), controller.visible_tools())

    def test_every_tool_call_asks(self):
        # One place asks for every caller (the mainline, a controller's agent, the owner's call by hand).
        import inspect
        from nanolize import job_tools
        self.assertIn("pair.refusal(config, state, name, params, caller) or _blocked(",
                      inspect.getsource(job_tools._call))


if __name__ == "__main__":
    unittest.main()
