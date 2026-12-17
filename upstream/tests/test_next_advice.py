# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default step of a job of the controller's final tool set (strategies.advice.step): the fixed
policy's decisions, read from the ledger and taken with that set's tools.

Each scenario drives a controller job step by step, as a controller that
never answers would: advice.step chooses, job_tools.invoke runs. The same scenario then runs as
the fixed job, and the decisions the advice took in the one equal those the fixed job adopted
in the other. The authors are the offline bodies of test_auto_repair and test_execution."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_advice as scripted
import test_auto_repair as repair
import test_execution as fixture
import test_job_candidates as candidates
import test_job_tools as tools
import test_next_candidates as next_candidates
from nanolize import execution, job_runner, rewrite_stages, strategies
from nanolize.job_tools import _append, begin_session, invoke, ledger, read_journal, read_state
from nanolize import job_tools
from nanolize.strategies import DONE, Step, Stop, advice, fixed

STEPS = 120  # more than any scenario takes; a loop that never ends is a failure
# How a fixed job's adopted decision that raised instead of deciding reads as a decision.
RAISED = {"RejectedOutputLimit": ("fail", "attempt_limit_reached", None),
          "JobBudgetExceeded": ("fail", "time_exhausted", None),
          "RunnerOutputRejected": ("pause", advice.PAUSE, None)}
STOPPED = (execution.JobStopped, execution.RunnerOutputRejected)  # what ends a job without a delivery


def short(step):
    """A step as the scenarios list it: the tool, with the parameters that say what it does."""
    params = {key: value for key, value in step.params.items() if key != "reason"}
    return (step.tool, params) if params else step.tool


class NextJobs:
    """Scenarios as a job of the final tool set driven by advice.step and as today's fixed job."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    parts_contract = repair.StalledRepairTests.parts_contract
    body_runner = repair.StalledRepairTests.body_runner

    def stray_artifact(self, python, repository):
        """An author whose first candidate behaves but ships a stray artifact, which its second removes,
        and the owner's check that refuses the artifact."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r}); (root / 'extra.py').unlink(missing_ok=True)\n"
            "if n == 1: (root / 'artifact.bin').write_bytes(b'stray')\n"
            "else: (root / 'artifact.bin').unlink(missing_ok=True)\n")
        code = "from pathlib import Path; assert not (Path('" + repository + "') / 'artifact.bin').exists()"
        return [{"name": "artifact-policy", "argv": [python, "-B", "-c", code]}]

    def drive(self, config, *, session="test"):
        """Take the job's default steps until it is delivered or stopped; returns (the steps, the
        decisions, how it ended). A decision is the advice (action, reason, stop_reason) a step was
        taken on: an author call, a restore, a delivery or a stop (not the first author call)."""
        begin_session(config["job_dir"], session)
        # actions: the advice before each step after the freeze; advised: (the step's tool, all of that advice)
        taken, decisions, self.actions, self.advised = [], [], [], []
        for _ in range(STEPS):
            state = read_state(config)
            chosen = advice.step(state)
            if chosen == DONE:
                return taken, decisions, execution._read(Path(config["job_dir"]) / "public.json")["status"]
            advised = advice.advise(state) if state.checkpoint else None
            told = advised and advised["next"]
            if told:
                self.actions.append(told["action"])
                self.advised.append((getattr(chosen, "tool", None), advised))
            if (isinstance(chosen, Stop) or chosen.tool in {"run_agent", "restore_candidate", "deliver"}) \
                    and told["reason"] != "no_candidate":
                decisions.append((told["action"], told["reason"], told["stop_reason"]))
            if isinstance(chosen, Stop):
                taken.append(("stop", type(chosen.error).__name__))
                return taken, decisions, chosen.error
            self.assertEqual(chosen.caller, fixed.CALLER)  # the controller's fallback today
            taken.append(short(chosen))
            try:
                result = invoke(config, chosen.tool, chosen.params, caller=chosen.caller)
            except STOPPED as error:
                taken.append(("raised", type(error).__name__))
                return taken, decisions, error
            # The fixed order never chooses a tool its state does not allow (job_runner._advance).
            self.assertNotEqual(result.get("outcome"), "blocked", (chosen, result))
        self.fail("The default steps never ended the job: " + repr(taken[-10:]))

    def run_next(self, **options):
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, **options), "next")
        self.config = config
        return self.drive(config)

    def run_fixed(self, **options):
        """The fixed job of the same scenario: (the decisions it adopted, how it ended)."""
        job, config = self.direct_job(self.controller(**options), "fixed")
        self.fixed_config, ended = config, None
        try:
            execution._pipeline(config)
        except STOPPED as error:
            ended = error
        decisions = []
        for op in read_journal(config["job_dir"]):
            if op.get("kind") == "op" and op["tool"] == "evaluate_acceptance" and op["params"].get("adopt"):
                result = op.get("result") or {}
                decisions.append((result["outcome"], result["reason"], result["stop_reason"]) if op["status"] == "ok"
                                 else RAISED[op["error"]])
        return decisions, ended or execution._read(Path(config["job_dir"]) / "public.json")["status"]

    def freeze(self, config):
        """Freeze a job of the final set as its default steps do (without preparation recipes)."""
        begin_session(config["job_dir"], "test")
        for name in FREEZE:
            self.assertNotEqual(invoke(config, name)["outcome"], "blocked", name)

    def scenario(self, freeze=(), equal=True, **options):
        """Run the scenario both ways; returns the next job's steps after its freeze, its end and the
        fixed job's, once the decisions of the two are equal (``equal``; else self.fixed has the
        fixed job's)."""
        taken, self.decided, ended = self.run_next(**options)
        self.fixed, fixed_ended = self.run_fixed(**options)
        if equal:
            self.assertEqual(self.decided, self.fixed)
        frozen = list(FREEZE) + list(freeze)
        self.assertEqual(taken[:len(frozen)], frozen)
        return taken[len(frozen):], ended, fixed_ended

    def events(self, phase):
        record = execution._read(Path(self.config["job_dir"]) / "public.json")
        return [event for event in record["events"] if event["phase"] == phase]

    def candidates(self):
        return [(item["id"], item["made"]["by"], item["made"]["mode"], item["made"]["reason"])
                for item in ledger.candidates(read_state(self.config))]


# The freeze of a job of the final set without preparation recipes or a leaf test policy: the mainline leaves out the
# steps that policy turns off (plan S6; before: create_workspace, write_test_facts, capture_baseline,
# design_leaf_tests and seal_contract).
FREEZE = ["create_workspace", "capture_baseline", "seal_contract"]
AUTHOR = ("run_agent", {"role": "implement"})
REPAIR = ("run_agent", {"role": "repair"})
SAVE = "save_candidate"
COMPARE = "compare_behavior"
SCREEN = (COMPARE, {"check_names": ["check-1", "check-2"]})  # what a behavior repair of the parts contract screens
OPTIMIZE = ("run_agent", {"role": "optimize"})  # the call of an agent that optimizes: the advice makes none


def delivered(candidate):
    return [("select_candidate", {"candidate_id": candidate}), "deliver"]


class RepairStepTests(NextJobs, unittest.TestCase):
    def test_a_failing_candidate_is_repaired_screened_compared_in_full_and_delivered(self):
        self.parts_contract()
        # A third check the first candidate passes, so the repair's screen leaves it out.
        self.manifest["checks"].append({"name": "import-contract", "argv": [sys.executable, "-B", "-c", "import core"],
                                        "capabilities": ["app"], "compare": "exit"})
        self.body_runner([repair.B4, fixture.GOOD])
        taken, ended, _ = self.scenario()
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None),
                                        ("deliver", "no_executed_failures", None)])
        # No delivery or installation checks are configured: nothing is run for them. The screen
        # clears, so every retained check is compared before the delivery.
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, REPAIR, SAVE, SCREEN, COMPARE, *delivered("candidate-2")])
        self.assertEqual(self.actions[-4:], ["verify", "verify", "deliver", "deliver"])  # a clear screen is no evidence
        self.assertEqual(ended, "completed_with_gaps")  # installation is not configured
        self.assertEqual([item[:3] for item in self.candidates()],
                         [("candidate-1", "author", "initial"), ("candidate-2", "author", "behavior_repair")])
        self.assertEqual(self.events("repair_stopped"), [])
        final = self.advised[-1][1]
        self.assertEqual([(row["candidate"], row["mode"], row["failures"], row["accepted"])
                          for row in final["candidates"]],
                         [("candidate-1", "initial", 5, False), ("candidate-2", "behavior_repair", 0, True)])
        # The repair round that left nothing failing is also the round with the fewest failures.
        self.assertEqual((final["best"], final["accepted"]), ("candidate-2", "candidate-2"))
        # Each candidate's step says how often the job compared it: the repair twice (its screen, then in full).
        self.assertEqual([(step["candidate"], step["comparisons"]) for step in advice.recorded(read_state(self.config))
                          if step.get("candidate")], [("candidate-1", 1), ("candidate-2", 2)])

    def test_the_first_candidate_is_selected_and_delivered_when_it_passes(self):
        self.body_runner([fixture.GOOD])
        taken, ended, _ = self.scenario()
        self.assertEqual(self.decided, [("deliver", "no_executed_failures", None)])
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, *delivered("candidate-1")])
        self.assertEqual(ended, "completed_with_gaps")  # installation is not configured
        # Right after the freeze there is no candidate yet: the advice is the first author call.
        first = self.advised[0][1]
        self.assertEqual((first["next"]["action"], first["next"]["reason"], first["candidates"]),
                         ("initial", "no_candidate", []))

    def test_a_stall_restores_the_best_candidate_once_records_the_stop_and_delivers_it(self):
        self.parts_contract()
        self.body_runner([repair.B4, repair.B2, repair.B3])
        taken, ended, _ = self.scenario(max_attempts=9)
        # Failing items: 5, 3 (the best), 4, 4, 4; then the restored best.
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None)] * 4
                         + [("restore_best", "repair_stalled", "repair_stalled"),
                            ("deliver", "repair_stalled", "repair_stalled")])
        # The parts contract's screen names both its checks: a full comparison. Candidates 4 and 5 have the files of
        # candidate 3, and the restored best those of candidate 2, so each is judged on that earlier comparison of its
        # files (ledger.current) with no comparison of its own; the decisions are the fixed job's.
        repairs = [REPAIR, SAVE, SCREEN] * 2 + [REPAIR, SAVE] * 2
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, *repairs,
                                 ("restore_candidate", {"candidate_id": "candidate-2"}), *delivered("candidate-6")])
        self.assertEqual(ledger.current(read_state(self.config), "verification")[0]["candidate"], "candidate-2")
        self.assertEqual(ended, "delivered_with_failures")
        # The restore's reason is the stop: it is recorded once and announced once.
        self.assertEqual(self.candidates()[-1], ("candidate-6", "restore", "restore", "repair_stalled"))
        self.assertEqual([event["codes"] for event in self.events("repair_stopped")], [["repair_stalled"]])
        self.assertIn("candidate-6 is restored", self.events("repair_stopped")[0]["message"])
        result = execution._read(Path(self.config["job_dir"]) / "public.json")["result"]
        self.assertEqual(result["rewrite_progress"]["stop_reason"], "repair_stalled")
        stalled = next(item for tool, item in self.advised if tool == "restore_candidate")
        self.assertEqual((stalled["next"]["restore"], stalled["best"], stalled["stalled_rounds"]),
                         ("candidate-2", "candidate-2", execution.STALL_ROUNDS))
        final = self.advised[-1][1]
        self.assertEqual([(row["failures"], row["source"]) for row in final["candidates"]],
                         [(5, "author"), (3, "author"), (4, "author"), (4, "author"), (4, "author"), (3, "restore")])
        # The same two checks fail every round; the signature tells which of their tests do.
        signatures = [row["signature"] for row in final["candidates"]]
        self.assertEqual(len(set(signatures)), 3)
        self.assertEqual((signatures[2], signatures[2], signatures[1]), (signatures[3], signatures[4], signatures[5]))
        self.assertFalse(final["alternating"])  # stuck on one failing set, not trading two

    def test_the_attempt_limit_stops_repair_and_the_best_is_restored(self):
        self.parts_contract()
        self.body_runner([repair.B4, repair.B2, repair.B3])
        taken, ended, _ = self.scenario(max_attempts=3)
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None)] * 2
                         + [("restore_best", "attempt_limit_reached", "attempt_limit_reached"),
                            ("deliver", "attempt_limit_reached", "attempt_limit_reached")])
        # The restored best has candidate 2's files, whose full comparison it is delivered on (ledger.current).
        self.assertEqual(taken[-4:], [SCREEN, ("restore_candidate", {"candidate_id": "candidate-2"}),
                                      *delivered("candidate-4")])
        self.assertEqual(ended, "delivered_with_failures")

    def test_time_running_out_stops_repair_and_the_restore_keeps_the_stop_the_policy_cannot_recompute(self):
        # Time for another author call runs out once two were spent: 3 (the best), then 4 failing items.
        self.parts_contract()
        self.body_runner([repair.B2, repair.B3])
        with patch.object(execution, "_author_time_left",
                          lambda config: execution._progress(config)["author_attempts"] < 2):
            taken, ended, fixed_ended = self.scenario(equal=False, max_attempts=9)
            # Nothing is accepted, so neither job delivers what still fails: both stop for their
            # owner with every candidate kept (before, both restored the best and delivered it).
            self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None),
                                            ("wait", "time_exhausted", "time_exhausted")])
            self.assertEqual(self.fixed[:-1], self.decided[:-1])
            self.assertEqual(taken[-1], ("stop", "JobBudgetExceeded"))
            self.assertEqual((type(ended), type(fixed_ended)), (execution.JobBudgetExceeded,) * 2)
            for config in (self.config, self.fixed_config):
                self.assertIsNone(execution._progress(config).get("stop_reason"))
                self.assertFalse((Path(config["job_dir"]) / "result.json").exists())
                # The owner asks for what there is (a resume with deliver): the stop is now taken.
                config["deliver_at_budget"] = True
                execution._save(Path(config["job_dir"]) / "config.json", config)
            before = len(self.decided)
            more, decided, ended = self.drive(self.config, session="deliver")
            taken, self.decided = taken + more, self.decided[:-1] + decided
            self.assertEqual(before, 2)
            execution._pipeline(self.fixed_config)
            self.assertEqual(execution._read(Path(self.fixed_config["job_dir"]) / "public.json")["status"], ended)
            # Once the restore is made, an earlier attempt is decided as if time remained: only the
            # restore's reason still says why repair stopped.
            state = read_state(self.config)
            steps = advice.recorded(state)
            bare = [{**step, "decided": None} if "attempt" in step else step for step in steps]
            plan = execution._read(Path(self.config["job_dir"]) / "plan.json")
            unrecorded = advice.replay(self.config, plan, bare, True)[1][-1]
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None),
                                        ("restore_best", "time_exhausted", "time_exhausted"),
                                        ("deliver", "time_exhausted", "time_exhausted")])
        # The restored best has candidate 1's files, whose full comparison it is delivered on (ledger.current).
        self.assertEqual(taken[-4:], [("stop", "JobBudgetExceeded"), ("restore_candidate", {"candidate_id": "candidate-1"}),
                                      *delivered("candidate-3")])
        self.assertEqual([step["decided"] for step in steps if "attempt" in step],
                         [None, {"stop_reason": "time_exhausted"}, None])  # recorded by the restore's reason
        self.assertEqual(unrecorded["stop_reason"], None)
        self.assertEqual(ended, "delivered_with_failures")


    def test_a_candidate_that_hangs_is_repaired_until_repair_stalls_and_the_best_is_restored(self):
        # Candidate 1 fails 2 items. Candidate 2 fixes them but hangs the slow check. A candidate gets three
        # times the original's run plus ten seconds, so the hang is its failure and is repaired again; two more
        # rounds bring no fewer failures, repair stalls, and the best is restored and delivered. (Before the
        # limit came from the original's run, a timeout near the declared limit was inconclusive and ended repair.)
        self.manifest["checks"].append({"name": "slow-contract", "argv": [sys.executable, "-B", "-c", repair.SLOW],
                                        "capabilities": ["core"], "compare": "exit", "timeout": 4})
        self.parts_contract()
        self.body_runner([repair.B1, repair.HANG])
        taken, ended, _ = self.scenario(max_attempts=6)
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None)] * 3
                         + [("restore_best", "repair_stalled", "repair_stalled"), ("deliver", "repair_stalled", "repair_stalled")])
        # The restored best has candidate 1's files, whose full comparison it is delivered on (ledger.current).
        self.assertEqual(taken[-4:], [SAVE, ("restore_candidate", {"candidate_id": "candidate-1"}),
                                      *delivered("candidate-5")])
        self.assertEqual(ended, "delivered_with_failures")

    def test_a_controllers_stop_is_read_from_the_restore_that_applies_it_and_outlives_that_restore(self):
        # Failing items: 5, 3 (the best), 4. The agent stops there as the guide says: it restores the best
        # with the stop as the reason. No fixed job makes this choice, so the scenario runs one way only.
        self.parts_contract()
        self.body_runner([repair.B4, repair.B2, repair.B3])
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, max_attempts=9),
                                    "next")
        self.config = config
        self.freeze(config)
        taken, told, stopped = [], [], False
        for _ in range(STEPS):
            state = read_state(config)
            chosen = advice.step(state)
            if chosen == DONE:
                break
            if chosen.tool == "run_agent" and state.progress["author_attempts"] >= 3 and not stopped:
                stopped = True
                chosen = Step("restore_candidate", {"candidate_id": advice.advise(state)["best"],
                                                    "reason": "controller_stopped"}, caller="strategy:controller")
            elif stopped:
                told.append(advice.advise(state)["next"])
            taken.append(short(chosen))
            self.assertNotEqual(invoke(config, chosen.tool, chosen.params, caller=chosen.caller)["outcome"],
                                "blocked", chosen)
        else:
            self.fail("The job never ended: " + repr(taken[-10:]))
        # The restored best has candidate 2's files, whose full comparison (the parts contract's screen names both
        # its checks) it is delivered on (ledger.current).
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, REPAIR, SAVE, SCREEN, REPAIR, SAVE, SCREEN,
                                 ("restore_candidate", {"candidate_id": "candidate-2"}), *delivered("candidate-4")])
        # After the restore the advice delivers the restored best: the stop binds, never a repair.
        self.assertEqual([(item["action"], item["stop_reason"]) for item in told],
                         [("deliver", "controller_stopped"), ("deliver", "controller_stopped")])
        self.assertEqual([step["decided"] for step in advice.recorded(read_state(config)) if "attempt" in step],
                         [None, None, {"stop_reason": "controller_stopped"}, None])
        self.assertEqual(self.candidates()[-1], ("candidate-4", "restore", "restore", "controller_stopped"))
        self.assertEqual([event["codes"] for event in self.events("repair_stopped")], [["controller_stopped"]])
        record = execution._read(Path(config["job_dir"]) / "public.json")
        self.assertEqual((record["status"], record["result"]["rewrite_progress"]["stop_reason"]),
                         ("delivered_with_failures", "controller_stopped"))

    def test_owner_recipes_prepare_the_original_then_the_candidate_before_the_contract_is_frozen(self):
        recipe = {"name": "prepare", "argv": [sys.executable, "-c", "pass"]}
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy,
                                                    prepare_checks=[recipe]), "next")
        begin_session(config["job_dir"], "test")
        taken = []
        while read_state(config).checkpoint is None:
            chosen = advice.step(read_state(config))
            taken.append(short(chosen))
            self.assertNotEqual(invoke(config, chosen.tool, chosen.params)["outcome"], "blocked", chosen)
        self.assertEqual(taken, ["create_workspace", ("prepare_environment", {"target": "original"}),
                                 ("prepare_environment", {"target": "candidate"}), *FREEZE[1:]])

    def test_a_restored_workspace_candidate_is_that_workspaces_and_its_author_calls_count(self):
        self.parts_contract()
        self.body_runner([repair.B4])
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, max_attempts=3), "next")
        self.freeze(config)
        workspace = invoke(config, "create_implementation_workspace", {"reason": "An alternative"})["workspace_id"]
        self.assertEqual(invoke(config, "run_workspace_agents", {"requests": [{"workspace_id": workspace}]})["outcome"],
                         "done")
        saved = invoke(config, "save_workspace_candidate", {"workspace_id": workspace, "reason": "Kept"})
        # A workspace's saved drafts are not the job's candidate: the advice still calls the job's author.
        self.assertEqual(advice.step(read_state(config)).params, {"role": "implement"})
        self.assertEqual([step["authors"] for step in advice.recorded(read_state(config))], [["initial"]])
        invoke(config, "restore_candidate", {"candidate_id": saved["candidate_id"], "reason": "Adopt the alternative"})
        self.assertEqual(short(advice.step(read_state(config))), COMPARE)
        invoke(config, "compare_behavior")
        advised = advice.advise(read_state(config))
        self.assertEqual([(row["candidate"], row["source"], row["mode"]) for row in advised["candidates"]],
                         [("candidate-2", "workspace", "initial")])
        self.assertEqual((advised["next"]["action"], advised["best"]), ("behavior_repair", "candidate-2"))
        self.assertEqual(advice.policy_progress(read_state(config))["author_attempts"], 1)  # the workspace's call


class DeliveryAndOptimizationStepTests(NextJobs, unittest.TestCase):
    def test_a_failed_delivery_check_is_repaired_by_a_repair_call_the_tool_makes_a_delivery_repair(self):
        checks = self.stray_artifact(sys.executable, ".")
        taken, ended, _ = self.scenario(candidate_checks=checks, max_attempts=3)
        self.assertEqual(self.decided, [("delivery_repair", "retrying_delivery_checks", None),
                                        ("deliver", "no_executed_failures", None)])
        owner = ("run_checks", {"check_names": ["candidate-check-1"]})  # the owner's delivery checks only
        self.assertEqual(taken, [AUTHOR, SAVE, owner, COMPARE, REPAIR, SAVE, owner, COMPARE, *delivered("candidate-2")])
        self.assertEqual([item[2] for item in self.candidates()], ["initial", "delivery_repair"])
        self.assertEqual(ended, "completed_with_gaps")

    def test_a_failed_delivery_check_without_an_attempt_left_is_delivered_as_it_is(self):
        checks = self.stray_artifact(sys.executable, ".")
        taken, ended, _ = self.scenario(candidate_checks=checks, max_attempts=1)
        self.assertEqual(self.decided, [("deliver", "attempt_limit_reached", "attempt_limit_reached")])
        owner = ("run_checks", {"check_names": ["candidate-check-1"]})
        self.assertEqual(taken, [AUTHOR, SAVE, owner, COMPARE, *delivered("candidate-1")])
        self.assertEqual(ended, "delivered_with_failures")

    def test_a_failed_installation_is_repaired_like_a_failed_delivery_check(self):
        checks = self.stray_artifact("{python}", "{repo}")
        taken, ended, _ = self.scenario(installation_checks=checks, installation_python=sys.executable, max_attempts=3)
        self.assertEqual(self.decided, [("delivery_repair", "retrying_delivery_checks", None),
                                        ("deliver", "no_executed_failures", None)])
        install = "check_installation"
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, install, REPAIR, SAVE, COMPARE, install,
                                 *delivered("candidate-2")])

    def optimizing(self, calls, **options):
        """A controller job that takes the advice's steps, except that where the advice would deliver its
        agent asks for an optimization, ``calls`` times. The policy advises no optimization, so no fixed job
        makes one and the scenario runs one way only. Returns the steps after the freeze (a call that was
        refused as the reason of its refusal) and how the job ended; self.decided holds the advice each
        restore and delivery was taken on."""
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, **options), "next")
        self.config = config
        self.freeze(config)
        taken, self.decided = [], []
        for _ in range(STEPS):
            state = read_state(config)
            chosen = advice.step(state)
            if chosen == DONE:
                return taken, execution._read(Path(config["job_dir"]) / "public.json")["status"]
            told = advice.advise(state)["next"]
            if chosen.tool == "select_candidate" and calls:
                calls -= 1
                chosen = Step("run_agent", {"role": "optimize"}, caller="strategy:controller")
            elif chosen.tool in {"restore_candidate", "deliver"}:
                self.decided.append((told["action"], told["reason"], told["stop_reason"]))
            result = invoke(config, chosen.tool, chosen.params, caller=chosen.caller)
            taken.append(result["reason"] if result.get("outcome") == "blocked" else short(chosen))
        self.fail("The job never ended: " + repr(taken[-10:]))

    def test_a_refused_optimization_counts_against_the_optimization_limit(self):
        self.scripted_runner(["good", "tests"])  # the optimization's drafts carry a test file integration refuses
        # The owner allows one optimization and the agent asks for two: the refused one was the one allowed.
        taken, ended = self.optimizing(2, max_attempts=5, max_optimization_attempts=1)
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, OPTIMIZE, SAVE,
                                 "The owner's limit on optimization calls leaves none for this request",
                                 *delivered("candidate-1")])
        self.assertEqual(self.decided, [("deliver", "no_executed_failures", None)])
        refused = [step for step in advice.recorded(read_state(self.config)) if "attempt" in step][-1]
        self.assertEqual((refused["mode"], refused["rejected"]), ("task_optimization", "integration_rejected"))
        # Neither the refused optimization nor the limit on them is a repair stop.
        self.assertEqual(self.events("repair_stopped"), [])
        result = execution._read(Path(self.config["job_dir"]) / "public.json")["result"]
        self.assertIsNone(result["rewrite_progress"].get("stop_reason"))
        self.assertEqual(ended, "completed_with_gaps")  # installation is not configured

    def test_an_optimization_that_breaks_behavior_restores_the_accepted_candidate_and_the_next_one_hears_why(self):
        # The second optimization writes other files than the first candidate's: identical files keep the verdicts
        # observed on them (ledger.current).
        self.body_runner([fixture.GOOD, fixture.BAD, fixture.GOOD + "# the second optimization\n"])
        # The agent optimizes the accepted candidate, the policy undoes the optimization that broke it, and the
        # agent optimizes the restored candidate.
        taken, ended = self.optimizing(2, max_attempts=4, max_optimization_attempts=3)
        self.assertEqual(self.decided, [("restore", "restoring_accepted_candidate", None),
                                        ("deliver", "no_executed_failures", None)])
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, OPTIMIZE, SAVE, COMPARE,
                                 ("restore_candidate", {"candidate_id": "candidate-1"}), OPTIMIZE, SAVE, COMPARE,
                                 *delivered("candidate-4")])
        self.assertEqual(self.candidates()[2][1:], ("restore", "restore", "restoring_accepted_candidate"))
        self.assertEqual(self.events("repair_stopped"), [])  # restoring the accepted candidate is no stop
        # The third author is told what the reverted optimization broke.
        seen = json.loads((Path(self.config["job_dir"]) / "authoring/.nanolize-rewrite/seen-3.json").read_text())[
            "repair_strategy"]
        self.assertEqual(([item["id"] for item in seen["reverted_failures"]],
                          seen["previous_optimization_reverted"], seen["accepted_candidate_available"]),
                         (["check-1"], True, True))
        policy = advice.policy_progress(read_state(self.config))
        self.assertEqual([(item["attempt"], item["reason"]) for item in policy["failed_optimizations"]],
                         [(2, "behavior_not_accepted")])
        shown = execution._read(Path(self.config["job_dir"]) / "public.json")["result"]["rewrite_progress"]
        self.assertEqual((shown["failed_optimizations"], shown["accepted_candidate_available"]), (1, True))
        self.assertEqual(ended, "completed_with_gaps")  # installation is not configured


class RejectedOutputStepTests(NextJobs, unittest.TestCase):
    def test_refused_output_below_the_limit_is_tried_again_and_the_next_author_hears_why(self):
        self.scripted_runner(["tests", "good"])  # the first drafts carry a test file integration refuses
        taken, ended, _ = self.scenario()
        self.assertEqual(self.decided, [("initial", "retrying_rejected_output", None),
                                        ("deliver", "no_executed_failures", None)])
        self.assertEqual(taken, [AUTHOR, SAVE, AUTHOR, SAVE, COMPARE, *delivered("candidate-2")])
        seen = json.loads((Path(self.config["job_dir"]) / "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual(seen["rejected_output"]["attempt"], 1)
        self.assertEqual(ended, "completed_with_gaps")

    def test_refused_output_at_the_limit_delivers_the_last_verified_candidate(self):
        self.scripted_runner(["bad", "tests"])
        taken, ended, _ = self.scenario(max_attempts=2)
        self.assertEqual(self.decided, [("behavior_repair", "retrying_failed_checks", None),
                                        ("deliver", "attempt_limit_reached", "attempt_limit_reached")])
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, REPAIR, SAVE, *delivered("candidate-1")])
        self.assertEqual(execution._read(Path(self.config["job_dir"]) / "public.json")["result"]["candidate"],
                         "candidate-1")
        # No restore applied the stop, so the delivery announces it.
        self.assertEqual([event["codes"] for event in self.events("repair_stopped")], [["attempt_limit_reached"]])
        self.assertEqual(ended, "delivered_with_failures")

    def test_refused_output_with_nothing_to_deliver_and_no_attempt_left_stops_the_job(self):
        self.scripted_runner(["nothing"])
        taken, ended, fixed_ended = self.scenario(max_attempts=1)
        self.assertEqual(self.decided, [("fail", "attempt_limit_reached", None)])
        self.assertEqual(taken, [AUTHOR, ("stop", "RejectedOutputLimit")])
        self.assertEqual((type(ended), ended.reason), (execution.RejectedOutputLimit, "runner_failed_without_output"))
        self.assertIsInstance(fixed_ended, execution.RejectedOutputLimit)

    def test_without_time_for_an_author_call_and_nothing_to_deliver_the_job_stops(self):
        self.scripted_runner(["nothing"])
        with patch.object(execution, "_author_time_left", lambda config: False):
            taken, ended, fixed_ended = self.scenario()
        self.assertEqual(self.decided, [("fail", "time_exhausted", None)])
        # The final set's author call refuses to start without time, so none is made.
        self.assertEqual(taken, [("stop", "JobBudgetExceeded")])
        self.assertEqual((type(ended), type(fixed_ended)), (execution.JobBudgetExceeded,) * 2)

    def test_output_refused_again_and_again_pauses_the_job_and_a_resume_calls_the_author_once_more(self):
        self.scripted_runner(["nothing"])  # no attempt limit: the fixture's default
        taken, ended, fixed_ended = self.scenario()
        self.assertEqual(self.decided, [("initial", "retrying_rejected_output", None)] * 2
                         + [("pause", advice.PAUSE, None)])
        self.assertEqual(taken, [AUTHOR] * 3 + [("stop", "RunnerOutputRejected")])
        self.assertEqual((ended.reason, type(fixed_ended)), ("runner_failed_without_output",
                                                             execution.RunnerOutputRejected))
        # A resume is a new session: the advice calls the author once more, and pauses again.
        taken, decisions, ended = self.drive(self.config, session="resume")
        self.assertEqual(taken, [AUTHOR, ("stop", "RunnerOutputRejected")])
        self.assertEqual(decisions, [("initial", "retrying_rejected_output", None), ("pause", advice.PAUSE, None)])

    def test_an_unavailable_runner_stops_the_job_in_its_author_call_and_a_resume_calls_it_again(self):
        self.scripted_runner(["limit"])
        taken, ended, fixed_ended = self.scenario(equal=False, max_attempts=3)
        # The fixed job's adopted decision paused it after the refused call; a controller job's run_agent stops it.
        self.assertEqual((self.decided, self.fixed), ([], [("pause", advice.PAUSE, None)]))
        self.assertEqual(taken, [AUTHOR, ("raised", "RunnerOutputRejected")])
        self.assertEqual((ended.reason, fixed_ended.reason), ("runner_unavailable", "runner_unavailable"))
        self.scripted_runner(["good"])  # the runner can run again
        taken, decisions, ended = self.drive(self.config, session="resume")
        self.assertEqual(decisions, [("initial", "retrying_rejected_output", None),
                                     ("deliver", "no_executed_failures", None)])
        self.assertEqual(taken, [AUTHOR, SAVE, COMPARE, *delivered("candidate-2")])
        self.assertEqual(ended, "completed_with_gaps")


class ProgressCheckTests(NextJobs, unittest.TestCase):
    wait = fixture.ExecutionTests.wait

    def test_changed_progress_is_refused_before_a_tool_or_its_requirements_and_recovery_heals_it(self):
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy), "next")
        self.freeze(config)
        path = Path(config["job_dir"]) / rewrite_stages.STATE
        sealed = execution._read(path)
        execution._save(path, {**sealed, "author_attempts": 7})
        lines = len(read_journal(config["job_dir"]))
        # No strategy decides from it, not even that the job is done (which runs no tool).
        with patch.object(strategies, "load", return_value=SimpleNamespace(next_step=lambda state: DONE)):
            for advance in (lambda: job_runner._advance(config, hold=False), lambda: job_runner.step(config)):
                with self.assertRaises(execution.ProgressChanged):
                    advance()
        # deliver would be blocked (there is no candidate); the changed progress is found first.
        with self.assertRaisesRegex(execution.ProgressChanged, "differs from the progress its last checkpoint"):
            invoke(config, "deliver", {"reason": "Nothing to deliver"})
        self.assertEqual(len(read_journal(config["job_dir"])), lines)  # raised, with no line of its own
        execution._recover_checkpoint(config)
        self.assertEqual(execution._read(path), sealed)
        self.assertEqual(invoke(config, "deliver", {"reason": "Nothing to deliver"})["outcome"], "blocked")

    def test_a_worker_whose_progress_changed_between_two_steps_stops_resumable_and_a_resume_heals_it(self):
        # An owner delivery check that changes the job's progress once, while the job runs it.
        marker = self.base / "tampered"
        code = ("import json, pathlib, sys\nmarker = pathlib.Path(" + repr(str(marker)) + ")\n"
                "if not marker.exists():\n    marker.write_text('1')\n"
                "    path = pathlib.Path(sys.argv[1]) / 'rewrite-progress.json'\n"
                "    progress = json.loads(path.read_text()); progress['restorations'] += 1\n"
                "    path.write_text(json.dumps(progress))\n")
        checks = [{"name": "tamper", "sandbox": "none", "argv": [sys.executable, "-c", code, "{job_dir}"]}]  # as the account
        # A controller that never answers: today's controller job takes the fixed steps in a real worker.
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": [
            sys.executable, "-c", "pass"]}, candidate_checks=checks)
        job = controller.submit(self.selection(controller), "worker")
        stopped = self.wait(controller, job, timeout=180)
        self.assertEqual((stopped["status"], stopped["resume_available"]), ("failed", True), stopped)
        self.assertIn("progress changed outside its steps", stopped["error"])
        self.assertEqual(execution._read(self.private(job, "failure.json"))["type"], "ProgressChanged")
        resumed = self.wait(controller, controller.resume(job["job_id"]), timeout=180)
        self.assertEqual(resumed["status"], "completed_with_gaps", resumed)


class UnnamedCandidateTests(next_candidates.NextJob, unittest.TestCase):
    """Decision 79 (advice.recorded): a candidate whose worker sealed it and died before the call's journal line, which
    no line names, is the attempt its number makes it."""

    def test_a_later_candidate_stays_the_newest_attempt_after_a_save_killed_before_its_line(self):
        # Before, a candidate no line names counted after every one the journal names, and attempt() dropped those (an
        # attempt recovery undid runs again under its number): once the resumed job saved a repair, the advice still
        # read candidate-1 as the newest attempt and advised repairing it, while the job held candidate-2.
        self.start(max_attempts=5)
        self.assertEqual(self.call("run_agent", instructions="bad")["outcome"], "completed")
        original = job_tools._append

        def append(job_dir, entry):  # the worker dies once the save sealed its checkpoint, before the call's line
            if entry.get("kind") == "op" and entry.get("tool") == "save_candidate":
                raise fixture.Crash("killed before the op line")
            return original(job_dir, entry)
        with patch.object(job_tools, "_append", append), self.assertRaises(fixture.Crash):
            invoke(self.config, "save_candidate", {"reason": "The first implementation"})
        execution._recover_checkpoint(self.config)
        begin_session(self.job_dir, "resume")
        state = read_state(self.config)
        self.assertNotIn("candidate-1", {item["id"] for item in ledger.index(state.history)})  # no line names it
        self.assertEqual((ledger.candidate(state), advice.advise(state)["next"]["action"]), ("candidate-1", "verify"))
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(self.call("run_agent", role="repair", instructions="good")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="The repair")["outcome"], "done")
        state = read_state(self.config)
        self.assertEqual([step["candidate"] for step in advice.recorded(state) if "attempt" in step],
                         ["candidate-1", "candidate-2"])
        self.assertEqual({key: advice.advise(state)["next"][key] for key in ("action", "candidate")},
                         {"action": "verify", "candidate": "candidate-2"})
        # The advice's own steps from here verify candidate-2 and deliver it.
        taken = []
        for _ in range(STEPS):
            state = read_state(self.config)
            step = advice.step(state)
            if not isinstance(step, Step):
                break
            step = advice.taken(state, step)
            taken.append(step.tool)
            invoke(self.config, step.tool, step.params, caller=fixed.CALLER)
        self.assertEqual((set(taken[:-2]), taken[-2:]), ({"compare_behavior"}, ["select_candidate", "deliver"]))
        self.assertEqual(ledger.head(read_state(self.config).progress)["selected"]["id"], "candidate-2")


class LedgerRuleTests(unittest.TestCase):
    """The ledger's rules the advice reads by, on a bare controller job (see test_job_candidates)."""
    setUp = candidates.BindingTests.setUp
    state = candidates.BindingTests.state
    observe = candidates.BindingTests.observe

    def test_evidence_is_what_an_operation_that_returned_observed(self):
        current = ledger.binding(self.state())
        self.observe("verification", {"round": 1}, current)
        for status in ("error", "stopped"):  # it saved an observation, then raised
            _append(self.job, {**tools.op("compare_behavior", status=status), "started_at": "t",
                               "candidate": "candidate-2", "artifacts": [ledger.put(self.job, "verification", {})],
                               "binding": current})
        self.assertEqual(ledger.latest(self.state(), "verification")[1], {"round": 1})
        # By candidate: the newest observation of a candidate the job has left, whatever its binding.
        self.observe("verification", {"round": 2}, {**current, "environment": "0" * 64})
        self.assertEqual(ledger.latest(self.state("candidate-3"), "verification", "candidate-2")[1], {"round": 2})
        self.assertEqual(ledger.latest(self.state("candidate-3"), "verification", "candidate-1"), (None, None))

    def test_a_controller_job_excuses_no_changed_progress(self):
        sealed = {"phase": "initial", "author_attempts": 1, "run": {**candidates.HEAD, "candidate": "candidate-1"}}

        def job(strategy, ops):
            made = tools.state("edited", 1, ops, config={**self.config, "strategy": strategy},
                               progress={**sealed, "author_attempts": 999})
            return tools.JobState(made.config, {**made.checkpoint, "progress": sealed}, made.progress, made.ops,
                                  made.history, 1)
        # Not even after the steps that leave progress for a later step to seal in the fixed pipeline: the
        # controller's tools seal everything they change (a fixed job is never checked).
        adopted = tools.op("evaluate_acceptance", "behavior_repair", params={"adopt": True})
        for ops in ([adopted], [tools.op("deliver", "succeeded")],
                    [tools.op("run_agent", "rejected", attempt=2)], [tools.op("save_candidate", "rejected", attempt=2)]):
            with self.assertRaises(execution.ProgressChanged):
                ledger.check_progress(job({"name": "controller"}, ops))
            ledger.check_progress(job({"name": "fixed"}, ops))


class StepTests(unittest.TestCase):
    """advice.step on a sealed job of the final set, for each advice (advise is given)."""
    CHECKS = [{"name": "a", "argv": ["true"]}, {"name": "b", "argv": ["true"]}]

    def step(self, advised=None, rows=(), selected=None, unusable=(), ops=(), **progress):
        run = {**candidates.HEAD, "candidate": "candidate-2", "selected": selected and {"id": selected, "reason": "r"},
               **progress.pop("run", {})}
        state = tools.state("edited", progress.pop("attempt", 2), ops=ops, config={
            "job_dir": "/nonexistent", "strategy": {"name": "controller"},
            "candidate_checks": self.CHECKS}, progress={"run": run, **progress})
        given = {"next": {"stop_reason": None, "candidate": "candidate-2", **(advised or {})},
                 "candidates": [{"candidate": "candidate-2", "scope": "full", **row} for row in rows] or
                 [{"candidate": "candidate-2", "scope": "full"}]}
        with patch.object(advice, "advise", return_value=given), \
                patch.object(advice, "unusable", return_value=list(unusable)):
            chosen = advice.step(state)
        if isinstance(chosen, Step):
            self.assertEqual(chosen.caller, "strategy:fixed")
            return chosen.tool, chosen.params
        return chosen

    def test_an_author_mode_is_an_author_call_with_its_role_and_its_drafts_are_saved_once(self):
        for mode, role in (("initial", "implement"), ("behavior_repair", "repair"), ("delivery_repair", "repair"),
                           ("task_optimization", "optimize")):
            self.assertEqual(self.step({"action": mode, "reason": "r"}), ("run_agent", {"role": role}))
        made = {"attempt": 3, "mode": "behavior_repair", "status": "failed"}
        self.assertEqual(self.step(author_call=made), ("save_candidate", {
            "reason": "The drafts of the behavior_repair author call"}))
        # Saved or refused (a checkpoint took its number), or never finished: the advice decides.
        for call, attempt in ((made, 3), ({**made, "status": "running"}, 2)):
            self.assertEqual(self.step({"action": "initial", "reason": "r"}, author_call=call, attempt=attempt),
                             ("run_agent", {"role": "implement"}))
        self.assertIs(self.step(run={"delivered": True}), DONE)

    def test_an_unusable_sealed_baseline_stops_the_job_once_it_compared_unless_it_was_delivered(self):
        initial, problems = {"action": "initial", "reason": "r"}, ["no stable output"]
        # Before the first full comparison has returned the job goes on (here to the first author call): no
        # controller round is held until then, so nobody could override the stop, and the seal kept the
        # baseline's problems as a gap. Before: the stop came right after the seal.
        screen = tools.op("compare_behavior", "checks_passed", scope="targeted")
        refused = tools.op("compare_behavior", "blocked", status="blocked", scope="full")
        for ops in ((), [screen], [refused]):
            self.assertEqual(self.step(initial, unusable=problems, ops=ops), ("run_agent", {"role": "implement"}), ops)
        # Once one is on record (passed or not) the stop is back, before every other step, and it is the
        # agent's to override.
        for outcome in ("checks_passed", "regressed"):
            compared = [tools.op("compare_behavior", outcome, scope="full")]
            stopped = self.step(initial, unusable=problems, ops=compared)
            self.assertIsInstance(stopped, Stop, outcome)
            self.assertIsInstance(stopped.error, execution.BaselineUnusable)
            self.assertEqual((str(stopped.error), stopped.overridable), ("no stable output", True))
        # A delivered job never stops for it, compared or not.
        for ops in ((), [tools.COMPARED]):
            self.assertIs(self.step(run={"delivered": True}, unusable=problems, ops=ops), DONE)

    def test_missing_evidence_is_observed_by_its_own_tool(self):
        verify = {"action": "verify", "reason": "evidence_missing"}
        self.assertEqual(self.step({**verify, "missing": ["checks", "verification"], "screen": None}),
                         ("run_checks", {"check_names": ["candidate-check-1", "candidate-check-2"]}))
        self.assertEqual(self.step({**verify, "missing": ["verification"], "screen": ["check-2"]}),
                         ("compare_behavior", {"check_names": ["check-2"]}))
        self.assertEqual(self.step({**verify, "missing": ["verification", "installation"], "screen": None}),
                         ("compare_behavior", {}))
        self.assertEqual(self.step({**verify, "missing": ["installation"], "screen": None}), ("check_installation", {}))

    def test_a_restore_carries_the_advice_reason_and_a_delivery_is_selected_then_made_on_a_full_comparison(self):
        self.assertEqual(self.step({"action": "restore_best", "reason": "repair_stalled", "restore": "candidate-1"}),
                         ("restore_candidate", {"candidate_id": "candidate-1", "reason": "repair_stalled"}))
        deliver = {"action": "deliver", "reason": "attempt_limit_reached"}
        self.assertEqual(self.step(deliver), ("select_candidate", {"candidate_id": "candidate-2",
                                                                   "reason": "attempt_limit_reached"}))
        self.assertEqual(self.step(deliver, selected="candidate-1")[0], "select_candidate")
        self.assertEqual(self.step(deliver, selected="candidate-2"), ("deliver", {"reason": "attempt_limit_reached"}))
        self.assertEqual(self.step(deliver, [{"scope": "targeted"}], selected="candidate-2"), ("compare_behavior", {}))
        unsafe = self.step({"action": "deliver", "reason": "frozen_evidence_changed"}, selected="candidate-2")
        self.assertIsInstance(unsafe.error, execution.CheckpointInvalid)

    def test_failing_and_pausing_are_stops(self):
        limit = self.step({"action": "fail", "reason": "attempt_limit_reached", "rejected": "integration_rejected"})
        self.assertEqual((type(limit.error), limit.error.reason),
                         (execution.RejectedOutputLimit, "integration_rejected"))
        self.assertIs(type(self.step({"action": "fail", "reason": "time_exhausted"}).error), execution.JobBudgetExceeded)
        paused = self.step({"action": "pause", "reason": advice.PAUSE, "rejected": "runner_failed_without_output"},
                           consecutive_rejections=3)
        self.assertEqual((type(paused.error), paused.error.reason),
                         (execution.RunnerOutputRejected, "runner_failed_without_output"))
        self.assertIn("rejected 3 times in a row", str(paused.error))

    def test_no_job_has_decide_next(self):  # the fixed strategy adopts the advice (evaluate_acceptance(adopt=true))
        self.assertIsNone(job_tools.lookup("decide_next"))

    def test_a_refused_optimization_counts_as_a_failed_one(self):
        steps = [scripted.attempt(1, "initial"),
                 scripted.attempt(2, "task_optimization", rejected="integration_rejected")]
        progress = advice.replay({"job_dir": "/nonexistent", "max_attempts": None, "max_optimization_attempts": 2},
                                 scripted.PLAN, steps)[0]
        self.assertEqual(progress["failed_optimizations"], [{"attempt": 2, "phase": "task_optimization",
                                                             "reason": "rejected_output", "failed_checks": []}])


if __name__ == "__main__":
    unittest.main()
