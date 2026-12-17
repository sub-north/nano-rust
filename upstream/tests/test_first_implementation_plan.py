# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In parallel mode the controller decides how the first implementation is cut, and what a draft job
does while its main job still freezes the contract.

A controller job's agent is not asked before the first full comparison (tests/test_first_comparison.py).
While the owner's parallel mode is on, two decisions are the agent's earlier, both after the seal
(strategies.advice.planned, strategies.controller.admission):

- a round is held before every author call the mainline would make for the first implementation, so the
  agent says which scopes are written at once and in how many calls; without a usable answer the
  mainline's layers are what happens (tests/test_parallel_mainline.py);
- a pair's draft job does not end with its first implementation: it compares it with the original's own
  checks and repairs what fails, its agent asked as in any job, until its main job has sealed, the
  candidate passes or the advice stops; then finish_draft hands the current candidate over.

Before, the mainline cut every first implementation by its layers and no agent was asked, and a draft
job ended as soon as its first implementation was saved, however long its main job still froze.

Where such a draft job meets what came after it was written:

- the owner's limit on behavior repairs (max_behavior_repairs, tests/test_repair_limit.py) is each job's
  own count: at the limit a draft job restores its best candidate and ends where a single job would
  restore it and deliver, and its main job still has the whole limit;
- with performance acceptance on, a draft job whose candidate passes its comparison ends there: it froze
  no performance contract and measures nothing, so its advice asks for no compare_performance step (one
  could only record that there is no contract);
  and its agent is told of no contract and shown no such tool.
"""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_loop as loop
import test_pair_jobs as pairs
from test_parallel_mainline import Job, SWITCHED_ON, scoped

from nanolize import execution, pair, performance, prompts, run_dashboard, run_flow, scopes
from nanolize.job_tools import acceptance, invoke, ledger, read_journal, read_state
from nanolize.strategies import Step, Stop, advice, controller, fixed

MAINLINE, AGENT = fixed.CALLER, controller.CALLER
SHAPE = scoped((), (1,), (1,), (2, 3))  # three layers: scope-1, then scope-2 and scope-3, then scope-4
# What a round's context holds only for the two decisions the mode gives the agent early (controller._plan), and
# for the mode itself.
SECTIONS = {"parallel", "first_implementation", "draft_job"}
PERFORMANCE = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}  # an owner's performance acceptance
# What a repair call beyond the owner's limit of one behavior repair is refused with (job_tools.authoring.spend).
SPENT = "The owner's limit on behavior repairs does not allow this request: it needs 1, 0 are left (1 of 1 used)"


def answer(calls, follow=None):
    """A controller's answer as its run returns it: ``calls`` (tool, params) and what it delegates."""
    return {"status": "completed", "usage": {"total_tokens": 10}, "result": {
        "calls": [{"tool": tool, "arguments_json": json.dumps(params), "request_id": None, "background": None}
                  for tool, params in calls], "reason": "test", **({"follow": follow} if follow else {})}}


class PlanTests(loop.Loop, unittest.TestCase):
    ROUNDS_FROM_START = False  # under the rule of the first comparison (test_execution.ExecutionTests.setUp)
    selection = Job.selection
    author = Job.author

    def begin(self, shape=SHAPE):
        self.author()
        self.enterContext(patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(shape)))

    def authors(self):
        """(tool, caller, the scopes it named) of every author call of the job."""
        return [(entry["tool"], entry["caller"],
                 [item.get("scope") for item in entry["params"].get("requests") or [entry["params"]]])
                for entry in self.ops() if entry["tool"] in advice.AUTHORS]

    def test_the_agent_is_asked_before_the_first_author_call_and_its_cut_is_what_is_written(self):
        self.begin()
        everything = ("run_parallel_agents", {"group": "split", "reason": "Every scope at once", "requests": [
            {"role": "implement", "scope": "scope-" + str(number)} for number in (1, 2, 3, 4)]})
        result = self.drive(loop.rounds(answer([everything], {"until": "verify", "max_steps": 10})),
                            policy={"parallel": SWITCHED_ON})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        first = self.contexts[0]
        # The first round comes after the seal and before any author: the mainline's step is its first layer.
        self.assertEqual((first["round"], first["advice"]["step"]),
                         (1, {"tool": "run_agent", "params": {"role": "implement", "scope": "scope-1"}}))
        # What each way of writing the four scopes would take (scopes.ways): this job's owner keeps the layers.
        ways = first["first_implementation"].pop("ways")
        self.assertEqual([(way["way"], way["groups"], way["minutes"], way.get("mainline", False)) for way in ways], [
            ("layers", [["scope-1"], ["scope-2", "scope-3"], ["scope-4"]], 45, True),
            ("one", [["scope-1", "scope-2", "scope-3", "scope-4"]], 15, False),
            ("two", [["scope-1"], ["scope-2", "scope-3", "scope-4"]], 30, False)])
        self.assertEqual(first["first_implementation"], {
            "written": [], "layered": True, "left": [["scope-1"], ["scope-2", "scope-3"], ["scope-4"]], "sessions": []})
        self.assertTrue(all(entry["caller"] == MAINLINE for entry in self.ops()[:len(loop.MAINLINE)]))  # the freeze
        # One group wrote the four scopes of three layers; the mainline wrote none and compared what it held.
        self.assertEqual(self.authors(), [("run_parallel_agents", AGENT, ["scope-1", "scope-2", "scope-3", "scope-4"])])
        compared = [entry for entry in self.ops() if entry["tool"] == "compare_behavior"]
        self.assertEqual((compared[0]["caller"], compared[0]["ref"].get("follow")), (AGENT, 1))  # its delegation's step
        # After the comparison the context is what it is in any round of the mode.
        self.assertNotIn("first_implementation", self.contexts[1])
        self.assertEqual(set(self.contexts[1]["parallel"]), {"enabled", "max_agents", "speculation", "widen", "layers",
                                                               "groups", "speculate_groups"})

    def test_an_agent_that_does_not_answer_leaves_the_mainlines_layers(self):
        self.begin()
        result = self.drive(loop.rounds(None), policy={"parallel": SWITCHED_ON})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        self.assertEqual(self.outcomes()[0], "unavailable")
        self.assertEqual(self.authors()[0], ("run_agent", MAINLINE, ["scope-1"]))
        # Asked again before the next layer, it took the mainline's step; every scope was written once.
        self.assertEqual([(tool, scopes_) for tool, _, scopes_ in self.authors()],
                         [("run_agent", ["scope-1"]), ("run_parallel_agents", ["scope-2", "scope-3"]),
                          ("run_agent", ["scope-4"])])
        second = self.contexts[1]["first_implementation"]
        self.assertEqual((second["written"], second["left"]), (["scope-1"], [["scope-2", "scope-3"], ["scope-4"]]))
        # How long the session that ended took is there to plan the next calls with.
        self.assertEqual([(item["role"], item["scope"], item["outcome"]) for item in second["sessions"]],
                         [("implement", "scope-1", "completed")])
        self.assertIsInstance(second["sessions"][0]["seconds"], float)

    def test_in_the_modes_default_the_context_lists_the_mainlines_groups_and_counts_the_ways_with_the_owners_sessions(self):
        # The mode as its owner switches it on (the mainline writes groups, not layers), two authors at a time, and
        # a chain of four scopes. Before, the one test that read ``left`` and ``ways`` had an owner who keeps the
        # layers and four scopes that take as long with four sessions as with eight: nothing held that ``left`` is
        # the mainline's groups, or that the minutes are counted with the sessions the owner allows.
        names = ["scope-" + str(number) for number in (1, 2, 3, 4)]
        self.begin(scoped((), (1,), (2,), (3,)))
        result = self.drive(loop.rounds(None), policy={"parallel": {"enabled": True, "widen": False, "max_agents": 2}})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        first = self.contexts[0]
        # With two sessions one group of four scopes takes two sessions' time, and so do two groups of two, which
        # are the mainline's. (Counted with four sessions, one group takes 15 minutes and is the mainline's, and
        # every two groups take 30: the first of them, scope-1 and the three others, is then told.)
        ways = first["first_implementation"].pop("ways")
        self.assertEqual([(way["way"], way["groups"], way["minutes"], way.get("mainline", False)) for way in ways], [
            ("layers", [[name] for name in names], 60, False),
            ("one", [names], 30, False),
            ("two", [names[:2], names[2:]], 30, True)])
        # What is left to write is listed in those groups (the layers are one scope each), and the mainline's step
        # is the first of them.
        self.assertEqual(first["first_implementation"], {
            "written": [], "layered": True, "left": [names[:2], names[2:]], "sessions": []})
        self.assertEqual((first["advice"]["step"]["tool"],
                          [request["scope"] for request in first["advice"]["step"]["params"]["requests"]]),
                         ("run_parallel_agents", names[:2]))
        # The agent did not answer: the first group was the mainline's, and the round before the second one
        # lists the group that is left.
        self.assertEqual(self.authors()[0], ("run_parallel_agents", MAINLINE, names[:2]))
        self.assertEqual([(tool, scopes_) for tool, _, scopes_ in self.authors()],
                         [("run_parallel_agents", names[:2]), ("run_parallel_agents", names[2:])])
        second = self.contexts[1]["first_implementation"]
        self.assertEqual((second["written"], second["left"]), (names[:2], [names[2:]]))

    def test_part_of_the_selection_in_the_agents_calls_leaves_the_rest_to_the_layers(self):
        self.begin()
        some = ("run_parallel_agents", {"group": "split", "reason": "The first two layers at once", "requests": [
            {"role": "implement", "scope": "scope-" + str(number)} for number in (1, 2, 3)]})
        result = self.drive(loop.rounds(answer([some], {"until": "verify", "max_steps": 10})),
                            policy={"parallel": SWITCHED_ON})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        self.assertEqual(self.authors(), [("run_parallel_agents", AGENT, ["scope-1", "scope-2", "scope-3"]),
                                          ("run_agent", AGENT, ["scope-4"])])  # the delegation's step: the last layer

    def test_without_the_mode_no_round_is_held_before_the_first_comparison(self):
        self.begin()
        result = self.drive(loop.follow)
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        self.assertTrue(all(caller == MAINLINE for _, caller, _ in self.authors()), self.authors())
        self.assertEqual(self.contexts[0]["advice"]["step"]["tool"], "select_candidate")
        # No context of such a job has a section of the mode: it reads what it always did.
        self.assertEqual([SECTIONS & set(context) for context in self.contexts], [set()] * len(self.contexts))

    def test_a_round_is_held_only_before_an_author_call_and_never_before_the_seal(self):
        self.begin(scoped(()))
        result = self.drive(loop.follow, policy={"parallel": SWITCHED_ON})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        chosen = [(entry["tool"], entry["caller"]) for entry in self.ops()]
        self.assertEqual(chosen[:len(loop.MAINLINE)], [(name, MAINLINE) for name in loop.MAINLINE])
        # The author call was the agent's; the save and the comparison before its next round were the mainline's.
        self.assertEqual(chosen[len(loop.MAINLINE):len(loop.MAINLINE) + 3],
                         [("run_agent", AGENT), ("save_candidate", MAINLINE), ("compare_behavior", MAINLINE)])


class WaitingDraftTests(pairs.PairJobs, unittest.TestCase):
    ROUNDS_FROM_START = False
    MODE = {"parallel": {"enabled": True, "widen": False}}

    def next(self):
        return advice.step(read_state(self.draft))

    def take(self, config=None):
        """Take the next mainline step of the draft job (or of the job with ``config``); returns (tool, result)."""
        config = config or self.draft
        step = advice.step(read_state(config))
        return step.tool, invoke(config, step.tool, step.params, caller=step.caller)

    def announced(self):
        """The draft job's first event: what it says the job does."""
        return self.status(self.draft)["events"][0]["message"]

    def judged(self):
        """The owner turned performance acceptance on: each job's configuration holds the setting, a draft job's
        as it is made from its main job's (pair.draft_config keeps it). Only a main job's test design freezes a
        performance contract, so the draft job has none."""
        for config in (self.main, self.draft):
            config["performance"] = dict(PERFORMANCE)
            execution._save(Path(config["job_dir"]) / "config.json", config)
        made = pair.draft_config(self.main, self.draft["root"], self.draft["active_lock"])
        self.assertEqual((made["performance"], self.draft["performance"]), (PERFORMANCE, PERFORMANCE))
        self.assertFalse((Path(self.draft["job_dir"]) / performance.CONTRACT).exists())

    def sections(self, config):
        """The sections of the mode that a round's context of the job would hold now."""
        state = read_state(config)
        return SECTIONS & set(controller._context(state, advice.step(state), 1, 60.0, None))

    def compared(self, config=None):
        """The candidates the job compared with the original, in order."""
        return [entry["candidate"] for entry in self.ops(config or self.draft) if entry["tool"] == "compare_behavior"]

    def test_a_draft_job_compares_and_repairs_while_its_main_job_freezes(self):
        self.submit(policy=self.MODE)
        # Its first event says so (before: "... and stops. It designs no test, compares nothing and delivers nothing.").
        self.assertEqual(self.announced(), "The draft job of a pair: it writes the first implementation on a second "
                         "clone while its main job (" + self.main["job_id"] + ") freezes the contract, then compares it "
                         "with the original's own checks and repairs what fails, at the latest until its main job has "
                         "sealed. It designs no test and delivers nothing, and what it compares is no evidence.")
        self.frozen(self.draft)
        self.assertEqual(self.next(), Step("run_agent", {"role": "implement"}, caller=MAINLINE))
        # A first implementation that fails a check of the original's own.
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertFalse(pair.main_sealed(self.draft))
        tool, compared = self.take()  # before: finish_draft, and the job waited idle for its main job's seal
        self.assertEqual((tool, compared["outcome"]), ("compare_behavior", "regressed"))
        state = read_state(self.draft)
        repair = advice.step(state)
        self.assertEqual((repair.tool, repair.params), ("run_agent", {"role": "repair"}))
        self.assertIsNone(controller.admission(state, repair)[0])  # what is repaired is its agent's decision
        taken = []
        for _ in range(8):
            taken.append(self.take())
            if taken[-1][0] == "finish_draft":
                break
        self.assertEqual([tool for tool, _ in taken][:2], ["run_agent", "save_candidate"])
        self.assertEqual({tool for tool, _ in taken[2:-1]}, {"compare_behavior"})
        # The repaired candidate passes the draft job's comparison: the job ends and hands it over.
        self.assertEqual((taken[-1][1]["outcome"], taken[-1][1]["candidate_id"]), ("ready", "candidate-2"))
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")
        self.assertEqual(advice.step(read_state(self.draft)), "done")

    def test_the_main_jobs_seal_ends_the_draft_job_where_it_stands(self):
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        self.assertEqual(self.next().tool, "run_agent")  # a repair, while the main job has not sealed
        self.frozen(self.main)
        state = read_state(self.draft)
        self.assertTrue(pair.main_sealed(self.draft))
        end = advice.step(state)
        self.assertEqual(end, Step("finish_draft", caller=MAINLINE))
        # Not a step its agent chooses instead of, or one a batch of repairs holds up.
        self.assertTrue(advice.forced(state, end))
        self.assertFalse(controller._open(state, end))
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-1")
        imported = self.step(self.main, "import_draft")
        self.assertEqual((imported["outcome"], imported["candidate_id"]), ("imported", "candidate-1"))

    def test_a_main_job_that_sealed_first_is_handed_the_first_implementation_as_soon_as_it_is_saved(self):
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.frozen(self.main)
        self.assertEqual(self.take()[0], "run_agent")  # the first implementation is written all the same
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take(), ("finish_draft", {**pair.draft_ready(read_state(self.draft)), "outcome": "ready"}))
        self.assertEqual([entry["tool"] for entry in self.ops(self.draft) if entry["tool"] == "compare_behavior"], [])

    def test_without_the_mode_a_draft_job_ends_with_its_first_implementation_and_holds_no_round(self):
        self.submit()
        # What its first event has always said: the words of a job without the mode do not change with it.
        self.assertEqual(self.announced(), "The draft job of a pair: it writes the first implementation on a second "
                         "clone while its main job (" + self.main["job_id"] + ") freezes the contract, and stops. It "
                         "designs no test, compares nothing and delivers nothing.")
        self.frozen(self.draft)
        first = self.next()
        self.assertEqual(controller.admission(read_state(self.draft), first)[0], "draft_job")
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.next(), Step("finish_draft", caller=MAINLINE))

    def test_a_round_is_held_in_a_draft_job_before_its_author_calls_and_after_its_comparison(self):
        self.submit(policy=self.MODE)
        state = read_state(self.draft)
        self.assertEqual(controller.admission(state, advice.step(state))[0], "draft_job")  # its freeze is the mainline's
        self.frozen(self.draft)
        state = read_state(self.draft)
        self.assertIsNone(controller.admission(state, advice.step(state))[0])  # how the first implementation is cut
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        for tool in ("save_candidate", "compare_behavior"):
            state = read_state(self.draft)
            self.assertEqual(controller.admission(state, advice.step(state))[0], "before_first_comparison", tool)
            self.assertEqual(self.take()[0], tool)
        state = read_state(self.draft)
        self.assertIsNone(controller.admission(state, advice.step(state))[0])
        plan = controller._plan(state)
        self.assertEqual((set(plan), plan["draft_job"]["main_sealed"]), ({"draft_job"}, False))
        self.assertEqual([(item["role"], item["outcome"]) for item in plan["draft_job"]["sessions"]],
                         [("implement", "completed")])

    def test_a_draft_jobs_agent_may_end_it_and_is_shown_no_delivery(self):
        self.submit(policy=self.MODE)
        names = lambda config: {spec.name for spec in controller.visible_tools(config)}
        self.assertTrue("finish_draft" in names(self.draft) and not {"deliver", "select_candidate"} & names(self.draft))
        self.assertTrue({"deliver", "select_candidate"} <= names(self.main) and "finish_draft" not in names(self.main))
        calls, dropped, errors = controller.parse([{"tool": "deliver", "arguments_json": json.dumps({"reason": "x"}),
                                                    "request_id": None, "background": None}], self.draft)
        self.assertEqual((calls, dropped[0]["status"]), ([], "invalid"))
        self.assertIn("draft job of a pair", dropped[0]["reason"])

    def test_with_performance_acceptance_on_a_draft_job_ends_once_its_candidate_passes_and_measures_nothing(self):
        """Before, the advice asked such a draft job to measure the candidate that passed (verify, performance
        missing), as it asks any job that judges performance: one more round, and a compare_performance that could
        only record no_contract, before the job ended. Then the mainline read that advice as "passed"; now the
        advice itself misses no comparison in a draft job, which measures nothing (performance.measures)."""
        self.submit(policy=self.MODE)
        self.judged()
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        tool, compared = self.take()
        self.assertEqual((tool, compared["outcome"]), ("compare_behavior", "checks_passed"))
        state = read_state(self.draft)
        advised = advice.advise(state)["next"]
        # What a draft job without the option is advised: its controller reads of no comparison that is missing.
        self.assertEqual((advised["action"], "missing" in advised), ("deliver", False))
        end = advice.step(state)
        self.assertEqual(end, Step("finish_draft", caller=MAINLINE))
        self.assertTrue(advice.forced(state, end))  # as where the candidate passes without performance acceptance
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-1")
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")
        self.assertNotIn("compare_performance", [entry["tool"] for entry in self.ops(self.draft)])

    def test_with_performance_acceptance_on_a_failing_draft_is_still_compared_and_repaired(self):
        """Only the measurement is left out: the other evidence the advice misses is observed as before, and a
        repair's candidate that passes ends the job without one."""
        self.submit(policy=self.MODE)
        self.judged()
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        tool, compared = self.take()
        self.assertEqual((tool, compared["outcome"]), ("compare_behavior", "regressed"))
        self.assertEqual(self.next(), Step("run_agent", {"role": "repair"}, caller=MAINLINE))
        taken = []
        for _ in range(8):
            taken.append(self.take()[0])
            if taken[-1] == "finish_draft":
                break
        self.assertEqual((taken[:2], set(taken[2:-1]), taken[-1]),
                         (["run_agent", "save_candidate"], {"compare_behavior"}, "finish_draft"))
        self.assertEqual(pair.draft_ready(read_state(self.draft))["candidate_id"], "candidate-2")
        self.assertNotIn("compare_performance", [entry["tool"] for entry in self.ops(self.draft)])

    def test_with_performance_acceptance_on_a_draft_jobs_agent_is_told_of_no_contract_and_shown_no_measurement(self):
        """Before, the agent of such a draft job read what its main job's reads: job.performance, the guide's
        paragraph on performance (the benchmarks the designers froze, the count checks in a comparison's result,
        "once behavior is accepted, call compare_performance") and the tool. A draft job designs no test: it has no
        contract, no count check and nothing to measure, and its main job measures the imported candidate."""
        self.submit(policy=self.MODE)
        self.judged()
        self.frozen(self.draft)
        self.frozen(self.main)
        paragraph = prompts.text("controller.guide.performance")

        def round_of(config):
            """(the context, the prompt, the names of the tools table) of a round of the job now."""
            state = read_state(config)
            context = controller._context(state, advice.step(state), 1, 60.0, None)
            return context, controller._prompt(context), [item["name"] for item in context["tools"]]
        context, prompt, names = round_of(self.draft)
        self.assertNotIn("performance", context["job"])
        self.assertNotIn(paragraph, prompt)
        self.assertIn(prompts.text("controller.parallel"), prompt)  # where its agent reads what a draft job is
        self.assertEqual((len(names), "compare_performance" in names, "finish_draft" in names), (27, False, True))
        self.assertEqual(sorted(names), controller.answer_schema(self.draft)["properties"]["calls"]["items"]
                         ["properties"]["tool"]["enum"])
        # The main job of the same pair reads and is shown what any job with the setting is.
        context, prompt, names = round_of(self.main)
        self.assertEqual(context["job"]["performance"]["max_repairs"], PERFORMANCE["max_repairs"])
        self.assertIn(paragraph, prompt)
        self.assertEqual((len(names), "compare_performance" in names, "finish_draft" in names), (29, True, False))
        # By hand the tool is the registry's, in a draft job as anywhere: it answers that nothing was measured,
        # and why: a draft job holds no performance contract (said apart from "behavior is not accepted yet").
        measured = self.call(self.draft, "compare_performance")
        self.assertEqual((measured["outcome"], measured["reason"]), ("not_evaluated", "no_contract"))

    def test_without_the_mode_a_draft_job_with_performance_acceptance_is_what_it_was(self):
        self.submit()
        self.judged()
        # It holds no round, so no agent reads a context of it; what the tools table would hold is every such job's.
        self.assertEqual(controller.hidden_tools(self.draft), controller.HIDDEN_TOOLS)
        names = [[spec.name for spec in controller.visible_tools(config)] for config in (self.draft, self.main)]
        self.assertEqual((names[0], len(names[0]), "compare_performance" in names[0]), (names[1], 29, True))
        self.frozen(self.draft)
        self.assertEqual(controller.admission(read_state(self.draft), self.next())[0], "draft_job")
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[0], "finish_draft")
        self.assertEqual(self.compared(), [])

    def test_at_the_limit_on_behavior_repairs_a_draft_job_restores_its_best_candidate_and_ends(self):
        """Each job of a pair counts its own behavior repairs against the owner's limit. A single job at the limit
        restores the candidate that failed least and delivers it with what it fails (tests/test_repair_limit.py);
        a draft job restores it and ends, and its main job starts with the whole limit."""
        self.submit(policy=self.MODE, max_behavior_repairs=1)
        left = lambda config: controller._spare(read_state(config))["behavior_repairs_left"]
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        self.assertEqual((self.next().params, left(self.draft)), ({"role": "repair"}, 1))
        # The one repair the owner allows, as the job's agent calls it; it does not hold.
        repaired = invoke(self.draft, "run_agent", {"role": "repair", "instructions": "bad util"}, caller=AGENT)
        self.assertEqual((repaired["outcome"], repaired["mode"]), ("completed", "behavior_repair"))
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        state = read_state(self.draft)
        advised = advice.advise(state)["next"]
        self.assertEqual((advised["action"], advised["restore"], advised["stop_reason"]),
                         ("restore_best", "candidate-1", "repair_limit_reached"))
        self.assertEqual(left(self.draft), 0)
        # A repair past the limit is refused with the numbers, and charged to nobody.
        refused = invoke(self.draft, "run_agent", {"role": "repair"}, caller=AGENT)
        self.assertEqual((refused["outcome"], refused["reason"]), ("blocked", SPENT))
        progress = self.progress(self.draft)
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"]), (2, 1))
        # The restore comes first, a step the agent is asked before like any other; the end of the job is not.
        state = read_state(self.draft)
        restore = advice.step(state)
        self.assertEqual(restore, Step("restore_candidate", {"candidate_id": "candidate-1",
                                                             "reason": "repair_limit_reached"}, caller=MAINLINE))
        self.assertEqual((controller.admission(state, restore)[0], advice.forced(state, restore)), (None, False))
        self.assertEqual(self.take()[1]["outcome"], "done")
        state = read_state(self.draft)
        advised = advice.advise(state)["next"]
        self.assertEqual((advised["action"], advised["reason"]), ("deliver", "repair_limit_reached"))
        # A round's context builds at the limit in a draft job too: its acceptance names the repairs spent.
        gaps = {gap["gap"]: gap for gap in controller._acceptance(state)["gaps"]}
        self.assertEqual(gaps[acceptance.COMPARISON]["behavior_repairs"], {"used": 1, "max": 1})
        end = advice.step(state)
        self.assertEqual((end, advice.forced(state, end)), (Step("finish_draft", caller=MAINLINE), True))
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-3")  # the first candidate, restored
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")
        self.assertEqual(self.compared(), ["candidate-1", "candidate-2"])
        # The main job's count is its own: the import is one author attempt and no repair.
        self.frozen(self.main)
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")
        progress = self.progress(self.main)
        self.assertEqual((progress["author_attempts"], progress["repair_attempts"], left(self.main)), (1, 0, 1))
        self.assertEqual(self.progress(self.draft)["repair_attempts"], 1)
        # docs/job-tools.md says how a pair counts (Two jobs, Limits).
        document = Path(__file__).resolve().parents[1] / "docs" / "job-tools.md"
        document = " ".join(document.read_text(encoding="utf-8").split())
        self.assertIn("Every other limit is counted in each job by itself: its behavior repairs against the same "
                      "`max_behavior_repairs` (6 each by default", document)
        self.assertIn("Only the owner's token total is counted for the run.", document)

    def at_the_limit(self):
        """A draft job whose one allowed repair did no better: the advice restores the first candidate."""
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        repaired = invoke(self.draft, "run_agent", {"role": "repair", "instructions": "bad util"}, caller=AGENT)
        self.assertEqual((repaired["outcome"], repaired["mode"]), ("completed", "behavior_repair"))
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        return Step("restore_candidate", {"candidate_id": "candidate-1", "reason": "repair_limit_reached"},
                    caller=MAINLINE)

    def test_once_the_main_job_sealed_the_restore_before_the_end_is_taken_without_a_round(self):
        """Before, only the end of a draft job was taken whatever its agent chose. At the limit on behavior repairs
        the advice first restores the candidate that failed least, and a round was held before that restore also
        while the main job only waited for its import."""
        self.submit(policy=self.MODE, max_behavior_repairs=1)
        restore = self.at_the_limit()
        state = read_state(self.draft)
        # While the main job has not sealed, the restore is a step the agent is asked before, as in any job.
        self.assertEqual(advice.step(state), restore)
        self.assertEqual((advice.forced(state, restore), controller._open(state, restore),
                          controller.admission(state, restore)[0]), (False, True, None))
        self.frozen(self.main)
        state = read_state(self.draft)
        self.assertEqual(advice.step(state), restore)
        self.assertEqual((advice.forced(state, restore), controller._open(state, restore)), (True, False))
        with patch("nanolize.effort_runner.run_agent", side_effect=AssertionError("a round was held")):
            self.assertEqual((controller.peek(state), controller.next_step(state)), (restore, restore))
        self.assertEqual(self.take()[1]["outcome"], "done")
        state = read_state(self.draft)
        end = advice.step(state)
        self.assertEqual((end, advice.forced(state, end)), (Step("finish_draft", caller=MAINLINE), True))
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-3")
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")
        # Only a draft job's mainline has such a step: the same restore in its main job is the agent's to decide.
        self.assertFalse(advice.forced(read_state(self.main), restore))

    def test_a_batch_chosen_at_the_limit_does_not_hold_up_a_draft_job_whose_main_job_sealed(self):
        """The draft job as its worker runs it. Its agent repairs once, in vain; in the round at the limit the main
        job seals, and the agent answers with one more repair. Before, that call was refused and the same round
        was held again, and again, while the main job waited."""
        self.submit(policy=self.MODE, max_behavior_repairs=1)
        rounds = []

        def agent(role, workspace, prompt, schema, run_dir, *, config=None, guard=None):
            context = json.loads((Path(workspace) / "context.json").read_text())
            advised = context["advice"]["next"]
            rounds.append((advised["action"], advised["stop_reason"], context["draft_job"]["main_sealed"]))
            if advised["action"] == "initial":
                return answer([("run_agent", {"role": "implement", "instructions": "bad"})],
                              {"until": "verify", "max_steps": 6})
            repair = lambda words: [("run_agent", {"role": "repair", "instructions": words}),
                                    ("save_candidate", {"reason": "A repair"}), ("compare_behavior", {})]
            if advised["action"] == "behavior_repair":
                return answer(repair("bad util"))
            if not pair.main_sealed(self.draft):
                self.frozen(self.main)  # the main job seals while this round is held
            return answer(repair("good"))
        with patch("nanolize.effort_runner.run_agent", side_effect=agent):
            execution._pipeline(self.draft)
        # Three rounds, the last one begun before the seal: none after it.
        self.assertEqual(rounds, [("initial", None, False), ("behavior_repair", None, False),
                                  ("restore_best", "repair_limit_reached", False)])
        ops = [(entry["tool"], entry["caller"], entry["status"]) for entry in self.ops(self.draft)]
        # The repair past the limit is refused, the rest of that batch does not run, and the mainline restores and ends.
        self.assertEqual(ops[-5:], [("run_agent", AGENT, "blocked"), ("save_candidate", AGENT, "skipped"),
                                    ("compare_behavior", AGENT, "skipped"), ("restore_candidate", MAINLINE, "ok"),
                                    ("finish_draft", MAINLINE, "ok")])
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")
        self.assertEqual(pair.draft_ready(read_state(self.draft))["candidate_id"], "candidate-3")

    def test_a_repair_that_had_just_ended_when_the_main_job_sealed_is_saved_and_handed_over(self):
        """What the seal ends is the job where it stands, and where an author call has just ended that is with
        its drafts: they are saved first, a step before the advice that a batch still makes, and the new
        candidate is handed over without a comparison of this job's (the main job compares it in full)."""
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        repaired = invoke(self.draft, "run_agent", {"role": "repair"}, caller=AGENT)
        self.assertEqual((repaired["outcome"], repaired["mode"]), ("completed", "behavior_repair"))
        self.frozen(self.main)
        state = read_state(self.draft)
        save = advice.step(state)
        self.assertEqual((save.tool, advice.forced(state, save), controller._open(state, save)),
                         ("save_candidate", False, True))
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-2")
        self.assertEqual(self.next(), Step("finish_draft", caller=MAINLINE))
        self.assertEqual(self.take()[1]["candidate_id"], "candidate-2")
        self.assertEqual(self.compared(), ["candidate-1"])
        imported = self.step(self.main, "import_draft")
        self.assertEqual((imported["outcome"], imported["draft"]["candidate_id"]), ("imported", "candidate-2"))

    def test_in_the_mode_a_context_has_first_implementation_until_the_jobs_first_full_comparison(self):
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.assertEqual(self.sections(self.draft), SECTIONS)  # a draft job's rounds say that it is one, every time
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.sections(self.draft), SECTIONS)
        self.assertEqual(self.take()[0], "compare_behavior")
        self.assertEqual(self.sections(self.draft), {"parallel", "draft_job"})
        # The main job: no draft_job, and first_implementation until its own full comparison has returned.
        self.frozen(self.main)
        self.assertEqual(self.sections(self.main), {"parallel", "first_implementation"})
        self.assertEqual(self.take()[0], "finish_draft")
        self.assertEqual(self.take(self.main)[0], "import_draft")
        self.assertEqual(self.sections(self.main), {"parallel", "first_implementation"})
        tool, compared = self.take(self.main)
        self.assertEqual((tool, compared["scope"]), ("compare_behavior", "full"))
        self.assertEqual(self.sections(self.main), {"parallel"})

    def test_without_the_mode_no_context_of_either_job_has_a_section_of_it(self):
        self.submit()
        self.frozen(self.draft)
        self.assertEqual(self.sections(self.draft), set())
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.sections(self.draft), set())
        self.assertEqual(self.take()[0], "finish_draft")
        self.frozen(self.main)
        for tool in ("import_draft", "compare_behavior"):
            self.assertEqual(self.sections(self.main), set())
            self.assertEqual(self.take(self.main)[0], tool)
        self.assertEqual(self.sections(self.main), set())

    def test_the_run_page_draws_what_such_a_draft_job_did_and_counts_its_authors_tokens(self):
        """The page of the pair's run (run_dashboard._draft_view, run_flow.draft_flow) read a draft job as one
        that writes the first implementation and ends: its comparison and its repair were steps of a lap the
        page did not tell apart, what it used was shown nowhere, and the main job's tokens left out the draft
        job's authors, which the owner's limit counts (execution._tokens_used)."""
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[1]["outcome"], "regressed")
        self.assertEqual(self.take()[0], "run_agent")  # the repair
        (Path(self.draft["job_dir"]) / execution.AUTHOR_USAGE).write_text(json.dumps({"tokens": 700}) + "\n")
        (Path(self.main["job_dir"]) / execution.AUTHOR_USAGE).write_text(json.dumps({"tokens": 50}) + "\n")
        # A round the draft job's controller held, as its journal keeps it.
        from nanolize.job_tools import _append
        _append(Path(self.draft["job_dir"]), {
            "kind": "decision", "session": 1, "tool": "controller", "caller": AGENT, "status": "ok", "outcome": "applied",
            "result": {"round": 1, "outcome": "applied", "calls": [], "dropped": [], "tokens": 120}})

        def progress(config):
            job_dir = Path(config["job_dir"])
            return run_dashboard._job_progress(job_dir, config, read_journal(job_dir), running=True, status="running")
        record = self.status(self.draft)
        draft = run_flow.draft_flow({"job": record, "progress": progress(self.draft)},
                                    read_journal(Path(self.draft["job_dir"])), self.draft)
        tools = [item["tool"] for item in draft["steps"]]
        self.assertEqual(tools[-4:], ["run_agent", "save_candidate", "compare_behavior", "run_agent"])
        # The repair is a second lap of the draft job, and says so.
        laps = [(visit["stage"], visit["lap"]) for visit in draft["visits"]]
        self.assertEqual(laps[-3:], [("rewrite", 0), ("verify", 0), ("rewrite", 1)])
        self.assertEqual(draft["steps"][-1]["detail"]["role"], "repair")
        self.assertEqual((draft["used"]["author_calls"], draft["used"]["author_tokens"]), (2, 700))
        # The main job's tokens are what its limit counts: its own, and its draft job's authors' and controller's.
        counters = progress(self.main)["counters"]
        self.assertEqual((counters.get("author_tokens"), counters["draft_author_tokens"], counters["draft_controller_tokens"]),
                         (50, 700, 120))
        self.assertEqual((run_flow._used(progress(self.main))["tokens"], execution._tokens_used(self.main)), (870, 870))
        self.assertEqual(draft["used"]["controller_tokens"], 120)
        # A draft job counts its own.
        self.assertFalse({"draft_author_tokens", "draft_controller_tokens"} & set(progress(self.draft)["counters"]))

    def test_an_unstable_check_of_its_own_baseline_does_not_stop_a_draft_job(self):
        self.submit(policy=self.MODE)
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        self.assertEqual(self.take()[0], "save_candidate")
        self.assertEqual(self.take()[0], "compare_behavior")
        with patch.object(advice, "unusable", return_value=["a check that is no repeatable oracle"]):
            self.assertNotIsInstance(advice.step(read_state(self.draft)), Stop)


if __name__ == "__main__":
    unittest.main()
