# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fewer rounds without a decision, and a context that does not grow by what the agent wrote itself.

Rules of a controller job, each in a whole job driven in-process (test_next_loop.Loop) whose agent
is asked for the first time after the first full comparison, as every controller job's is:

- An instruction text the agent wrote for an author call is one line of the next round's context
  (controller._lean): its beginning and where the whole text is, history.jsonl of the round's
  workspace. Before, the context held each text whole up to three times, and one of them in every
  later round.
- A delegation takes the job's first behavior repair when its answer chose so (follow.repair);
  without it, and for every other repair, it stops and the agent decides, as before.
- While an optimization call could only be for size (advice.size_only), the context's budget shows
  no optimization attempt left, and the mainline makes no such call.
- Such a call is refused, with why and what would allow one.
"""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_auto_repair as repair
import test_flexible_conditions as conditions
import test_next_loop as loop
from test_flexible_conditions import answer, call, on

from nanolize import effort_runner, run_flow
from nanolize.job_tools import Refused, authoring, read_state
from nanolize.repair_policy import DEFAULT_MAX_OPTIMIZATION_ATTEMPTS
from nanolize.strategies import advice, controller

SAVE = {"reason": "The author's drafts"}


def delegate(until="deliver", repair=None, *calls, max_steps=None):
    """A round's receipt whose answer holds ``calls`` and delegates to the mainline up to ``until``;
    ``repair`` is the answer's follow.repair (None: the answer leaves it out, as one from before it)."""
    follow = {"until": until, "max_steps": max_steps, **({} if repair is None else {"repair": repair})}
    return {"status": "completed", "usage": {"total_tokens": 10},
            "result": {"calls": list(calls), "reason": "test", "follow": follow}}


def asked(*answers, then=loop.follow):
    """An agent that answers the n-th round it is asked with ``answers[n - 1]`` (a receipt, a list of
    calls, or a function of the context) and every later one with ``then``. A job's first round is
    the first one its agent answers: the steps before the first comparison leave no decision line."""
    seen = []

    def reply(context):
        seen.append(context["round"])
        item = answers[len(seen) - 1] if len(seen) <= len(answers) else then
        return item(context) if callable(item) else item
    return reply


class Lean(conditions.Conditions):
    ROUNDS_FROM_START = False  # these jobs run under the rule (test_execution.ExecutionTests.setUp lifts it for others)

    def followed(self, number):
        """(tool, status) of the steps the delegation of round ``number`` took, in order."""
        steps = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number
                 and "follow" in entry["ref"]]
        self.assertEqual([entry["ref"]["follow"] for entry in steps], list(range(1, len(steps) + 1)))
        return [(entry["tool"], entry["status"]) for entry in steps]

    def record(self, number):
        """The decision record of round ``number``."""
        return next(entry["result"] for entry in self.ops("decision") if entry["result"]["round"] == number)


class InstructionTextTests(Lean, unittest.TestCase):
    @staticmethod
    def text(name):
        """An instruction text near the 4,000 characters a call takes, in lines, as an agent writes one."""
        return ("Write " + name + " again.\n\n"
                + "\n".join("Step %d:  keep every falsy value the caller stored under its key." % number
                            for number in range(1, 59)))

    def test_an_instruction_text_is_one_line_of_the_context_and_whole_in_the_history(self):
        first, second, third = (self.text(name) for name in ("the lookup", "the export", "the defaults"))
        self.assertTrue(all(3800 < len(text) <= 4000 for text in (first, second, third)))
        sizes, lean = {}, controller._lean

        def measured(context):
            """controller._lean, and the context's size as the prompt's line before and after it."""
            made = lean(context)
            sizes[context["round"]] = (len(controller._line(context)), len(controller._line(made)))
            return made
        batch = answer(
            call("create_implementation_workspace", {"reason": "One way"}),
            call("create_implementation_workspace", {"reason": "Another way"}),
            call("run_workspace_agents", {"requests": [{"workspace_id": "$1.workspace_id", "instructions": first},
                                                       {"workspace_id": "$2.workspace_id", "instructions": second}]}),
            call("run_agent", {"role": "repair", "instructions": third}),
            call("save_candidate", SAVE, on(4, "completed")),
            call("compare_behavior", {}, on(5, "done")))
        with patch.object(controller, "_lean", side_effect=measured):
            result = self.drive(asked(batch), bodies=[repair.B4, loop.GOOD], max_attempts=4)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        before, after, later = self.contexts[:3]  # the round that wrote the texts, the next one, one more
        self.assertEqual(self.statuses(before["round"]), [
            ("create_implementation_workspace", "ok"), ("create_implementation_workspace", "ok"),
            ("run_workspace_agents", "ok"), ("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "ok")])
        results = {item["tool"]: item for item in after["last_results"]}
        batch_, own = results["run_workspace_agents"], results["run_agent"]
        # A request reaches its author with its line breaks and runs of spaces as one space each (authoring.guidance),
        # and a workspace's call is recorded with that text; the call's parameters keep what the agent wrote.
        told = [" ".join(text.split()) for text in (first, second)]
        shown = {
            "the call's parameters": ([request["instructions"] for request in batch_["params"]["requests"]],
                                      [controller._brief(text, batch_["id"]) for text in (first, second)]),
            "each request's result": ([item["instruction"] for item in batch_["result"]["calls"]],
                                      [controller._brief(text, batch_["id"]) for text in told]),
            "the workspaces' calls": ([item["calls"][-1]["instruction"] for item in after["workspaces"]["items"]],
                                      [controller._brief(text) for text in told]),
            "the job's own call": ([own["params"]["instructions"]], [controller._brief(third, own["id"])])}
        for place, (found, expected) in shown.items():
            with self.subTest(place=place):
                self.assertEqual(found, expected)
                for line in found:  # one line: the beginning, the length and where the whole text is
                    self.assertLessEqual(len(line), controller.INSTRUCTION + 130)
                    self.assertNotIn("\n", line)
                    self.assertIn("characters; the whole text is in history.jsonl", line)
        self.assertTrue(own["params"]["instructions"].startswith("Write the defaults again. Step 1: keep every "))
        self.assertTrue(own["params"]["instructions"].endswith(
            " [...] (" + str(len(third)) + " characters; the whole text is in history.jsonl, operation " + own["id"] + ")"))
        # A workspace's record names no operation: its line says whose call's parameters hold the text.
        self.assertTrue(after["workspaces"]["items"][0]["calls"][-1]["instruction"].endswith(
            " characters; the whole text is in history.jsonl, in the parameters of the controller's call that gave it)"))
        # The whole text is where the line says: in the parameters of its operation, in the round's history.jsonl.
        workspace = self.job_dir / "controller" / "{:04d}".format(after["round"]) / "workspace"
        history = {row["id"]: row for row in map(json.loads, (workspace / "history.jsonl").read_text().splitlines())}
        self.assertEqual(history[own["id"]]["params"]["instructions"], third)
        self.assertEqual([request["instructions"] for request in history[batch_["id"]]["params"]["requests"]],
                         [first, second])
        self.assertEqual(json.loads((workspace / "context.json").read_text()), after)  # the saved context is the lean one
        # Measured on this job: what the context was before the change and what it is now. The next round held a
        # whole text seven times (two of the three texts three times each), every later round the two of the
        # workspaces; the difference is exactly those texts, each against its line.
        def saved(*pairs):
            return sum(len(json.dumps(whole)) - len(json.dumps(line)) for whole, line in pairs)
        was, now = sizes[after["round"]]
        self.assertEqual(was - now, saved(*zip([first, second, *told, *told, third],
                                               [line for found, _ in shown.values() for line in found])))
        self.assertGreater(was - now, 24000)  # in one run: 53,985 characters before, 29,160 now
        was, now = sizes[later["round"]]
        self.assertEqual(was - now, saved(*zip(told, shown["the workspaces' calls"][0])))
        self.assertGreater(was - now, 6500)  # in one run: 31,373 characters before, 24,439 now
        # A text its line would not make shorter is shown as it is (one of at most INSTRUCTION characters, and one
        # little longer: before, a text of 201 characters came back as 276), and nothing but an author call's
        # text is cut.
        short = "Keep falsy values:\nzero, the empty text and false."
        whole = [short, "x" * controller.INSTRUCTION, "x" * (controller.INSTRUCTION + 1), "x " * (controller.INSTRUCTION // 2 + 30)]
        self.assertEqual([controller._brief(text, "op-1") for text in whole], whole)
        longer = "x" * (controller.INSTRUCTION + 100)
        self.assertEqual(controller._brief(longer, "op-1"), "x" * controller.INSTRUCTION + " [...] (" + str(len(longer))
                         + " characters; the whole text is in history.jsonl, operation op-1)")
        self.assertLess(len(controller._brief(longer, "op-1")), len(longer))
        looked = {"id": "op-9", "tool": "get_knowledge", "params": {"query": first}, "result": {"instruction": first}}
        self.assertEqual(controller._lean({"last_results": [looked]}), {"last_results": [looked]})


class FirstRepairTests(Lean, unittest.TestCase):
    def test_a_delegation_takes_the_jobs_first_behavior_repair_when_its_answer_chose_so(self):
        # Before: a delegation stopped before every repair, so a round was spent to start a repair whose
        # author reads the failed checks from the standard feedback anyway.
        result = self.drive(asked(delegate("deliver", True), then=lambda context: self.fail("asked again")),
                            bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.outcomes(), ["applied"])  # one round for the whole job, the first its agent is asked
        context = self.contexts[0]
        self.assertEqual((context["advice"]["next"]["action"], context["job"]["repair_attempts"]),
                         ("behavior_repair", 0))
        number = context["round"]
        self.assertEqual(self.record(number)["follow"], {"until": "deliver", "max_steps": None, "repair": True})
        steps = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number]
        self.assertEqual(self.followed(number), [("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "ok"),
                                                 ("select_candidate", "ok"), ("deliver", "ok")])
        # The mainline's repair: no instructions of the agent's, the failed checks in the standard feedback; then
        # its save and the comparison of what failed, as the mainline takes them (here both checks of the contract
        # failed, so the repair's screen is the full comparison), and the delivery the delegation went up to.
        called = steps[0]
        self.assertEqual((called["params"], called["caller"], called["ref"], called["result"]["mode"]),
                         ({"role": "repair"}, controller.CALLER, {"round": number, "follow": 1}, "behavior_repair"))
        seen = json.loads((self.job_dir / "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual((seen["controller_request"]["role"], seen["controller_request"]["instructions"]), ("repair", ""))
        self.assertTrue(seen["failed_obligations"])
        self.assertEqual((steps[2]["params"], steps[2]["result"]["scope"], steps[2]["outcome"]),
                         ({"check_names": ["check-1", "check-2"]}, "full", "checks_passed"))
        self.assertEqual((steps[4]["params"]["require"], steps[4]["outcome"]), ("best_reachable", "completed_with_gaps"))
        self.assertEqual(read_state(self.config).progress["repair_attempts"], 1)

    def test_without_it_and_for_any_later_repair_a_delegation_stops_and_the_agent_decides(self):
        mended = answer(call("run_agent", {"role": "repair"}), call("save_candidate", SAVE, on(1, "completed")),
                        call("compare_behavior", {}, on(2, "done")))
        result = self.drive(asked(delegate("deliver"), delegate("deliver", False),  # no repair: nothing changes
                                  delegate("deliver", True),   # the first repair, which does not hold
                                  delegate("deliver", True),   # the second is the agent's again
                                  mended, delegate("deliver"), then=lambda context: self.fail("asked again")),
                            bodies=[repair.B4, repair.B2, loop.GOOD], max_attempts=4)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        numbers = [context["round"] for context in self.contexts]
        self.assertEqual([self.followed(number) for number in numbers], [
            [], [],
            [("run_agent", "ok"), ("save_candidate", "ok"), ("compare_behavior", "ok")],  # its screen regressed
            [], [],
            [("select_candidate", "ok"), ("deliver", "ok")]])
        self.assertEqual([self.record(number).get("follow") for number in numbers[:4]], [
            {"until": "deliver", "max_steps": None}, {"until": "deliver", "max_steps": None},  # kept as they always were
            {"until": "deliver", "max_steps": None, "repair": True}, {"until": "deliver", "max_steps": None, "repair": True}])
        # Each next round reads how far the delegation went, and whether it was to take the first repair.
        self.assertEqual([context.get("follow") for context in self.contexts[1:5]], [
            {"round": numbers[0], "until": "deliver", "max_steps": 10, "steps": 0},
            {"round": numbers[1], "until": "deliver", "max_steps": 10, "steps": 0},
            {"round": numbers[2], "until": "deliver", "max_steps": 10, "steps": 3, "repair": True},
            {"round": numbers[3], "until": "deliver", "max_steps": 10, "steps": 0, "repair": True}])
        self.assertEqual([(context["advice"]["next"]["action"], context["job"]["repair_attempts"])
                          for context in self.contexts[:5]],
                         [("behavior_repair", 0)] * 3 + [("behavior_repair", 1)] * 2)
        self.assertEqual([entry["params"] for entry in self.ops() if entry["tool"] == "run_agent"][1:],
                         [{"role": "repair"}, {"role": "repair"}])
        state = read_state(self.config)
        effects = [controller._effect(state, self.record(number)) for number in numbers]
        self.assertEqual(effects, ["nothing", "nothing", "moved", "nothing", "moved", "moved"])

    def test_only_a_behavior_repair_of_a_job_that_made_none_is_the_first(self):
        fresh, repaired = (SimpleNamespace(progress={"repair_attempts": count}) for count in (0, 1))
        self.assertTrue(controller._first_repair(fresh, "behavior_repair"))
        self.assertTrue(controller._first_repair(SimpleNamespace(progress={}), "behavior_repair"))
        self.assertFalse(controller._first_repair(repaired, "behavior_repair"))
        for action in sorted(controller.DECISIONS - {"behavior_repair"}) + ["deliver", "verify", None]:
            with self.subTest(action=action):  # every other decision of the advice stays the agent's
                self.assertFalse(controller._first_repair(fresh, action))

    def test_the_answer_schema_takes_repair_and_an_answer_without_it_reads_as_before(self):
        form = {"status": "completed", "usage": {"total_tokens": 10}}

        def judged(follow):
            return controller._judged({**form, "result": {"calls": [], "reason": "x", "follow": follow}}, False)
        plain = {"until": "verify", "max_steps": 3}
        self.assertEqual([judged({**plain, **extra}).get("follow") for extra in ({}, {"repair": None}, {"repair": False})],
                         [plain] * 3)
        self.assertEqual(judged({**plain, "repair": True})["follow"], {**plain, "repair": True})
        for follow, wrong in (({**plain, "repair": "yes"}, "follow.repair is true, false or null"),
                              ({**plain, "repair": 1}, "follow.repair is true, false or null"),
                              ({**plain, "repairs": True}, "follow is null or an object with until and max_steps"),
                              ({"until": "verify", "repair": True}, "follow is null or an object with until and max_steps")):
            with self.subTest(follow=follow):
                verdict = judged(follow)
                self.assertEqual(verdict["outcome"], "invalid")
                self.assertIn(wrong, verdict["errors"][0])
                self.assertIsNotNone(controller._refused(form, verdict))  # corrected once, in its round
        # The schema: repair may be left out; a runner is handed it as required and may answer null, which reads
        # as left out (effort_runner.given and answered), so an API that enforces the schema takes it.
        schema = controller.answer_schema()
        self.assertEqual(schema["properties"]["follow"]["properties"]["repair"], {"type": "boolean"})
        self.assertEqual(schema["properties"]["follow"]["required"], ["until", "max_steps"])
        for follow in (plain, {**plain, "repair": True}, {**plain, "repair": False}):
            effort_runner._validate({"calls": [], "reason": "r", "follow": follow}, schema)
        with self.assertRaises(ValueError):
            effort_runner._validate({"calls": [], "reason": "r", "follow": {**plain, "repair": "yes"}}, schema)
        handed = effort_runner.given(schema)["properties"]["follow"]
        self.assertEqual((handed["required"], handed["properties"]["repair"]),
                         (["until", "max_steps", "repair"], {"type": ["boolean", "null"]}))
        strict = {"calls": [], "reason": "r", "follow": {**plain, "repair": None}}
        effort_runner._validate(strict, effort_runner.given(schema))
        self.assertEqual(effort_runner.answered(strict, schema)["follow"], plain)
        self.assertIn('"repair": true, false or null', controller.ANSWER_FORM)


class SizeOnlyRuleTests(Lean, unittest.TestCase):
    """advice.size_only, and what the context and the mainline make of it."""
    PLAIN = {"max_optimization_attempts": DEFAULT_MAX_OPTIMIZATION_ATTEMPTS}

    def test_an_optimization_could_only_be_for_size_without_a_performance_repair(self):
        self.assertEqual(advice.SIZE_ONLY, (
            "An optimization call in this job could only be for size: the job has made no "
            "performance repair, the size target is advisory, and nothing estimates what the call would gain. One "
            "runs after a performance repair, or when the job's owner names a number "
            "of optimization attempts other than the default of 2 (max_optimization_attempts)"))
        for progress in ({}, None, {"performance_repair_attempts": 0}, {"optimization_attempts": 1}):
            self.assertEqual(advice.size_only(self.PLAIN, progress), advice.SIZE_ONLY)
        allowed = {"a performance repair was made": (self.PLAIN, {"performance_repair_attempts": 1}),
                   # The number the owner named, also none: a limit of none is refused by the limit, as it always was.
                   **{"the owner named %d attempts" % count: ({**self.PLAIN, "max_optimization_attempts": count}, {})
                      for count in (0, 1, 3, 20)}}
        for case, (config, progress) in allowed.items():
            with self.subTest(case=case):
                self.assertIsNone(advice.size_only(config, progress))
        # The default the rule reads the owner's number against: an owner who names exactly it is read as one who
        # named none.
        self.assertEqual(DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, 2)

    def test_the_context_shows_no_optimization_attempt_left_and_the_mainline_writes_no_such_request(self):
        # Before: the context of a job that could only optimize for size showed two optimization attempts left,
        # beside a guide that says that delivering early forfeits the attempts that remain.
        found = {}

        def look(context):
            state = read_state(self.config)
            found["callable"] = [advice._callable(state, role) for role in ("optimize", "repair")]
            # A split's request that the mainline would write again (advice._rerun): none for an optimization.
            found["rerun"] = [advice._rerun(state, [{"role": role}]) is not None for role in ("optimize", "repair")]
            spare = lambda config, **progress: controller._spare(SimpleNamespace(
                config={**self.config, **config}, progress={**state.progress, **progress}))["optimization_attempts_left"]
            found["left"] = [spare({}), spare({"max_optimization_attempts": 3}), spare({"max_optimization_attempts": 0}),
                             spare({}, performance_repair_attempts=1),
                             spare({}, performance_repair_attempts=1, optimization_attempts=2)]
            return loop.follow(context)
        result = self.drive(asked(look), max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        first = self.contexts[0]
        self.assertEqual((first["advice"]["next"]["action"], first["job"]["max_optimization_attempts"]),
                         ("deliver", DEFAULT_MAX_OPTIMIZATION_ATTEMPTS))
        self.assertNotIn("task_effort_enabled", first["job"])
        self.assertEqual({context["budget"]["optimization_attempts_left"] for context in self.contexts}, {0})
        self.assertEqual(found, {"callable": [False, True], "rerun": [False, True], "left": [0, 3, 0, 2, 0]})

    def test_the_run_page_shows_the_optimization_rounds_left_that_the_context_shows(self):
        # The page's budgets say what the controller reads of them (run_flow._budgets): before, the page of such a
        # job would have said two rounds left where the context says none.
        def left(limit=DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, **counters):
            progress = {"strategy": {"name": "controller"}, "counters": {"optimization_attempts": 0, **counters},
                        "limits": {"max_optimization_attempts": limit}}
            return run_flow._budgets({"progress": progress}, [])["optimizations"]
        # None is left though none was used: the budget says why, so that the page does not read "0 of 2 · 0 left".
        self.assertEqual(left(), {"used": 0, "limit": 2, "left": 0, "withheld": "size_only"})
        self.assertEqual([left(limit=3)["left"], left(performance_repair_attempts=1)["left"],
                          left(performance_repair_attempts=1, optimization_attempts=1)["left"], left(limit=0)["left"]],
                         [3, 2, 1, 0])
        # Nothing is withheld where rounds are left, or where the limit itself leaves none.
        self.assertEqual(["withheld" in left(limit=3), "withheld" in left(performance_repair_attempts=1), "withheld" in left(limit=0),
                          "withheld" in left(optimization_attempts=2)], [False, False, False, False])


class SizeOnlyRefusalTests(Lean, unittest.TestCase):
    def test_an_optimization_that_could_only_be_for_size_is_refused_with_why_and_what_allows_one(self):
        # Before: a candidate that passed was optimized for size by the agent's own choice, although the policy
        # never advises that and nothing estimates the gain.
        # Each author tool is asked in turn: the job's own call, a workspace's, a parallel group's (the job's owner
        # switched the parallel mode on, so that the tool can be called).
        optimize = answer(call("run_agent", {"role": "optimize", "instructions": "Make the lookup smaller."}),
                          call("save_candidate", SAVE, on(1, "completed")),
                          call("create_implementation_workspace", {"reason": "Another place"}, on(1, "blocked")),
                          call("run_workspace_agents", {"requests": [{"workspace_id": "$3.workspace_id",
                                                                      "role": "optimize"}]}, on(3, "created")),
                          call("run_parallel_agents", {"group": "speculate", "reason": "Two smaller versions",
                                                       "requests": [{"role": "optimize"}] * 2}, on(4, "blocked")))
        result = self.drive(asked(optimize), max_attempts=3, policy={"parallel": {"enabled": True, "widen": False}})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        first, second = self.contexts[:2]
        self.assertEqual(self.statuses(first["round"]), [
            ("run_agent", "blocked"), ("save_candidate", "not_triggered"), ("create_implementation_workspace", "ok"),
            ("run_workspace_agents", "blocked"), ("run_parallel_agents", "blocked")])
        refused = [item for item in second["last_results"] if item["status"] == "blocked"]
        self.assertEqual([(item["tool"], item["result"]) for item in refused], [
            (tool, {"outcome": "blocked", "reason": advice.SIZE_ONLY})
            for tool in ("run_agent", "run_workspace_agents", "run_parallel_agents")])
        progress = read_state(self.config).progress
        self.assertEqual((progress["author_attempts"], progress["optimization_attempts"]), (1, 0))  # nothing was spent
        self.assertEqual(len(second["workspaces"]["items"]), 1)  # the one the batch made: the group made none
        # The rule where the three tools apply it (authoring.spend), on this job's configuration: a batch that
        # holds one such call is refused whole, and what allows a call lets it be charged.
        config = self.config
        for roles in (["optimize"], ["implement", "optimize"]):
            charged = copy.deepcopy(progress)
            with self.subTest(roles=roles), self.assertRaisesRegex(Refused, "could only be for size"):
                authoring.spend(config, charged, roles)
            self.assertEqual(charged, progress)
        allowed = {"the owner named the attempts": ({**config, "max_optimization_attempts": 3}, progress),
                   "a performance repair was made": (config, {**progress, "performance_repair_attempts": 1})}
        for case, (settings, spent) in allowed.items():
            with self.subTest(case=case):
                charged = copy.deepcopy(spent)
                authoring.spend(settings, charged, ["optimize"])
                self.assertEqual(charged["optimization_attempts"], 1)
        with self.assertRaisesRegex(Refused, "The owner's limit on optimization calls leaves none"):
            authoring.spend({**config, "max_optimization_attempts": 0}, copy.deepcopy(progress), ["optimize"])

    def test_an_owner_who_named_the_optimization_attempts_gets_the_call(self):
        optimize = answer(call("run_agent", {"role": "optimize", "instructions": "Make the lookup smaller."}),
                          call("save_candidate", SAVE, on(1, "completed")), call("compare_behavior", {}, on(2, "done")))
        result = self.drive(asked(optimize), bodies=[loop.GOOD, loop.GOOD + "# one lookup\n"], max_attempts=3,
                            max_optimization_attempts=1)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        first, second = self.contexts[:2]
        self.assertEqual([context["budget"]["optimization_attempts_left"] for context in (first, second)], [1, 0])
        self.assertEqual(self.statuses(first["round"]), [("run_agent", "ok"), ("save_candidate", "ok"),
                                                         ("compare_behavior", "ok")])
        called = second["last_results"][0]
        self.assertEqual((called["result"]["mode"], called["params"]["instructions"]),
                         ("task_optimization", "Make the lookup smaller."))  # a short text is shown as it is
        self.assertEqual(read_state(self.config).progress["optimization_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
