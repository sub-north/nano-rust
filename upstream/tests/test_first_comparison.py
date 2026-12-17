# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No controller round before the first full comparison: until then the mainline decides.

A controller job's agent is first asked once a full comparison of a candidate has returned its
result (strategies.controller.admission, strategies.advice.compared). Before that nothing is left
to decide, and an agent that is never asked before the seal cannot shape the tests by what it
chooses: the freeze runs in its order, the first implementation is written by scope, and no save
is refused for repeating the original. What an agent used to decide there is a rule of the
mainline (strategies.advice): a baseline that is no usable oracle does not stop the job before
the first comparison, and an unsafe one is captured again once before the job waits for its owner.
"""
import unittest
from unittest.mock import patch

import test_auto_repair as repair
import test_next_loop as loop

from nanolize import execution
from nanolize.job_tools import freeze, read_state
from nanolize.strategies import advice, controller, fixed

MAINLINE = fixed.CALLER  # who takes a step the agent did not choose
AGENT = controller.CALLER
FIRST = [*loop.MAINLINE, "run_agent", "save_candidate", "compare_behavior"]  # what comes before the first round


class Rule(loop.Loop):
    ROUNDS_FROM_START = False  # these jobs run under the rule (test_execution.ExecutionTests.setUp lifts it for others)

    def callers(self):
        return [(entry["tool"], entry["caller"]) for entry in self.ops()]


class AdmissionTests(Rule, unittest.TestCase):
    def test_no_round_is_held_before_the_first_full_comparison_has_returned(self):
        result = self.drive(loop.follow)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # The freeze, the first implementation, its save and its comparison are the mainline's; the agent
        # chooses from the selection on.
        self.assertEqual(self.callers(), [*[(name, MAINLINE) for name in FIRST],
                                          ("select_candidate", AGENT), ("deliver", AGENT)])
        # A round that was never held leaves no decision line and takes no number: the agent's first round is
        # round 1. The job's events say once why nobody was asked.
        self.assertEqual(self.outcomes(), ["applied", "applied"])
        self.assertEqual([entry["ref"]["round"] for entry in self.ops() if entry["caller"] == AGENT], [1, 2])
        told = [event["message"] for event in execution._read(self.job_dir / "public.json")["events"]
                if "before_first_comparison" in (event.get("codes") or [])]
        self.assertEqual(len(told), 1, told)
        self.assertIn("The controller is not asked (before first comparison)", told[0])
        # The first context the agent ever saw already holds the comparison's candidate.
        first = self.contexts[0]
        self.assertEqual(first["advice"]["step"]["tool"], "select_candidate")
        self.assertEqual([row["candidate"] for row in first["advice"]["candidates"]], ["candidate-1"])

    def test_the_agent_is_first_asked_for_the_repair_of_a_first_comparison_that_failed(self):
        result = self.drive(loop.follow, bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        callers = self.callers()
        self.assertEqual(callers[:len(FIRST)], [(name, MAINLINE) for name in FIRST])
        self.assertTrue(all(caller == AGENT for _, caller in callers[len(FIRST):]), callers)
        first = self.contexts[0]
        self.assertEqual(first["advice"]["next"]["action"], "behavior_repair")
        self.assertEqual(first["advice"]["step"], {"tool": "run_agent", "params": {"role": "repair"}})

    def test_a_job_that_never_compares_in_full_never_asks_its_agent(self):
        asked = []
        # The author's runner writes nothing, three times: nothing is saved or compared, and the job stops by the
        # mainline alone (in a worker it would pause for its owner; in process the stop is raised).
        with self.assertRaises(execution.RunnerOutputRejected):
            self.drive(lambda context: asked.append(context) or loop.follow(context), bodies=[None])
        self.assertEqual(asked, [])
        self.assertEqual(self.outcomes(), [])
        self.assertTrue(all(caller == MAINLINE for _, caller in self.callers()), self.callers())
        self.assertNotIn("compare_behavior", [tool for tool, _ in self.callers()])

    def test_a_baseline_that_is_no_usable_oracle_stops_the_job_only_once_the_agent_can_decide(self):
        seen = {}

        def answer(context):
            if not seen:
                state = read_state(self.config)
                with patch.object(advice, "unusable", return_value=["Selected leaves have no valid test: leaf"]):
                    seen["after"] = advice.step(state)
                    with patch.object(advice, "compared", return_value=False):
                        seen["before"] = advice.step(state)
            return loop.follow(context)
        self.drive(answer)
        # Once a full comparison is on record the stop is back, and the agent may override it.
        self.assertIsInstance(seen["after"], advice.Stop)
        self.assertIsInstance(seen["after"].error, execution.BaselineUnusable)
        self.assertTrue(seen["after"].overridable)
        # Before it the mainline goes on: the seal kept the baseline's problems as a gap.
        self.assertIsInstance(seen["before"], advice.Step)

    def test_an_unsafe_baseline_is_captured_again_once_and_then_the_job_waits_for_its_owner(self):
        # In process the stop is raised; a worker settles it as a pause that waits for the owner (waits_for
        # controller_unavailable, with the public text below).
        with patch.object(freeze, "_unsafe", return_value=True), \
                self.assertRaises(execution.ControllerUnanswered) as raised:
            self.drive(loop.follow)
        self.assertEqual([(entry["tool"], entry["params"], entry["caller"]) for entry in self.ops()],
                         [("create_workspace", {}, MAINLINE), ("capture_baseline", {}, MAINLINE),
                          ("capture_baseline", {"force": True}, MAINLINE)])
        self.assertIsInstance(raised.exception.stop, execution.BaselineUnusable)
        self.assertIn("where no controller round is held", raised.exception.public_text)
        self.assertNotIn("did not answer", raised.exception.public_text)
        self.assertNotIn("did not answer", str(raised.exception))
        self.assertEqual(self.contexts, [])


if __name__ == "__main__":
    unittest.main()
