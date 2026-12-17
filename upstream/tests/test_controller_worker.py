# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller jobs in real job workers: each round launches the offline agent of controller_fixture.

test_job_tools drives controller jobs in-process with a stubbed run_agent; these submit them to a
detached worker, so the runner protocol, the worker's stops (hold, an owner question) and resume
are the real ones. The mainline takes the job to its first full comparison (FIRST): no round is
held before it (strategies.controller.admission; tests/test_first_comparison.py), and no patch of
the test process reaches a worker to lift that rule. From then on the agent decides every step,
delivery included; when it does not answer, the job takes the advice's step. The author is
test_execution's offline runner, or one whose first implementation fails (failing_first), so that
the agent is first asked for a repair and has more than a selection and a delivery to decide.
"""
import json
import unittest

import test_auto_repair as repair
import test_execution as fixture
from controller_fixture import TOKENS, ControllerAgent
from test_job_tools import FOLLOWED

from nanolize import execution, job_debug
from nanolize.job_tools import read_journal
from nanolize.strategies import fixed
from nanolize.strategies.controller import CALLER as CHOSEN  # a call the agent chose

ADVISED = fixed.CALLER  # who takes the advice's step when the agent does not choose, or is not asked
# What the mainline takes before the agent's first round: the freeze, the first implementation, its save and its
# comparison. The agent's rounds are numbered from 1 after them: a step nobody was asked for takes no number.
FIRST = FOLLOWED[:-2]
# The calls of a job whose first implementation fails its comparison and whose repair passes (failing_first): the
# agent is first asked for the repair, and five steps follow the mainline's.
REPAIRED = [*FIRST, "run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"]
REASON = {"reason": "The candidate to deliver"}
# controller_policy of a job whose owner answers while it runs: only such a job pauses for a question asked with wait.
ATTENDED = {"owner_attends": True}


class ControllerWorkerTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    body_runner = repair.StalledRepairTests.body_runner

    def failing_first(self, delay=0):
        """The author's first implementation fails its comparison and its next call repairs it (start the job
        with max_attempts=3): the agent's first round is asked for the repair, and the job takes REPAIRED. Each
        call leaves prompt-<n> beside the drafts when it starts; with ``delay`` the repair then lasts that
        long, so a test can act while it runs."""
        self.body_runner([repair.B4, fixture.GOOD])
        if delay:
            self.runner.write_text(self.runner.read_text() + "import time\nif n == 2: time.sleep(%r)\n" % delay)

    def start(self, rounds=(), otherwise="follow", policy=None, **options):
        """Submit a controller job to a real worker; its agent answers ``rounds`` (see controller_fixture), the
        first of them once the mainline's first comparison has returned."""
        agent = ControllerAgent(self.base / "controller-agent", rounds, otherwise)
        controller = self.controller(strategy="controller", controller_policy=agent.policy(**(policy or {})), **options)
        job = controller.submit(self.selection(controller), "controller")
        self.addCleanup(self.stop, controller, job["job_id"])  # runs before the temporary state is removed
        return controller, job, agent

    @staticmethod
    def stop(controller, job_id):
        # A failed assertion must not leave a worker (and its agents) running past the test.
        if controller.status(job_id)["status"] not in execution.TERMINAL:
            controller.cancel(job_id)

    def finish(self, controller, job, status="completed_with_gaps"):
        """The worker's terminal record; any other status fails with its failure and worker logs.

        A job that ended is returned once its worker has exited. The worker writes the record first and
        the line of the step that ended the job into the operations log after it (a worker killed in
        between has delivered all the same), so a test that read the log as soon as the record was
        terminal sometimes read it without its last line."""
        result = self.wait(controller, job, timeout=120)
        if result["status"] != status:
            directory = self.private(job, "")
            failure = directory / "failure.json"
            self.fail("\n".join([json.dumps(result, default=str)[-3000:], failure.read_text() if failure.exists() else "",
                                 *(path.read_text()[-3000:] for path in sorted(directory.glob("launches/*/worker.log")))]))
        if status in execution.ENDED:
            self.await_job_exit(controller, job)
        return result

    def journal(self, job, kind="op"):
        return [entry for entry in read_journal(self.private(job, "")) if entry["kind"] == kind]

    def receipt(self, job, number):
        return json.loads(self.private(job, "controller/{:04d}/run/run.json".format(number)).read_text())

    def test_a_controller_that_follows_the_advice_delivers_the_job(self):
        controller, job, agent = self.start()
        result = self.finish(controller, job)
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], FOLLOWED)
        # Up to the first comparison the steps are the mainline's, with no round behind them. From the selection
        # on, delivery included, every call ran as the round that chose it, and the rounds count from 1.
        chosen = FOLLOWED[len(FIRST):]
        numbers = range(1, len(chosen) + 1)
        self.assertEqual([(entry["caller"], entry.get("ref")) for entry in ops],
                         [*[(ADVISED, None)] * len(FIRST), *[(CHOSEN, {"round": number, "index": 0}) for number in numbers]])
        decisions = [entry["result"] for entry in self.journal(job, "decision")]
        self.assertEqual([(item["round"], item["outcome"], item["tokens"]) for item in decisions],
                         [(number, "applied", TOKENS) for number in numbers])
        contexts = agent.contexts()  # each round's agent read the step that then ran
        self.assertEqual([contexts[number]["advice"]["step"]["tool"] for number in sorted(contexts)], chosen)
        # The first round was told what the mainline had done before anybody was asked.
        self.assertEqual([(item["tool"], item["caller"]) for item in contexts[1]["last_results"]],
                         [(name, ADVISED) for name in FIRST])
        summary = result["result"]["strategy"]
        self.assertEqual({key: summary[key] for key in ("rounds", "applied", "calls", "fixed_steps", "tokens", "usage_complete")},
                         {"rounds": len(chosen), "applied": len(chosen), "calls": len(chosen), "fixed_steps": len(FIRST),
                          "tokens": len(chosen) * TOKENS, "usage_complete": True})
        receipt = self.receipt(job, 1)  # an owner adapter, metered from its stdout and released
        self.assertEqual((receipt["status"], receipt["settings"]["transport"], receipt["usage"]["status"],
                          receipt["cleanup"]["state"]), ("completed", "owner_adapter", "complete", "released"))
        self.assertEqual(list(self.private(job, "controller").glob("*/workspace/**/*.py")), [])  # source-free
        self.assert_original_unchanged()

    def test_batches_run_in_order_with_the_round_and_index_that_chose_them(self):
        # Before the rule of the first comparison the agent's batches were the freeze, the first implementation
        # and the delivery. The first two are the mainline's now; the agent's batches are the repair of the
        # first implementation, which failed, and the delivery.
        self.failing_first()
        rounds = [[["run_agent", {"role": "repair"}], ["save_candidate", REASON], ["compare_behavior", {}]],
                  [["select_candidate", {"candidate_id": "candidate-2", **REASON}], ["deliver", REASON]]]
        controller, job, agent = self.start(rounds, max_attempts=3)
        result = self.finish(controller, job)
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], REPAIRED)
        self.assertEqual({entry["caller"] for entry in ops[:len(FIRST)]}, {ADVISED})
        chosen = ops[len(FIRST):]
        self.assertEqual({entry["caller"] for entry in chosen}, {CHOSEN})
        self.assertEqual([entry.get("ref") for entry in chosen],
                         [{"round": number, "index": index} for number, items in enumerate(rounds, 1)
                          for index in range(len(items))])
        self.assertEqual([(entry["outcome"], entry["result"]["calls"]) for entry in self.journal(job, "decision")],
                         [("applied", [{"tool": tool, "params": params} for tool, params in items]) for items in rounds])
        contexts = agent.contexts()
        self.assertEqual(sorted(contexts), [1, 2])
        self.assertEqual([item["tool"] for item in contexts[1]["last_results"]], FIRST)
        self.assertEqual([item["tool"] for item in contexts[2]["last_results"]],
                         ["run_agent", "save_candidate", "compare_behavior"])
        # The first candidate failed its comparison: the advice is its repair; after the repair's comparison,
        # the delivery.
        self.assertEqual((contexts[1]["advice"]["next"]["action"],
                          [(row["candidate"], row["accepted"]) for row in contexts[1]["advice"]["candidates"]]),
                         ("behavior_repair", [("candidate-1", False)]))
        self.assertEqual((contexts[2]["advice"]["next"]["action"], contexts[2]["advice"]["next"]["candidate"]),
                         ("deliver", "candidate-2"))
        summary = result["result"]["strategy"]
        self.assertEqual((summary["rounds"], summary["calls"], summary["fixed_steps"]), (2, len(chosen), len(FIRST)))

    def test_a_round_without_an_answer_takes_the_advised_step_and_later_rounds_ask_again(self):
        self.failing_first()  # five steps after the first comparison: room for the three rounds and one after them
        controller, job, agent = self.start(["follow", "fail", "empty"], max_attempts=3)
        self.finish(controller, job)
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], REPAIRED)
        # Rounds 2 and 3 had no answer: their advised steps ran, and round 4's agent was asked again.
        chosen = len(REPAIRED) - len(FIRST)
        self.assertEqual([entry["caller"] for entry in ops[len(FIRST):]],
                         [CHOSEN, ADVISED, ADVISED] + [CHOSEN] * (chosen - 3))
        decisions = [entry["result"] for entry in self.journal(job, "decision")]
        self.assertEqual([(item["outcome"], item.get("errors")) for item in decisions[:4]],
                         [("applied", []), ("unavailable", ["failed"]), ("unavailable", ["invalid_result"]), ("applied", [])])
        self.assertEqual(len(decisions), chosen)
        self.assertEqual((self.receipt(job, 2)["status"], self.receipt(job, 2)["exit_code"]), ("failed", 1))
        self.assertEqual((self.receipt(job, 3)["status"], self.receipt(job, 3)["exit_code"]), ("invalid_result", 0))
        later = agent.contexts()[4]
        self.assertEqual([(item["outcome"], item["errors"]) for item in later["previous_rounds"][1:3]],
                         [("unavailable", ["failed"]), ("unavailable", ["invalid_result"])])
        # Everything since the last usable answer: its own call (the repair), then the advised steps of the
        # unanswered rounds (the save of the repair's drafts and their comparison).
        self.assertEqual([(item["tool"], item["caller"]) for item in later["last_results"]],
                         [("run_agent", CHOSEN), ("save_candidate", ADVISED), ("compare_behavior", ADVISED)])

    def test_an_agent_that_never_answers_leaves_the_job_to_the_advice(self):
        self.failing_first()  # the agent is asked for the repair: three steps or more are left for the lines below
        controller, job, agent = self.start(otherwise="fail", policy={"max_failures": 2}, max_attempts=3)
        result = self.finish(controller, job)
        self.assertEqual([entry["tool"] for entry in self.journal(job)], REPAIRED)
        self.assertEqual({entry["caller"] for entry in self.journal(job)}, {ADVISED})
        # Two unusable rounds disable the agent for this launch: one more line says so, then no more rounds.
        self.assertEqual([entry["outcome"] for entry in self.journal(job, "decision")], ["unavailable", "unavailable", "disabled"])
        self.assertEqual(sorted(agent.contexts()), [1, 2])
        self.assertEqual(result["result"]["strategy"]["fixed_steps"], len(REPAIRED))

    def test_a_clarification_stops_the_worker_until_the_owner_answers_then_resume_finishes(self):
        question = "Should a present but false value win over the default?"
        answer = "Yes: a present value is returned even when it is false."
        ask = [["request_clarification", {"question": question, "capabilities": ["core"], "wait": True}]]
        # The agent asks in its first round, which comes once the first implementation was compared. That one
        # failed (failing_first), so an author call follows the answer: the repair. Before the rule of the
        # first comparison the question came after a freeze the agent had made, before any author call.
        self.failing_first()
        controller, job, agent = self.start([ask], policy=ATTENDED, max_attempts=3)
        job_id, directory = job["job_id"], self.private(job, "")
        held = self.finish(controller, job, "paused")
        self.assertFalse(held["resume_available"], held)
        self.assertIn("answer the controller's question (nanolize job-answer)", held["events"][-1]["message"])
        self.assertEqual(json.loads((directory / "failure.json").read_text())["type"], "AwaitingOwner")
        sealed = json.loads((directory / "checkpoint.json").read_text())  # the candidate the mainline compared
        self.assertEqual((sealed["phase"], sealed["attempt"]), ("edited", 1))
        self.await_job_exit(controller, job)  # a live worker would make resume a no-op replay instead of a refusal
        self.assertNotIn("resume", controller.status(job_id)["actions"])
        with self.assertRaisesRegex(execution.AwaitingAnswer, "clarification-1"):
            controller.resume(job_id)
        self.assertEqual(controller.status(job_id)["status"], "paused")  # the refusal started nothing
        job_debug.answer(directory, "clarification-1", answer)
        self.assertIn("resume", controller.status(job_id)["actions"])
        self.finish(controller, controller.resume(job_id))
        self.assertEqual([entry["reason"] for entry in self.journal(job, "session")], ["start", "resume"])
        asked = next(entry for entry in self.journal(job) if entry["tool"] == "request_clarification")
        self.assertEqual((asked["status"], asked["ref"]), ("stopped", {"round": 1, "index": 0}))
        # The answer reached the next round's controller and the sealed request of the author call after it
        # (the repair); the first implementation was written before anybody could ask.
        self.assertEqual(agent.contexts()[2]["clarifications"]["clarification-1"]["answer"], answer)
        first, repaired = sorted((directory / "author-calls").glob("author-request-*.json"),
                                 key=lambda path: path.stat().st_mtime)
        self.assertEqual(json.loads(first.read_text())["clarifications"], [])
        self.assertEqual(json.loads(repaired.read_text())["clarifications"],
                         [{"request_id": "clarification-1", "question": question, "capabilities": ["core"],
                           "answer": answer}])
        self.assertEqual([entry["tool"] for entry in self.journal(job) if entry["status"] == "ok"], REPAIRED)

    def test_a_hold_during_an_author_call_stops_after_it_and_resume_finishes_the_job(self):
        # The author call a round chose: the repair of the first implementation, which the agent's first round
        # is asked for (the first author call is the mainline's, with no round behind it; a hold in a step
        # nobody chose is test_job_paused's).
        self.failing_first(delay=1.5)
        controller, job, _ = self.start(max_attempts=3)
        directory = self.private(job, "")
        self.await_file(directory / "authoring/.nanolize-rewrite/prompt-2", timeout=60)  # the repair's author runs
        controller.hold(job["job_id"])
        held = self.finish(controller, job, "paused")
        self.assertTrue(held["resume_available"], held)
        self.assertIn("Held by the owner", held["events"][-1]["message"])
        # The author call sealed its attempt with a frozen checkpoint (still candidate-1's number: the first
        # implementation's); its drafts await a save.
        sealed = json.loads((directory / "checkpoint.json").read_text())
        self.assertEqual((sealed["phase"], sealed["attempt"], sealed["progress"]["author_call"]["status"]),
                         ("frozen", 1, "completed"))
        self.await_job_exit(controller, job)
        self.assertIn("resume", controller.status(job["job_id"])["actions"])
        self.finish(controller, controller.resume(job["job_id"]))
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], REPAIRED)
        first = [entry for entry in ops if entry["session"] == 1]
        # The step the hold arrived in finished: the repair, which round 1 chose.
        self.assertEqual((first[-1]["tool"], first[-1]["caller"], first[-1]["ref"]),
                         ("run_agent", CHOSEN, {"round": 1, "index": 0}))
        # The resumed worker asks its agent again (round numbers continue) and saves the call's drafts.
        resumed = next(entry for entry in ops if entry["session"] == 2)
        self.assertEqual((resumed["tool"], resumed["caller"], resumed["ref"]),
                         ("save_candidate", CHOSEN, {"round": 2, "index": 0}))
        self.assertFalse((directory / "hold.json").exists())

    def test_a_hold_during_a_controllerround_stops_before_its_first_call(self):
        # The round is the job's first, which is held once the mainline's first comparison has returned: before
        # it no round is held, so a hold cannot arrive in one (before the rule this was the round after a freeze
        # the agent had made; a hold during the freeze itself is test_job_paused's).
        # A query first (it journals no start line): get_knowledge, as a controller has no get_run_state (plan S8).
        select = ["select_candidate", {"candidate_id": "candidate-1", **REASON}]
        controller, job, agent = self.start([{"pause": 2, "calls": [["get_knowledge", {}], select]}])
        agent.await_round(1)
        controller.hold(job["job_id"])
        held = self.finish(controller, job, "paused")
        self.assertIn("Held by the owner", held["events"][-1]["message"])
        ops = self.journal(job)
        # Round 1's calls never ran: the journal holds the mainline's steps and nothing else.
        self.assertEqual([(entry["tool"], entry["caller"]) for entry in ops], [(name, ADVISED) for name in FIRST])
        self.assertEqual([call["tool"] for call in self.journal(job, "decision")[-1]["result"]["calls"]],
                         ["get_knowledge", "select_candidate"])
        self.await_job_exit(controller, job)
        self.finish(controller, controller.resume(job["job_id"]))
        # A resumed job asks again rather than finishing the batch the hold interrupted: that batch's
        # calls get receipts saying they never ran, and the agent is asked under round 2. The worker
        # recorded the hold, so even the query, which journals no start line, is skipped, not interrupted.
        resumed = [entry for entry in self.journal(job) if entry["session"] == 2]
        self.assertEqual([(entry["tool"], entry["status"], entry["ref"]) for entry in resumed[:3]],
                         [("get_knowledge", "skipped", {"round": 1, "index": 0}),
                          ("select_candidate", "skipped", {"round": 1, "index": 1}),
                          ("select_candidate", "ok", {"round": 2, "index": 0})])
        self.assertEqual(agent.contexts()[2]["last_results"][-1]["status"], "skipped")

    def test_a_cancel_during_a_controllerround_is_recorded_on_resume_and_a_new_round_asked(self):
        # Round 1 selects the candidate the mainline compared; the cancel comes while round 2 answers.
        controller, job, agent = self.start(["follow", {"pause": 30, "calls": "follow"}])
        agent.await_round(2)
        cancelled = self.cancel(controller, job)
        self.assertEqual((cancelled["status"], cancelled["resume_available"]), ("cancelled", True), cancelled)
        self.await_job_exit(controller, job)
        result = self.finish(controller, controller.resume(job["job_id"]))
        # The killed round never answered: it is recorded (its usage unknown) and the agent is asked under round 3.
        decisions = [(entry["session"], entry["result"]["round"], entry["outcome"], entry["result"].get("errors"),
                      entry["result"]["tokens"]) for entry in self.journal(job, "decision")]
        self.assertEqual(decisions, [(1, 1, "applied", [], TOKENS), (2, 2, "unavailable", ["the round was interrupted"], None),
                                     (2, 3, "applied", [], TOKENS)])
        ops = self.journal(job)
        self.assertEqual([entry["tool"] for entry in ops], FOLLOWED)
        self.assertEqual([(entry["session"], entry["caller"], entry["ref"]) for entry in ops[len(FIRST):]],
                         [(1, CHOSEN, {"round": 1, "index": 0}), (2, CHOSEN, {"round": 3, "index": 0})])
        self.assertFalse(result["result"]["strategy"]["usage_complete"])


if __name__ == "__main__":
    unittest.main()
