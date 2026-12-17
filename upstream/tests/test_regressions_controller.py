# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of the controller strategy, the repair policy's advice and the round machinery.

Each test names the review item it pins (B09, B10, ...). The jobs run in-process with every agent
stubbed (the harnesses of test_next_advice, test_next_candidates and test_next_loop)."""
import json
import re
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_next_advice as advised
import test_next_candidates as candidates
import test_next_loop as loop

from nanolize import execution, job_tools, prompts
from nanolize.job_tools import begin_session, invoke, ledger, read_state
from nanolize.strategies import advice, controller

FREEZE = [(name, {}) for name in loop.FREEZE]


def counted(state):
    """The author calls the advice counts for ``state`` (see advice.recorded)."""
    return sum(len(step["authors"]) for step in advice.recorded(state))


class RefusedSessionTests(advised.NextJobs, unittest.TestCase):
    """B09: an author call the model service refused (runner_unavailable) is given back to the owner's
    attempt limit, and the advice does not count it either."""

    def resumed(self, body):
        self.scripted_runner([body])  # the runner can run again
        return self.drive(self.config, session="resume")

    def test_a_refused_session_at_the_last_allowed_attempt_leaves_that_attempt_to_the_resume(self):
        # Before: the resumed job stopped at once with RejectedOutputLimit (final), no author call having run.
        self.scripted_runner(["limit"])
        taken, _, ended = self.run_next(max_attempts=1)
        self.assertEqual((taken[-1], ended.reason), (("raised", "RunnerOutputRejected"), "runner_unavailable"))
        state = read_state(self.config)
        self.assertEqual((state.progress["author_attempts"], counted(state)), (0, 0))
        taken, decisions, ended = self.resumed("good")
        self.assertEqual(taken, [advised.AUTHOR, advised.SAVE, advised.COMPARE, *advised.delivered("candidate-2")])
        self.assertEqual(ended, "completed_with_gaps")

    def test_a_refused_session_does_not_take_a_repair_the_attempt_limit_allows(self):
        # Before: after one real call the advice delivered with failures (attempt_limit_reached).
        self.scripted_runner(["limit"])
        self.run_next(max_attempts=2)
        taken, decisions, ended = self.resumed("bad")
        self.assertEqual(decisions[:2], [("initial", "retrying_rejected_output", None),
                                         ("behavior_repair", "retrying_failed_checks", None)])
        state = read_state(self.config)
        self.assertEqual((state.progress["author_attempts"], counted(state)), (2, 2))

    def test_a_fixed_job_resumed_after_a_refused_session_uses_the_attempt_it_was_given_back(self):
        # Before: the resume raised RejectedOutputLimit without calling the author.
        self.scripted_runner(["limit"])
        _, ended = self.run_fixed(max_attempts=1)
        self.assertEqual(ended.reason, "runner_unavailable")
        self.scripted_runner(["good"])
        execution._pipeline(self.fixed_config)
        record = execution._read(Path(self.fixed_config["job_dir"]) / "public.json")
        self.assertEqual(record["status"], "completed_with_gaps", record.get("error"))

    def test_a_fixed_job_follows_the_decision_it_adopted_after_a_refused_session(self):
        # Before: the adopted decision said behavior_repair while the advice delivered, deliver(adopt=true) was
        # blocked and the job failed with "Strategy chose a tool its state does not allow".
        self.scripted_runner(["limit"])
        self.run_fixed(max_attempts=2)
        self.scripted_runner(["bad"])
        execution._pipeline(self.fixed_config)
        record = execution._read(Path(self.fixed_config["job_dir"]) / "public.json")
        self.assertEqual(record["status"], "delivered_with_failures", record.get("error"))
        self.assertEqual(execution._progress(self.fixed_config)["author_attempts"], 2)


class RefusedWorkspaceSessionTests(candidates.NextJob, unittest.TestCase):
    """B09: a workspace batch that stops its job for a refused session keeps on record which of its
    calls were given back, and the advice counts the others only."""

    def test_a_batch_stopped_by_a_refused_session_is_counted_without_the_calls_it_gave_back(self):
        self.start(max_attempts=3, policy={"max_parallel_agents": 2})
        ids = [self.call("create_implementation_workspace", reason="An alternative")["workspace_id"] for _ in range(2)]
        with self.assertRaisesRegex(execution.RunnerOutputRejected, "usage limit"):
            self.call("run_workspace_agents", requests=[{"workspace_id": ids[0], "instructions": "good"},
                                                         {"workspace_id": ids[1], "instructions": "limit"}])
        state = self.job_state()
        batch = state.history[-1]
        self.assertEqual((batch["tool"], batch["status"]), ("run_workspace_agents", "stopped"))
        self.assertEqual([(call["workspace_id"], call.get("unavailable", False)) for call in batch["result"]["calls"]],
                         [(ids[0], False), (ids[1], True)])
        self.assertEqual((state.progress["author_attempts"], counted(state)), (1, 1))
        self.assertEqual([step["authors"] for step in advice.recorded(state)], [["initial"]])


class StaleFallbackTests(loop.Loop, unittest.TestCase):
    """B10: the step a round without a usable answer leaves to the advice is the advice of the job as
    the round left it, not of the job before the round."""

    def unusable_round(self, receipt):
        """An agent that freezes the job, then answers every round with ``receipt`` (no usable answer)."""
        return lambda context: FREEZE if context["round"] == 1 else receipt

    def test_a_round_that_spends_the_owners_tokens_leaves_the_job_waiting_for_budget(self):
        # Before: the author call advised before the round was taken after it, spend() refused it and the job
        # failed with "Strategy chose a tool its state does not allow: run_agent".
        self.submit(max_total_tokens=1000)
        answer = self.unusable_round({"status": "failed", "usage": {"total_tokens": 5000}, "result": None})
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(answer)), \
                self.assertRaises(execution.TokenBudgetExceeded):
            execution._pipeline(self.config)
        self.assertEqual(self.contexts[1]["advice"]["step"], {"tool": "run_agent", "params": {"role": "implement"}})
        self.assertNotIn("run_agent", [tool for tool, _, _ in self.ran()])
        self.assertEqual(self.outcomes(), ["applied", "unavailable"])

    def test_a_round_that_outlasts_the_author_time_leaves_the_job_waiting_for_time(self):
        clock = {"past": False}

        def answer(context):
            if context["round"] == 1:
                return FREEZE
            clock["past"] = True  # the round took the time an author call needed
            return {"status": "timeout", "usage": {"total_tokens": 100}, "result": None}
        real = execution._author_time_left
        self.submit()
        with patch.object(execution, "_author_time_left", lambda config: False if clock["past"] else real(config)), \
                patch("nanolize.effort_runner.run_agent", side_effect=self.agent(answer)), \
                self.assertRaises(execution.JobBudgetExceeded):
            execution._pipeline(self.config)
        self.assertNotIn("run_agent", [tool for tool, _, _ in self.ran()])


class InterruptedAuthorCallTests(loop.Loop, unittest.TestCase):
    """B14: the drafts of an author call that ended without a receipt (cancelled, or its worker
    stopped) are saved as a candidate when the agent does not answer."""

    def cancelled(self, max_attempts):
        """A job whose agent starts an author call in the background, cancels it once it has written
        its drafts and answers no more. Its author writes good code; the first call then keeps working."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys, time\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "(root / 'core.py').write_text(" + repr(loop.GOOD) + ")\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n"
            "if n == 1: time.sleep(60)\n")

        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return [("run_agent", {"role": "implement"}, "author", True)]
            if context["round"] == 3:
                drafts = self.job_dir / "authoring" / "core.py"
                for _ in range(600):
                    if drafts.is_file() and drafts.read_text() == loop.GOOD:
                        break
                    time.sleep(0.05)
                return [("cancel_operation", {"operation_id": "author"})]
            return None
        return self.drive(answer, max_attempts=max_attempts)

    def test_the_drafts_of_a_cancelled_last_attempt_are_saved_and_delivered(self):
        # Before: the stop was not overridable and the job ended RejectedOutputLimit (final) with the drafts unsaved.
        result = self.cancelled(max_attempts=1)
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        after = [(tool, caller) for tool, caller, status in self.ran() if status == "ok"][len(FREEZE) + 1:]
        self.assertEqual(after, [("save_candidate", loop.ADVICE), ("compare_behavior", loop.ADVICE),
                                 ("select_candidate", loop.ADVICE), ("deliver", loop.ADVICE)])
        self.assertEqual(result["result"]["candidate"], "candidate-1")
        self.assertEqual(execution._progress(self.config)["author_attempts"], 1)

    def test_with_an_attempt_left_the_drafts_are_saved_before_any_new_author_call(self):
        # Before: the advice paid for a new author call instead.
        result = self.cancelled(max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        self.assertEqual([op["status"] for op in self.ops() if op["tool"] == "run_agent"], ["cancelled"])
        self.assertEqual(execution._progress(self.config)["author_attempts"], 1)
        self.assertEqual(next(op for op in self.ops() if op["tool"] == "save_candidate")["caller"], loop.ADVICE)

    def test_drafts_no_save_took_make_the_stop_one_the_agent_may_override(self):
        def state(status, ops=()):
            return loop.tools.state("frozen", 0, ops, config={"job_dir": "/nonexistent", "strategy": {"name": "controller"}},
                                    progress={"author_call": {"attempt": 1, "mode": "initial", "status": status}})
        self.assertTrue(advice._holds(state("failed")))
        self.assertTrue(advice._holds(state("running", [loop.tools.op("run_agent", status="running")])))  # still writing
        self.assertFalse(advice._holds(state("running")))  # it ended, and its author never started: nothing was left
        self.assertFalse(advice._holds(loop.tools.state("frozen", 0, config={"job_dir": "/nonexistent"})))


class FreezeFallbackTests(advised.NextJobs, unittest.TestCase):
    """B41: the advice's freeze tells a step that ran as the freeze tools do: by its name, and a
    preparation by its target (the parameter's default when the call named none), whatever recipes
    it ran."""
    RECIPES = [{"name": "prepare", "argv": [sys.executable, "-c", "pass"]},
               {"name": "other", "argv": [sys.executable, "-c", "pass"]}]

    def prepared(self):
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy,
                                                    prepare_checks=self.RECIPES), "next")
        begin_session(config["job_dir"], "test")
        return config

    def rest(self, config):
        """The advice's freeze steps until the contract is sealed."""
        taken = []
        while read_state(config).checkpoint is None:
            chosen = advice.step(read_state(config))
            taken.append(advised.short(chosen))
            self.assertNotEqual(invoke(config, chosen.tool, chosen.params)["outcome"], "blocked", chosen)
        return taken

    def test_a_preparation_with_the_default_target_or_some_recipes_is_not_run_again(self):
        config = self.prepared()
        invoke(config, "create_workspace")
        self.assertEqual(invoke(config, "prepare_environment")["target"], "original")  # the schema's default target
        self.assertEqual(advised.short(advice.step(read_state(config))), ("prepare_environment", {"target": "candidate"}))
        invoke(config, "prepare_environment", {"target": "candidate", "check_names": ["prepare-2"]})
        self.assertEqual(self.rest(config), list(advised.FREEZE[1:]))
        self.assertEqual(ledger.revisions(read_state(config).progress),
                         {"environment_revision": 1, "original_environment_revision": 1})

    def test_the_baseline_the_agent_captured_after_its_preparation_is_the_one_sealed(self):
        # Before: the fallback prepared the original again, which made the agent's baseline stale, and sealed it.
        config = self.prepared()
        for name, params in (("create_workspace", {}), ("prepare_environment", {"check_names": ["prepare-1"]}),
                             ("prepare_environment", {"target": "candidate"}), ("capture_baseline", {})):
            self.assertNotEqual(invoke(config, name, params)["outcome"], "blocked", name)
        self.assertEqual(self.rest(config), ["seal_contract"])  # no leaf test policy: no test design (plan S6)
        state = read_state(config)
        self.assertEqual(ledger.revisions(state.progress)["original_environment_revision"], 1)
        sealed = execution._read(Path(config["job_dir"]) / "baseline-result.json")
        self.assertEqual(sealed["reuse_guard"]["original_environment_revision"], 1)


class RecapturedBaselineTests(advised.NextJobs, unittest.TestCase):
    """B42: the advice judges the original baseline the job would compare with now, so a usable
    recapture clears the stop an unusable sealed one made."""

    def test_a_usable_recapture_clears_the_stop_of_an_unusable_sealed_baseline(self):
        # The original's check passes once an ignored file exists, which neither the sealed tree nor a
        # baseline's fingerprint binds (as a service the check needs that came back would).
        (self.root / ".gitignore").write_text(".works\n")
        self.git("add", ".gitignore")
        self.git("commit", "--quiet", "-m", "Ignore the marker")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["checks"][0]["argv"] = [
            sys.executable, "-B", "-c", "import pathlib, runpy\nif not pathlib.Path('.works').exists(): "
            "raise SystemExit(1)\nrunpy.run_path('tests/test_core.py', run_name='__main__')"]
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        _, config = self.direct_job(self.controller(strategy="controller", controller_policy=policy), "next")
        self.config = config
        self.freeze(config)
        stopped = advice.step(read_state(config))
        self.assertIsInstance(stopped.error, execution.BaselineUnusable)
        marker = Path(config["job_dir"]) / "original-worktree" / ".works"
        marker.write_text("")
        captured = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual((captured["outcome"], captured["reused"]), ("ready", False))
        state = read_state(config)
        self.assertEqual(advice.unusable(state), [])
        self.assertEqual(advised.short(advice.step(state)), advised.AUTHOR)
        # A newer capture that is no usable oracle again brings the stop back: the newest one is judged.
        marker.unlink()
        self.assertEqual(invoke(config, "capture_baseline", {"force": True})["outcome"], "unverified")
        self.assertIsInstance(advice.step(read_state(config)).error, execution.BaselineUnusable)


class RecordUnknownTests(candidates.NextJob, unittest.TestCase):
    """B43: record_unknown records its question and says so whatever the question's status, and an
    update keeps what it does not pass."""

    def test_a_blocked_question_is_recorded_and_neither_refused_nor_the_end_of_a_batch(self):
        self.start(max_attempts=2)
        recorded = self.call("record_unknown", question="Is zero a value?", capabilities=["core"], status="blocked",
                             blocker="No check observes it", next_step="Ask the owner")
        self.assertEqual(recorded, {"outcome": "recorded", "unknown_id": "unknown-1", "status": "blocked"})
        line = self.job_state().history[-1]
        self.assertEqual((line["tool"], line["status"], line["outcome"]), ("record_unknown", "ok", "recorded"))

    def test_an_update_keeps_the_fields_it_does_not_pass(self):
        self.start(max_attempts=2)
        self.call("record_unknown", question="Is zero a value?", capabilities=["core"], status="blocked",
                  blocker="No check observes it", next_step="Ask the owner")
        updated = self.call("record_unknown", question="Is zero a value?", unknown_id="unknown-1",
                            next_step="Read the knowledge")
        self.assertEqual(updated, {"outcome": "recorded", "unknown_id": "unknown-1", "status": "blocked"})
        record = json.loads((self.job_dir / "unknowns.json").read_text())["unknown-1"]
        self.assertEqual({key: record[key] for key in ("capabilities", "status", "blocker", "next_step", "evidence")},
                         {"capabilities": ["core"], "status": "blocked", "blocker": "No check observes it",
                          "next_step": "Read the knowledge", "evidence": []})
        # A field passed as null is cleared.
        self.call("record_unknown", question="Is zero a value?", unknown_id="unknown-1", status="resolved", blocker=None)
        record = json.loads((self.job_dir / "unknowns.json").read_text())["unknown-1"]
        self.assertEqual((record["status"], record["blocker"], record["next_step"]), ("resolved", None, "Read the knowledge"))


class RecordUnknownRoundTests(loop.Loop, unittest.TestCase):
    def test_a_batch_goes_on_after_a_blocked_question_is_recorded(self):
        # B43. Before: the call was journaled as a refusal (blocked), its batch ended there and, as the
        # round's first call, it made the round unusable, while the question was saved all the same.
        noted = ("record_unknown", {"question": "Is zero a value?", "status": "blocked", "blocker": "No check observes it"})
        result = self.drive(loop.rounds([noted, *FREEZE]))
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        first = [(op["tool"], op["status"]) for op in self.ops() if (op.get("ref") or {}).get("round") == 1]
        self.assertEqual(first, [("record_unknown", "ok"), *[(name, "ok") for name in loop.FREEZE]])
        self.assertEqual(self.outcomes()[0], "applied")


class RoundUsageTests(loop.Loop, unittest.TestCase):
    """B53: a round whose correction reported no usage keeps the tokens its first answer reported."""
    REFUSED = {"status": "completed", "usage": {"total_tokens": 5000},
               "result": {"calls": [{"tool": "no_such_tool", "arguments_json": "{}", "request_id": None,
                                     "background": None}], "reason": "x"}}

    def test_a_correction_without_usage_keeps_the_first_answers_tokens_and_says_the_usage_is_incomplete(self):
        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return self.REFUSED if self.correcting is None else {"status": "failed", "usage": {}, "result": None}
            return loop.follow(context)
        result = self.drive(answer, max_total_tokens=10 ** 9)
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        decision = next(entry["result"] for entry in self.ops("decision") if entry["result"]["round"] == 2)
        self.assertEqual((decision["tokens"], decision["usage_complete"], decision["correction"]["tokens"]),
                         (5000, False, 5000))
        # The owner's limit counts what was reported: before, the round counted nothing.
        self.assertGreaterEqual(execution._tokens_used(self.config), 5000)
        self.assertFalse(result["result"]["strategy"]["usage_complete"])

    def test_the_controllers_own_token_budget_is_not_enforced_on_incomplete_usage(self):
        config = {"job_dir": "/nonexistent", "job_id": "a" * 32,
                  "strategy": controller.normalize_policy({"runner_argv": ["agent"], "total_tokens": 10 ** 6})}
        decisions = [{"kind": "decision", "session": 1, "outcome": "invalid",
                      "result": {"outcome": "invalid", "duration_seconds": 1, "tokens": 5000, "usage_complete": False}}]
        state = loop.tools.state("frozen", config=config, decisions=decisions)
        with patch.object(controller, "_seconds_left", return_value=3600):
            self.assertEqual(controller.admission(state)[0], "usage_unknown")
        self.assertFalse(controller._correctable(state, {"tokens": 1}, 600))
        self.assertEqual(controller._both({"tokens": 10, "cached_input_tokens": 4, "duration_seconds": 5.5},
                                          {"tokens": None, "cached_input_tokens": None, "duration_seconds": None}),
                         {"tokens": 10, "cached_input_tokens": None, "duration_seconds": 5.5, "usage_complete": False})
        self.assertEqual(controller._both({"tokens": None, "cached_input_tokens": None, "duration_seconds": None},
                                          {"tokens": None, "cached_input_tokens": None, "duration_seconds": 2}),
                         {"tokens": None, "cached_input_tokens": None, "duration_seconds": 2})


class InterruptedRoundTests(loop.Loop, unittest.TestCase):
    """B54: a round a stop interrupted is metered before the next round's admission."""

    def interrupted(self, **policy):
        """A job whose round 1 was interrupted after its answer's receipt was saved (30 tokens, 12 s)."""
        self.submit(policy=policy)
        run = self.job_dir / "controller" / "0001" / "run"
        run.mkdir(parents=True)
        execution._save(run / "run.json", {"status": "completed", "duration_seconds": 12.0, "cleanup": {"state": "released"},
                                           "usage": {"total_tokens": 30, "cached_input_tokens": 0}})

    def rounds(self):
        return [(entry["result"]["round"], entry["outcome"], entry["result"].get("tokens")) for entry in self.ops("decision")]

    def test_an_interrupted_round_counts_against_the_round_budget_before_another_is_asked(self):
        # Before: admission counted no round, the interrupted one was recorded after it and a second round was asked.
        self.interrupted(max_rounds=1)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow)):
            loop.job_runner.step(self.config, 1)
        self.assertEqual(self.contexts, [])
        self.assertEqual(self.rounds(), [(1, "unavailable", 30), (2, "budget_exhausted", None)])

    def test_an_interrupted_round_is_metered_also_when_no_round_may_follow(self):
        # Before: its usage was never recorded, and the admission line took its number.
        self.interrupted()
        with patch.object(controller, "_seconds_left", return_value=controller.MIN_SECONDS - 1), \
                patch("nanolize.effort_runner.run_agent", side_effect=self.agent(loop.follow)):
            loop.job_runner.step(self.config, 1)
        self.assertEqual(self.contexts, [])
        self.assertEqual(self.rounds(), [(1, "unavailable", 30), (2, "budget_exhausted", None)])
        self.assertGreaterEqual(execution._tokens_used(self.config), 30)


class LateResultTests(loop.Loop, unittest.TestCase):
    def test_a_background_result_that_lands_while_the_agent_answers_is_in_the_next_rounds_results(self):
        # B67: round 3 was asked while the author ran and saw it running; the call ended while the agent
        # answered, so its op line comes before round 3's decision line, and round 4's results began after that.
        self.write_runner(delay=1)

        def answer(context):
            if context["round"] == 1:
                return FREEZE
            if context["round"] == 2:
                return [("run_agent", {"role": "implement"}, "author", True)]
            if context["round"] == 3:
                self.assertEqual([item["status"] for item in context["last_results"]], ["running"])
                for _ in range(600):  # the author's call ends while this round is answered
                    if any(entry["kind"] == "op" and entry["tool"] == "run_agent" for entry in loop.read_journal(self.job_dir)):
                        break
                    time.sleep(0.05)
                return [("get_knowledge", {"limit": 1})]  # a look (plan S8 hides get_run_state)
            return loop.follow(context)
        result = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        seen = [(item["tool"], item["status"]) for item in self.contexts[3]["last_results"]]
        self.assertIn(("run_agent", "ok"), seen)
        self.assertIn(("get_knowledge", "ok"), seen)
        # Nothing is shown twice: round 4 shows neither what round 3 saw as it was nor anything earlier.
        self.assertEqual(len(seen), 2)


class DocumentationTests(unittest.TestCase):
    TEXT = (Path(__file__).resolve().parents[1] / "docs" / "job-tools.md").read_text(encoding="utf-8")

    def test_the_tool_table_names_every_tool_and_the_queries_sentence_every_query(self):
        # B68: get_knowledge was in neither.
        table = self.TEXT.split("| Stage (run page) | Tool | What it does |", 1)[1].split("\n\n", 1)[0]
        named = {re.match(r"\w+", name).group(0) for row in table.splitlines() if row.startswith("|")
                 and "---" not in row for name in re.findall(r"`([^`]+)`", row.split("|")[2])}
        self.assertEqual({spec.name for spec in job_tools.tools()} - named, set())
        queries = self.TEXT.split("**Queries** are the tools whose only effect is `read_state`:", 1)[1].split(".", 1)[0]
        self.assertEqual(set(re.findall(r"`(\w+)`", queries)),
                         {spec.name for spec in job_tools.tools() if spec.effects == ("read_state",)})


class GuideTests(unittest.TestCase):
    def test_the_guide_names_the_delivery_gaps_that_are_never_failures(self):
        # B69: the gaps existed (job_tools.acceptance, docs/job-tools.md) and the guide named neither, nor
        # counted them among what a succeeded delivery needs.
        guide = prompts.text("controller.guide")
        self.assertIn("original_checks_not_verified", guide)
        # The gap of docstring examples nothing verified is gone: an author is lent the examples a check runs as
        # tests in every call and copies them, so no job leaves them unrequired.
        self.assertNotIn("docstring_examples_not_verified", guide)
        self.assertIn("delivery adds what a succeeded delivery needs (coverage, obligations, the original checks' tests "
                      "verified, measured size, no question you left blocked, a selected candidate)", guide)
        # A question the controller left blocked is such a gap too: never a failure, and the controller's to close.
        self.assertIn("unresolved_unknowns names the questions you recorded as blocked (record_unknown) and have not "
                      "settled", guide)

    def test_the_guide_says_what_record_unknown_returns_and_what_an_update_keeps(self):
        # B43
        guide = prompts.text("controller.guide")
        self.assertIn("returns recorded with that status (a blocked question does not end your batch); unknown_id updates "
                      "a recorded one and keeps what you do not pass", guide)


if __name__ == "__main__":
    unittest.main()
