# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ways off the mainline and the step claims of step 2 of docs/workflow-evolution.html (plan S10, the flows half).

The page's data (its inline script) holds, for every stage, the claim each tool's step makes in step 2
(STAGES[i].steps[j].v[2]) and the ways off the mainline a controller can take (STAGES[i].flows, FL(kind,
title, from, seq, to, v)); the first two entries, 回合协议 and 证据, are the round protocol and the evidence
rules. One test class per stage holds a test for each flow whose step-2 claim exists (not H) and for each
step claim a tool's result, the tools table or the decision records can show; RoundProtocolTests and
EvidenceTests hold those of the first two entries. Each flow is driven as a controller would take it: a
scripted controller answers round by round (in-process jobs, effort_runner.run_agent stubbed for the
controller alone: the authors are offline scripts, designers run as they do elsewhere), and
the test asserts the calls, their outcomes and the rounds the page claims. A comment names the page entry of
each test ("③ 冻结 / flow 重新准备环境，再采一次基线", "回合协议 / step 每批调用数").

No answer here names a tool S8 hides from the controller of its job (controller.hidden_tools: the queries
whose answers a round already holds). Where the page names one of them, the test takes what
replaces it for the controller (the freeze's results, the round's knowledge files, the context's acceptance and
run_checks' timing). A page entry that
says otherwise than the plan is marked "page issue" where its test keeps to what the implementation correctly
does. A repair's verification is written as calls here: decision 41's delegation through the mainline's screen
has its own tests (test_flexible_follow's StopTests, test_flexible_paths' DelegatedRepairPathTests).
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import ANY, patch

import test_auto_repair as repair
import test_execution as fixture
import test_flexible_freeze as flexible_freeze
import test_leaf_test_design as design
import test_next_candidates as candidates
import test_next_loop as loop
import test_regressions_freeze as frozen
from test_flexible_conditions import answer, call, on
from test_flexible_evidence import GATES, IMPORTS
from test_flexible_follow import delegate
from test_next_loop import FREEZE, MAINLINE, rounds

from nanolize import effort_runner, execution, job_debug, scopes
from nanolize.job_tools import Context, acceptance, ledger, lookup, read_state
from nanolize.strategies import controller

# The freeze steps, as the page's FZ without its 写事实 (no job writes test facts any more): four, of which the
# design returns not_run here.
FROZEN = [call(name) for name in FREEZE]
GOOD, BAD, UTIL = candidates.GOOD, candidates.BAD, candidates.UTIL
# IMPORTS (test_flexible_evidence's): a second retained check that every body passes, so naming check-1 is a screen.


class Enough(BaseException):
    """Raised by a scripted controller once its test has seen what it needs: it stops the in-process job as a
    kill would (no handler of the pipeline intercepts it), so a flow of the freeze need not run the rewrite."""


def enough(context):
    raise Enough("round " + str(context["round"]))


class Flow(loop.Loop):
    """Jobs of test_next_loop's fixture driven in-process by a scripted controller (Loop.drive), whose
    calls this module checks never name a tool S8 hides from that job's controller."""
    excluded = ("extra",)  # the selection's: the fixture's job leaves the export out

    def selection(self, controller, percent=50):
        return {**fixture.ExecutionTests.selection(self, controller, percent), "excluded": list(self.excluded)}

    def instructed(self):
        """The author does what the controller's instructions say (test_next_candidates' RUNNER: good, bad,
        util, tests, clean, ...; good by default) and keeps the feedback each call saw (seen)."""
        self.barrier = self.base / "barrier"
        self.barrier.mkdir(exist_ok=True)
        self.runner.write_text(candidates.RUNNER.replace("BARRIER", repr(str(self.barrier))).replace("GOOD", repr(GOOD))
                               .replace("BAD", repr(BAD)).replace("UTIL", repr(UTIL))
                               .replace("REVIEWS", repr(candidates.REVIEWS)))  # what a reviewer of that author reports

    def agent(self, answer):
        """Loop.agent for the controller's runs, which keeps the round's workspace (self.workspace) while its
        answer is made; any other role (a designer) goes to the run_agent in place before the
        controller's stub."""
        controlled, before = loop.Loop.agent(self, answer), effort_runner.run_agent

        def run(role, workspace, prompt, schema, run_dir, **options):
            if role != "controller":
                return before(role, workspace, prompt, schema, run_dir, **options)
            self.workspace = Path(workspace)
            # The answer's schema names the tools this job's controller sees (its configuration's);
            # Loop.agent checks the default one.
            self.assertEqual(schema, controller.answer_schema(self.config))
            return controlled(role, workspace, prompt, controller.answer_schema(), run_dir, **options)
        return run

    def drive(self, answer, bodies=None, **options):
        """Loop.drive, and a check that no answer named a tool hidden from this job's controller."""
        result = loop.Loop.drive(self, answer, bodies, **options)
        self.assert_no_hidden_tool()
        return result

    def assert_no_hidden_tool(self):
        chosen = {item["tool"] for entry in self.ops("decision") for item in (entry["result"].get("calls") or [])}
        hidden = set(controller.hidden_tools())
        self.assertTrue(set(controller.HIDDEN_TOOLS) >= hidden)
        self.assertFalse(chosen & hidden, chosen & hidden)

    def lines(self, number):
        """Round ``number``'s lines of its answer's calls, by their index (the steps of a delegation after them)."""
        found = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number]
        return sorted(found, key=lambda entry: (entry["ref"].get("index", 1000), entry["ref"].get("follow", 0)))

    def ran(self, number):
        """(tool, status, outcome) of round ``number``'s lines (see lines)."""
        return [(entry["tool"], entry["status"], entry["outcome"]) for entry in self.lines(number)]

    def rounds_asked(self):
        return [entry["result"]["round"] for entry in self.ops("decision")]

    def seen(self, n):
        """The feedback the job's n-th author call of its own workspace saw (the instructed author keeps it)."""
        return json.loads((self.job_dir / "authoring" / ".nanolize-rewrite" / ("seen-" + str(n) + ".json")).read_text())

    def never(self, context):
        self.fail("The controller was asked again (round " + str(context["round"]) + ")")

    def report(self):
        """The delivery acceptance report of the job as it is now (what deliver would decide), read only."""
        state = read_state(self.config)
        plan, evidence = acceptance.bound_evidence(Context(self.config, state, "owner"))
        return acceptance.evaluate_acceptance(self.config, plan, "delivery", **evidence)


class RoundProtocolTests(Flow, unittest.TestCase):
    """回合协议: the steps' claims of the round protocol (run_parallel_agents is step 3's)."""

    def test_an_answer_runs_twenty_four_calls_in_one_round(self):
        # 回合协议 / step 每批调用数: "最多 24 个" (step 1: 12).
        self.instructed()
        looks = [call("list_candidate_files", {"candidate_id": "$6.candidate_id"}) for _ in range(16)]
        result = self.drive(rounds(answer(*FROZEN, call("run_agent"), call("save_candidate", {"reason": "It"}),
                                          call("compare_behavior"), *looks, call("deliver", {"reason": "It passed"})),
                                   then=self.never), max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)
        self.assertEqual(([entry["ref"]["index"] for entry in lines], {entry["status"] for entry in lines}),
                         (list(range(24)), {"ok"}))
        schema = controller.answer_schema()
        self.assertEqual((controller.MAX_CALLS, schema["properties"]["calls"]["maxItems"]), (24, 24))
        one = {"tool": "list_candidate_files", "arguments_json": "{}", "request_id": None, "background": None,
               "when": None}
        effort_runner._validate({"calls": [one] * 24, "reason": "r", "follow": None}, schema)
        with self.assertRaisesRegex(ValueError, "25 items"):
            effort_runner._validate({"calls": [one] * 25, "reason": "r", "follow": None}, schema)

    def test_a_refused_call_with_a_branch_written_beforehand_lets_its_batch_go_on(self):
        # 回合协议 / step 一个调用被拒: "用 when 预先写好分支，批继续" (step 1: the batch ended).
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN,
            call("list_candidate_files", {"candidate_id": "candidate-9"}),           # 5: a refused look: goes on
            call("deliver", {"reason": "Too early"}),                                # 6: blocked, no candidate
            call("run_agent"),                                                       # 7: no condition: skipped
            call("run_agent", {}, on(6, "blocked")),                                 # 8: the branch
            call("save_candidate", {"reason": "The implementation"}, on(8, "completed")),
            call("compare_behavior", {}, on(9, "done")),
            call("deliver", {"reason": "It passed"}, on(10, "checks_passed"))), then=self.never), max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.ran(1)[len(FREEZE):], [
            ("list_candidate_files", "blocked", "blocked"), ("deliver", "blocked", "blocked"),
            ("run_agent", "skipped", "skipped"), ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"),
            ("compare_behavior", "ok", "checks_passed"), ("deliver", "ok", "completed_with_gaps")])
        self.assertEqual(self.lines(1)[len(FREEZE) + 2]["result"]["reason"], controller.SKIPPED)
        self.assertEqual(self.rounds_asked(), [1])

    def test_a_later_call_names_an_id_an_earlier_call_of_the_same_batch_made(self):
        # 回合协议 / step 同一批里产生的 id: "用 $N.field 直接引用" (step 1: usable a round later). The workspace
        # ids of RewriteTests' two ways are the same rule for workspace_id.
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent"), call("save_candidate", {"reason": "The implementation"}),
            call("list_candidate_files", {"candidate_id": "$6.candidate_id"}),
            call("compare_behavior"),
            call("select_candidate", {"candidate_id": "$6.candidate_id", "reason": "It passed"}, on(8, "checks_passed")),
            call("deliver", {"reason": "It passed"}, on(9, "selected"))), then=self.never), max_attempts=2)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)[len(FREEZE):]
        made = lines[1]["result"]["candidate_id"]
        self.assertEqual([lines[index]["params"]["candidate_id"] for index in (2, 4)], [made, made])
        self.assertEqual((lines[2]["result"]["candidate_id"], lines[4]["outcome"], lines[5]["outcome"]),
                         (made, "selected", "completed_with_gaps"))
        recorded = self.ops("decision")[0]["result"]["calls"]  # the answer is kept as chosen
        self.assertEqual(recorded[len(FREEZE) + 2]["params"], {"candidate_id": "$6.candidate_id"})

    def test_a_round_that_only_looks_is_no_failure(self):
        # 回合协议 / step 只有查询的一轮: "不算失败" (step 1: unusable, three in a row disabled the controller).
        # Page issue: the second such round in a row still counts as one failure (plan S2: 连续两轮计一次失败),
        # which the page's claim leaves out; this test keeps to the plan.
        self.instructed()
        looks = answer(call("list_candidate_files", {"candidate_id": "candidate-1"}),
                       call("get_knowledge", {"capability_id": "core", "limit": 5}))
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                   call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done"))),
            looks, looks,
            answer(call("run_agent", {"role": "repair", "instructions": "good"}),
                   call("save_candidate", {"reason": "The repair"}, on(1, "completed")),
                   call("compare_behavior", {}, on(2, "done")),
                   call("deliver", {"reason": "The repair passed"}, on(3, "checks_passed"))), then=self.never),
            max_attempts=3, policy={"max_failures": 2})
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.ran(2), [("list_candidate_files", "ok", "ok"), ("get_knowledge", "ok", None)])
        state = read_state(self.config)
        decided = [entry["result"] for entry in self.ops("decision")]
        self.assertEqual([controller._effect(state, item) for item in decided], ["moved", "looked", "looked", "moved"])
        self.assertEqual([controller._unusable(state, item) for item in decided], [False, False, True, False])
        self.assertEqual(self.rounds_asked(), [1, 2, 3, 4])  # one failure in a row: the controller was asked again

    def test_a_delegation_takes_the_mainline_until_a_decision_and_asks_there(self):
        # 回合协议 / step 只有一种走法的步骤: "follow：委托主线，到决策点再问" (step 1: every step was asked).
        # The repair's comparison is a call of its own: follow through the mainline's screen is decision 41's.
        result = self.drive(rounds(
            delegate("deliver"),
            delegate("deliver", None, call("run_agent", {"role": "repair"}),
                     call("save_candidate", {"reason": "The repair"}, on(1, "completed")),
                     call("compare_behavior", {}, on(2, "done"))), then=self.never),
            bodies=[repair.B4, loop.GOOD], max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.ran(1), [*[(name, "ok", ANY) for name in MAINLINE], ("run_agent", "ok", "completed"),
                                       ("save_candidate", "ok", "done"), ("compare_behavior", "ok", "regressed")])
        # The decision point: the advice decides a repair, which the delegation leaves to the controller.
        self.assertEqual(self.contexts[1]["advice"]["next"]["action"], "behavior_repair")
        self.assertEqual(self.contexts[1]["follow"], {"round": 1, "until": "deliver", "max_steps": 10,
                                                      "steps": len(MAINLINE) + 3})
        self.assertEqual(self.ran(2), [("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"),
                                       ("compare_behavior", "ok", "checks_passed"), ("select_candidate", "ok", "selected"),
                                       ("deliver", "ok", "completed_with_gaps")])
        self.assertEqual(self.lines(2)[-1]["params"]["require"], "best_reachable")
        self.assertEqual({entry["caller"] for entry in self.ops()}, {controller.CALLER})  # no step of the fallback


class EvidenceTests(Flow, unittest.TestCase):
    """证据: what acceptance reads, and what evidence is bound to."""

    def test_acceptance_reads_the_full_comparison_and_the_run_of_every_owner_check(self):
        # 证据 / step 验收读哪一份: "全量比较，和覆盖全部 owner 检查的记录" (step 1: the newest of a kind, so a
        # screen or a partial run after them reopened the delivery conditions).
        self.manifest["checks"].append(IMPORTS)
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent"), call("save_candidate", {"reason": "The implementation"}),
            call("run_checks"), call("compare_behavior"),                                         # 7, 8: complete
            call("run_checks", {"check_names": ["candidate-check-1"]}),                           # 9: a part of them
            call("compare_behavior", {"check_names": ["check-1"]}),                               # 10: a screen
            call("deliver", {"reason": "Every check passed"})), then=self.never),
            max_attempts=2, candidate_checks=GATES)  # two owner delivery checks
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)[len(FREEZE):]
        # run_checks without check_names runs the owner's delivery checks alone (S7): targeted, since no behavior
        # check runs, and yet the run of every owner check, which is what acceptance reads.
        self.assertEqual([(entry["tool"], entry["outcome"], entry["result"].get("scope")) for entry in lines[2:6]], [
            ("run_checks", "passed", "targeted"), ("compare_behavior", "checks_passed", "full"),
            ("run_checks", "passed", "targeted"), ("compare_behavior", "unverified", "targeted")])
        self.assertEqual([lines[index]["result"]["checks"] for index in (2, 4)], [2, 1])
        state = read_state(self.config)
        for kind, complete, newest in (("checks", 2, 4), ("verification", 3, 5)):
            self.assertEqual(ledger.current(state, kind)[0]["id"], lines[complete]["result"]["artifact"], kind)
            self.assertEqual(ledger.latest(state, kind)[0]["id"], lines[newest]["result"]["artifact"], kind)
        self.assertEqual(lines[6]["result"]["gaps"], ["installation_not_passed"])  # neither reopened a gap

    def test_a_candidate_with_the_same_files_keeps_their_evidence(self):
        # 证据 / step 证据绑定什么: "内容相同就复用" (step 1: bound to the candidate id, observed again).
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent", {"instructions": "good"}), call("save_candidate", {"reason": "The lookup"}),
            call("compare_behavior"),
            call("run_agent", {"instructions": "bad util"}), call("save_candidate", {"reason": "Something else"}),
            call("restore_candidate", {"candidate_id": "$6.candidate_id", "reason": "Back to the lookup"}),
            call("deliver", {"reason": "Its files passed"}, on(10, "done"))), then=self.never), max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)[len(FREEZE):]
        restored, delivered = lines[5]["result"]["candidate_id"], lines[6]["result"]
        self.assertNotIn(restored, (lines[1]["result"]["candidate_id"], lines[4]["result"]["candidate_id"]))  # a new id
        self.assertEqual((delivered["candidate"], delivered["reused_evidence"]), (restored, {"verification": {
            "artifact": lines[2]["result"]["artifact"], "candidate": lines[1]["result"]["candidate_id"]}}))
        self.assertEqual([entry["tool"] for entry in lines].count("compare_behavior"), 1)


class FreezeTests(Flow, unittest.TestCase):
    """③ 冻结: the claims of create_workspace, capture_baseline, design_leaf_tests and
    seal_contract; the flows 先看覆盖和知识 (the coverage capture_baseline returns; the knowledge only after the
    seal), 重新准备环境，再采一次基线, 分批设计测试 and 基线不安全."""
    RECIPE = [{"name": "setup", "argv": [sys.executable, "-c", "pass"]}]
    designer = flexible_freeze.DesignCallTests.designer

    def test_the_original_prepared_again_is_captured_again_before_the_freeze_goes_on(self):
        # ③ 冻结 / flow 重新准备环境，再采一次基线: "三步里都可以做；原版的基线会全部作废，所以要重采".
        with self.assertRaises(Enough):
            self.drive(rounds(answer(
                call("create_workspace"), call("capture_baseline"),
                call("prepare_environment", {"target": "original"}),             # 3: after a step of the freeze
                call("seal_contract"),                                           # 4: on the baseline from before
                call("capture_baseline", {}, on(4, "blocked")),                  # 5
                call("seal_contract", {}, on(5, "ready"))), then=enough), prepare_checks=self.RECIPE)
        self.assertEqual(self.ran(1), [
            ("create_workspace", "ok", "created"), ("capture_baseline", "ok", "ready"),
            ("prepare_environment", "ok", "passed"), ("seal_contract", "blocked", "blocked"),
            ("capture_baseline", "ok", "ready"), ("seal_contract", "ok", "done")])
        lines = self.lines(1)
        self.assertIn("which was prepared since (revision 1)", lines[3]["result"]["reason"])
        self.assertFalse(lines[4]["result"]["reused"])  # the original's baseline from before was void
        self.assertNotEqual(lines[4]["result"]["artifact"], lines[1]["result"]["artifact"])
        self.assertEqual(lines[2]["result"]["original_environment_revision"], 1)

    def test_tests_are_designed_for_some_leaves_then_for_the_rest_before_the_seal(self):
        # ③ 冻结 / flow 分批设计测试: "可以指定叶节点、重复调用", and step design_leaf_tests: "可以指定叶节点，
        # 封存前可重复调用" (step 1: once, for every target). A design that committed files owes a capture, which
        # is the step before the seal (before: the design captured inside itself, every time it accepted a test).
        self.excluded = ()
        frozen.DesignJob.repository(self, flexible_freeze.WEAK)  # extra has no valid test, nor the first design

        def answers(context):
            if context["round"] == 1:
                return answer(call("create_workspace"), call("capture_baseline"))
            if context["round"] == 2:  # the key leaves first
                return answer(call("design_leaf_tests", {"leaves": ["extra"]}))
            if context["round"] == 3:  # read the result: extra is still open; its designer answers better now
                self.designer(design.JOB_TEST)
                return answer(call("design_leaf_tests"), call("capture_baseline", {}, on(1, "done")),
                              call("seal_contract", {}, on(2, "ready")))
            return enough(context)
        with self.assertRaises(Enough):
            self.drive(answers, check_validation={**design.POLICY, "strict": False, "runner_argv": self.writer,
                                                  "budget_seconds": 1200})
        self.assertEqual(self.rounds_asked(), [1, 2, 3])
        first, = self.lines(2)
        self.assertEqual((first["outcome"], first["params"], first["result"]["plan_changed"]),
                         ("done", {"leaves": ["extra"]}, False))
        self.assertEqual(self.ran(3), [("design_leaf_tests", "ok", "done"), ("capture_baseline", "ok", "ready"),
                                       ("seal_contract", "ok", "done")])
        self.assertTrue(self.lines(3)[0]["result"]["recapture_owed"])
        second = self.lines(3)[0]["result"]
        self.assertTrue(second["plan_changed"])
        record = json.loads((self.job_dir / "designed-tests.json").read_text())
        self.assertEqual([item["leaves"] for item in record["calls"]], [["extra"], ["extra"]])
        self.assertEqual(len(record["accepted"]), 1)
        # Only the design that accepted a test owed a capture: the seal froze that one.
        baselines = [item["id"] for item in ledger.index(read_state(self.config).history) if item["kind"] == "baseline"]
        self.assertEqual(baselines, [self.lines(1)[1]["result"]["artifact"], self.lines(3)[1]["result"]["artifact"]])
        self.assertFalse(self.lines(3)[1]["result"]["reused"])

    def test_an_unsafe_baseline_blocks_the_seal_and_the_controller_captures_again(self):
        # ③ 冻结 / flow 基线不安全: "封存返回 blocked，job 不会终止，controller 可以处理" (step 1: the seal in the
        # same batch raised and the job ended for good). Already so on this branch (B37 of the fix branch).
        from nanolize import baseline_guard
        capture, unsafe = baseline_guard.capture, []

        def first_unsafe(*arguments, **options):
            result = capture(*arguments, **options)
            if not unsafe:  # the first capture's checks changed frozen inputs; the cause is gone after it
                unsafe.append(result["baseline"].setdefault("issues", []))
                result["baseline"]["issues"].append({"code": "checks_modified_inputs", "detail": "changed"})
            return result
        with patch.object(baseline_guard, "capture", side_effect=first_unsafe):
            result = self.drive(rounds(
                answer(call("create_workspace"), call("capture_baseline"), call("seal_contract")),
                delegate("deliver", 20, call("capture_baseline", {"force": True}),
                         call("seal_contract", {}, on(1, "ready"))), then=self.never))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.ran(1), [("create_workspace", "ok", "created"), ("capture_baseline", "ok", "failed"),
                                       ("seal_contract", "blocked", "blocked")])
        self.assertTrue(self.lines(1)[1]["result"]["unsafe"])
        self.assertIn("The original baseline is unsafe", self.lines(1)[2]["result"]["reason"])
        # The job went on: the controller was asked again, captured anew and sealed, then delegated the rest.
        self.assertEqual(self.ran(2)[:2], [("capture_baseline", "ok", "ready"), ("seal_contract", "ok", "done")])
        self.assertEqual([tool for tool, status, _ in self.ran(2)[2:]],
                         ["run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"])

    def test_a_step_the_leaf_test_policy_turns_off_is_left_out_of_a_controllers_freeze(self):
        # ③ 冻结 / a step the policy turns off: "策略关闭时可以跳过", and create_workspace:
        # "返回就绪结论和必经的步骤". The job has no leaf test policy: its freeze does not need the design.
        with self.assertRaises(Enough):
            self.drive(rounds(answer(call("create_workspace")),
                              answer(call("capture_baseline"), call("seal_contract", {}, on(1, "ready"))),
                              then=enough))
        created = self.lines(1)[0]["result"]
        self.assertEqual((created["readiness"], created["readiness_issues"], created["leaf_test_policy"],
                          created["freeze_steps"]), ("ready", [], None, ["create_workspace", "capture_baseline",
                                                                         "seal_contract"]))
        tools = {item["name"]: item["blocked"] for item in self.contexts[1]["tools"]}
        self.assertEqual((tools["capture_baseline"], tools["design_leaf_tests"]), (None, "Run capture_baseline first"))
        self.assertNotIn("write_test_facts", tools)  # no job has a step that writes test facts
        self.assertEqual(self.contexts[1]["advice"]["step"]["tool"], "capture_baseline")  # the mainline skips it too
        self.assertEqual(self.ran(2), [("capture_baseline", "ok", "ready"), ("seal_contract", "ok", "done")])
        self.assertNotIn("design_leaf_tests", [entry["tool"] for entry in self.ops()])

    def test_a_step_the_policy_turns_off_says_so_when_it_is_called(self):
        # ③ 冻结 / a step the policy turns off: "返回失败原因": a call that designs nothing says why (not_run design_off).
        with self.assertRaises(Enough):
            self.drive(rounds(answer(call("create_workspace"), call("capture_baseline"), call("design_leaf_tests")),
                              then=enough))
        self.assertEqual(self.lines(1)[2]["result"], {"outcome": "not_run", "reason": "design_off", "plan_changed": False})

    def test_the_design_aims_at_the_leaves_the_capture_names_and_the_seal_lists_its_caps(self):
        # ③ 冻结 / flow 先看覆盖和知识，再决定怎么设计, as step 2 has it: the coverage is what capture_baseline returns
        # (audit_coverage is hidden from the controller), read before the design. Page issue: the knowledge is
        # written at the seal, so get_knowledge before it is refused (a look: the batch goes on); after the seal the
        # records are in the round's workspace. And the steps' claims: create_workspace "返回就绪结论和必经的步骤",
        # capture_baseline "返回是否可用、哪些叶节点缺测试",
        # design_leaf_tests (per leaf), seal_contract "返回状态上限和原因".
        self.excluded = ()
        frozen.DesignJob.repository(self)  # leaf extra has no valid test; its designer answers one that is kept
        records = {}

        def answers(context):
            if context["round"] == 1:
                return answer(call("create_workspace"), call("get_knowledge", {"capability_id": "core"}),
                              call("capture_baseline"))
            if context["round"] == 2:  # the design aimed at the leaves the capture named
                captured = next(item for item in context["last_results"] if item["tool"] == "capture_baseline")
                return answer(call("design_leaf_tests", {"leaves": captured["result"]["leaves_without_valid_test"]}),
                              call("capture_baseline", {}, on(1, "done")), call("seal_contract", {}, on(2, "ready")))
            if context["round"] == 3:  # sealed: the knowledge is the round's files now
                records.update({path.name: json.loads(path.read_text())
                                for path in (self.workspace / "knowledge").glob("*.json")})
                return answer(call("get_knowledge", {"capability_id": "extra", "limit": 5}))
            return enough(context)
        with self.assertRaises(Enough):
            self.drive(answers, check_validation={**design.POLICY, "strict": False, "runner_argv": self.writer,
                                                  "budget_seconds": 1200})
        created, looked, captured = (entry["result"] for entry in self.lines(1))
        self.assertEqual((created["readiness"], created["leaf_test_policy"], created["freeze_steps"]),
                         ("ready", {"design": True, "knockout_scope": "declared", "scenarios": "designed",
                                    "strict": False}, ["create_workspace", "capture_baseline",
                                                       "design_leaf_tests", "seal_contract"]))
        self.assertEqual(self.ran(1)[1], ("get_knowledge", "blocked", "blocked"))
        self.assertIn("it is written when the contract is sealed", looked["reason"])
        self.assertEqual((captured["usable"], captured["problems"], captured["leaves_without_valid_test"]),
                         (True, [], ["extra"]))
        designed, again, sealed = (entry["result"] for entry in self.lines(2))
        self.assertEqual(self.lines(2)[0]["params"], {"leaves": ["extra"]})
        self.assertEqual((again["reused"], again["leaves_without_valid_test"]), (False, []))  # the capture it owed
        (leaf,) = designed["per_leaf"]
        self.assertEqual((designed["outcome"], designed["plan_changed"], leaf["leaf"], leaf["accepted"],
                          designed["recapture_owed"]), ("done", True, "extra", 1, True))
        self.assertEqual(sealed["caps"], [{"gap": "installation_not_passed", "reason": "not_configured"}])
        self.assertEqual(self.contexts[2]["caps"], sealed["caps"])  # every round after the seal shows them
        self.assertEqual(sorted(records), ["_global.json", "app.json", "core.json", "extra.json", "index.json"])
        self.assertEqual(self.ran(3), [("get_knowledge", "ok", None)])
        found = self.lines(3)[0]["result"]
        self.assertEqual({item["id"] for item in found["matches"]} - {item["id"] for item in records["extra.json"]
                                                                     ["contracts"]}, set())


class RewriteTests(Flow, unittest.TestCase):
    """⑤ 重写: run_agent, save_candidate; the flows 并行试两种写法, 回到较好的旧候选, 合并两个候选的文件,
    修复之前先查 (the round's knowledge files and the context's issues) and author 的输出被拒 (修复分组并行 is
    step 3's); and an author call of role optimize, which a controller chooses itself in a job whose owner named
    the number of optimization attempts."""

    def test_a_rejected_save_is_answered_in_the_same_batch_by_a_retry_written_beforehand(self):
        # ⑤ 重写 / flow author 的输出被拒: "可以预先写好这个分支，被拒时在同一批里再来一次".
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN,
            call("run_agent", {"role": "implement", "instructions": "good tests"}),          # 5: a test of its own
            call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),  # 6: rejected
            call("run_agent", {"role": "repair", "instructions": "good clean"}, on(6, "rejected")),  # 7: the branch
            call("save_candidate", {"reason": "Without the test"}, on(7, "completed")),     # 8
            call("compare_behavior", {}, on(6, "done")),                                    # 9: not triggered
            call("compare_behavior", {}, on(8, "done")),                                    # 10
            call("deliver", {"reason": "It passed"}, on(10, "checks_passed"))), then=self.never),
            max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.rounds_asked(), [1])  # the rejection took no round
        self.assertEqual(self.ran(1)[len(FREEZE):], [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "rejected"), ("run_agent", "ok", "completed"),
            ("save_candidate", "ok", "done"), ("compare_behavior", "not_triggered", "not_triggered"),
            ("compare_behavior", "ok", "checks_passed"), ("deliver", "ok", "completed_with_gaps")])
        # The retry was told why its drafts were refused: "带着被拒的原因".
        refused = self.lines(1)[len(FREEZE) + 1]["result"]
        self.assertEqual(self.seen(2)["rejected_output"]["reason"], refused["reason"])
        self.assertNotIn("rejected_output", self.seen(1))
        self.assertEqual(ledger.candidate(read_state(self.config)), self.lines(1)[len(FREEZE) + 3]["result"]["candidate_id"])

    def test_two_ways_are_built_written_saved_restored_and_compared_in_one_batch(self):
        # ⑤ 重写 / flow 并行试两种写法: "同一批里用 $N.workspace_id 引用，不多轮" (step 1: the random ids
        # of the workspaces could only be named a round later).
        self.instructed()
        first = answer(
            *FROZEN,
            call("create_implementation_workspace", {"reason": "The first way"}),                       # 5
            call("create_implementation_workspace", {"reason": "The second way"}),                      # 6
            call("run_workspace_agents", {"requests": [{"workspace_id": "$5.workspace_id", "instructions": "bad"},
                                                       {"workspace_id": "$6.workspace_id", "instructions": "good"}]}),
            call("save_workspace_candidate", {"workspace_id": "$5.workspace_id", "reason": "The first way"},
                 on(7, "done")),                                                                         # 8
            call("save_workspace_candidate", {"workspace_id": "$6.workspace_id", "reason": "The second way"},
                 on(7, "done")),                                                                         # 9
            call("restore_candidate", {"candidate_id": "$8.candidate_id", "reason": "Try the first way"}),  # 10
            call("compare_behavior"),                                                                    # 11
            call("restore_candidate", {"candidate_id": "$9.candidate_id", "reason": "Try the second way"}),  # 12
            call("compare_behavior"))                                                                    # 13

        def answers(context):
            if context["round"] == 1:
                return first
            if context["round"] == 2:  # the second way passed: it is the current candidate
                return answer(call("select_candidate", {"candidate_id": context["head"]["candidate"],
                                                        "reason": "The way that passed"}),
                              call("deliver", {"reason": "The way that passed"}, on(1, "selected")))
            return self.never(context)
        result = self.drive(answers, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.rounds_asked(), [1, 2])
        lines = self.lines(1)[len(FREEZE):]
        self.assertEqual([(entry["tool"], entry["status"], entry["outcome"]) for entry in lines], [
            ("create_implementation_workspace", "ok", "created"), ("create_implementation_workspace", "ok", "created"),
            ("run_workspace_agents", "ok", "done"), ("save_workspace_candidate", "ok", "saved"),
            ("save_workspace_candidate", "ok", "saved"), ("restore_candidate", "ok", "done"),
            ("compare_behavior", "ok", "regressed"), ("restore_candidate", "ok", "done"),
            ("compare_behavior", "ok", "checks_passed")])
        # The ids made in the batch were what its later calls named.
        workspaces = [lines[index]["result"]["workspace_id"] for index in (0, 1)]
        self.assertEqual([request["workspace_id"] for request in lines[2]["params"]["requests"]], workspaces)
        self.assertEqual([lines[index]["params"]["workspace_id"] for index in (3, 4)], workspaces)
        saved = [lines[index]["result"]["candidate_id"] for index in (3, 4)]
        self.assertEqual([lines[index]["params"]["candidate_id"] for index in (5, 7)], saved)
        # Both ways were compared, each on its own restored files; two author calls, both in workspaces.
        self.assertEqual([lines[index]["binding"]["candidate"] for index in (6, 8)],
                         [lines[index]["result"]["candidate_id"] for index in (5, 7)])
        self.assertEqual(read_state(self.config).progress["author_attempts"], 2)
        self.assertEqual(self.ran(2), [("select_candidate", "ok", "selected"), ("deliver", "ok", "completed_with_gaps")])

    def test_an_older_better_candidate_is_selected_with_its_evidence_and_unsaved_drafts_only_when_discarded(self):
        # ⑤ 重写 / flow 回到较好的旧候选: "内容相同就复用证据；要覆盖未保存的草稿时必须显式确认".
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"role": "implement"}),                     # B2: two parts tests fail
                   call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done"))),
            answer(call("run_agent", {"role": "repair"}),                                 # B4: more of them fail
                   call("save_candidate", {"reason": "A repair"}, on(1, "completed")),
                   call("compare_behavior", {}, on(2, "done"))),
            answer(call("run_agent", {"role": "repair"}),                                 # drafts no save takes
                   call("select_candidate", {"candidate_id": "candidate-1", "reason": "The fewest failures"}),
                   call("select_candidate", {"candidate_id": "candidate-1", "reason": "The fewest failures",
                                             "discard_drafts": True}, on(2, "blocked")),
                   call("deliver", {"reason": "The fewest failures"}, on(3, "done"))), then=self.never),
            bodies=[repair.B2, repair.B4, repair.B4], max_attempts=3)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        compared = [entry for entry in self.ops() if entry["tool"] == "compare_behavior"]
        self.assertEqual([entry["outcome"] for entry in compared], ["regressed", "regressed"])
        self.assertLess(compared[0]["result"]["failures"], compared[1]["result"]["failures"])  # the newer is worse
        self.assertEqual(self.ran(3), [("run_agent", "ok", "completed"), ("select_candidate", "blocked", "blocked"),
                                       ("select_candidate", "ok", "done"), ("deliver", "ok", "delivered_with_failures")])
        refused = self.lines(3)[1]["result"]["reason"]
        self.assertIn("author call 3 (behavior_repair) are not saved", refused)
        self.assertIn("discard_drafts=true", refused)
        # The older candidate's files came back under a new id, with the comparison of those files: none again.
        delivered = self.lines(3)[3]
        restored = self.lines(3)[2]["result"]["candidate_id"]
        self.assertEqual(delivered["result"]["candidate"], restored)
        self.assertEqual(delivered["result"]["reused_evidence"],
                         {"verification": {"artifact": compared[0]["result"]["artifact"], "candidate": "candidate-1"}})
        self.assertEqual(len(compared), 2)  # nothing was compared after the selection
        self.assertEqual(self.rounds_asked(), [1, 2, 3])

    def test_two_candidates_files_are_listed_and_compared_before_the_parts_of_each_are_merged(self):
        # ⑤ 重写 / flow 合并两个候选的文件: "先列出文件、比较两个候选，再决定合并哪些" (step 1: neither tool
        # existed, and the paths were guessed from a change summary).
        self.instructed()
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "good"}),                 # the lookup, alone
                   call("save_candidate", {"reason": "The lookup"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done")),
                   call("run_agent", {"instructions": "bad util"}),                       # a helper, a worse lookup
                   call("save_candidate", {"reason": "A helper"}, on(8, "completed")),
                   call("compare_behavior", {}, on(9, "done"))),
            answer(call("list_candidate_files", {"candidate_id": "candidate-1"}),
                   call("list_candidate_files", {"candidate_id": "candidate-2"}),
                   call("compare_candidates", {"a": "candidate-1", "b": "candidate-2"})),
            answer(call("merge_candidate_parts", {"reason": "The first lookup and the second helper", "parts": [
                       {"candidate_id": "candidate-1", "paths": ["core.py"]},
                       {"candidate_id": "candidate-2", "paths": ["util.py"]}]}),
                   call("compare_behavior", {}, on(1, "done")),
                   call("deliver", {"reason": "The merge passed"}, on(2, "checks_passed"))), then=self.never),
            max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([outcome for tool, _, outcome in self.ran(1) if tool == "compare_behavior"],
                         ["checks_passed", "regressed"])
        # The round that only looked was usable; what it read is the next round's.
        state = read_state(self.config)
        looked = next(entry["result"] for entry in self.ops("decision") if entry["result"]["round"] == 2)
        self.assertEqual((controller._effect(state, looked), controller._unusable(state, looked)), ("looked", False))
        read = {item["tool"] + str(index): item["result"] for index, item in enumerate(self.contexts[2]["last_results"])}
        self.assertEqual([row["path"] for row in read["list_candidate_files0"]["files"]], ["core.py"])
        self.assertEqual([row["path"] for row in read["list_candidate_files1"]["files"]], ["core.py", "util.py"])
        self.assertEqual((read["compare_candidates2"]["only_in_b"], [row["path"] for row in read["compare_candidates2"]
                                                                     ["changed"]]), (["util.py"], ["core.py"]))
        self.assertEqual(self.ran(3), [("merge_candidate_parts", "ok", "done"), ("compare_behavior", "ok", "checks_passed"),
                                       ("deliver", "ok", "completed_with_gaps")])
        self.assertEqual(((self.job_dir / "worktree" / "core.py").read_text(),
                          (self.job_dir / "worktree" / "util.py").read_text()), (GOOD, UTIL))

    def test_a_repair_is_decided_on_the_knowledge_and_history_the_round_reads_without_a_call(self):
        # ⑤ 重写 / flow 修复之前先查: "知识直接读工作区里的文件，不占调用；查询的一轮也不算失败" (step 1: a round of
        # its own with get_knowledge and get_feedback_history, unusable). The round reads the capability's records
        # (knowledge/core.json) and the failure the context's handoff and issues.jsonl carry, and repairs that issue in
        # the same batch: no look call, no round of its own. (get_feedback_history, the page's, is hidden by S8.)
        self.instructed()
        read = {}

        def answers(context):
            if context["round"] == 1:
                return answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                              call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                              call("compare_behavior", {}, on(6, "done")))
            if context["round"] == 2:
                knowledge = self.workspace / "knowledge"
                read.update(core=json.loads((knowledge / "core.json").read_text()),
                            index=json.loads((knowledge / "index.json").read_text()),
                            issues=[json.loads(line) for line in (self.workspace / "issues.jsonl").read_text().splitlines()],
                            handoff=context["handoff"], history=context["repair_history"])
                issue, contract = context["handoff"]["issues"][0], read["core"]["contracts"][0]["id"]
                return answer(call("run_agent", {"role": "repair", "instructions": "good keep " + contract,
                                                 "capabilities": issue["capabilities"], "issue_ids": [issue["id"]]}),
                              call("save_candidate", {"reason": "The repair"}, on(1, "completed")),
                              call("compare_behavior", {}, on(2, "done")),
                              call("deliver", {"reason": "The repair passed"}, on(3, "checks_passed")))
            return self.never(context)
        result = self.drive(answers, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.rounds_asked(), [1, 2])
        self.assertEqual([tool for tool, _, _ in self.ran(2)], ["run_agent", "save_candidate", "compare_behavior",
                                                                  "deliver"])
        # What the round read: core's contracts (every one the index names for it) and the failed check's issue.
        self.assertEqual(read["core"]["capability"]["id"], "core")
        self.assertEqual(sorted(item["id"] for item in read["core"]["contracts"]),
                         sorted(read["index"]["contract_ids_by_capability"]["core"]))
        (issue,) = read["handoff"]["issues"]
        self.assertEqual(([item["id"] for item in read["issues"]], issue["failure"]["id"], issue["capabilities"]),
                         ([issue["id"]], "check-1", ["core"]))
        self.assertEqual(read["history"]["repeated_failure_issue_ids"], [])
        # The author was told what the round chose from it.
        told = self.seen(2)
        self.assertEqual((told["controller_request"]["issue_ids"], told["controller_request"]["capabilities"]),
                         ([issue["id"]], ["core"]))
        self.assertIn(read["core"]["contracts"][0]["id"], told["controller_request"]["instructions"])

    def test_a_save_of_the_same_files_keeps_their_evidence(self):
        # ⑤ 重写 / step save_candidate: "内容相同的候选复用证据" (step 1: a new candidate, whose evidence was
        # observed again).
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent", {"instructions": "good"}), call("save_candidate", {"reason": "The lookup"}),
            call("compare_behavior"),
            call("run_agent", {"instructions": "good"}),                                  # the same files again
            call("save_candidate", {"reason": "Written again"}, on(8, "completed")),
            call("deliver", {"reason": "Its files passed"}, on(9, "done"))), then=self.never), max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)[len(FREEZE):]
        self.assertEqual([(entry["tool"], entry["outcome"]) for entry in lines], [
            ("run_agent", "completed"), ("save_candidate", "done"), ("compare_behavior", "checks_passed"),
            ("run_agent", "completed"), ("save_candidate", "done"), ("deliver", "completed_with_gaps")])
        self.assertEqual([lines[index]["result"]["unchanged"] for index in (1, 4)], [False, True])
        self.assertEqual(lines[5]["result"]["reused_evidence"], {"verification": {
            "artifact": lines[2]["result"]["artifact"], "candidate": lines[1]["result"]["candidate_id"]}})
        self.assertEqual(lines[5]["result"]["candidate"], lines[4]["result"]["candidate_id"])

    def test_the_save_tools_say_a_candidate_with_files_already_observed_keeps_that_evidence(self):
        # ⑤ 重写 / step save_candidate: "内容相同的候选复用证据", which the test above shows. The tools' own descriptions
        # (the job tool catalog: nanolize job-tools, the host's job_state) still said every new candidate needs evidence
        # of its own: save_candidate's "Evidence is bound to a candidate, so a new one needs its own", and
        # save_workspace_candidate's "the result needs its own evidence" (restore_candidate's, merge_candidate_parts'
        # and select_candidate's said the reuse since plan S1).
        for name in ("save_candidate", "save_workspace_candidate", "restore_candidate", "merge_candidate_parts",
                     "select_candidate"):
            summary = lookup(name).summary
            self.assertIn("evidence_reuse", summary, name)
            self.assertIn("same files", summary, name)
        self.assertNotIn("Evidence is bound to a candidate, so a new one needs its own", lookup("save_candidate").summary)

    def test_an_author_call_writes_the_whole_selection_at_once(self):
        # ⑤ 重写 / step run_agent: "整个选择范围一次写完" (as in step 1). Both capabilities selected and scopes
        # of one capability each: one author call, one session, for both (step 3 writes them scope by scope).
        self.excluded = ()
        self.instructed()
        with patch.object(scopes, "MAX_TOKENS", 1), self.assertRaises(Enough):
            self.drive(rounds(answer(*FROZEN, call("run_agent", {"role": "implement"})), then=enough), max_attempts=2)
        self.assertEqual([scope["capabilities"] for scope in self.contexts[1]["scopes"]], [["core"], ["extra"]])
        called = self.lines(1)[-1]
        self.assertEqual((called["tool"], called["outcome"], called["result"]["attempt"]), ("run_agent", "completed", 1))
        self.assertEqual((self.job_dir / "authoring" / ".nanolize-rewrite" / "count").read_text(), "1")  # one session
        request = self.seen(1)["controller_request"]
        self.assertNotIn("scope", request)
        self.assertNotIn("scope_brief", self.seen(1))

    def test_an_optimization_that_breaks_behavior_goes_back_to_the_candidate_that_passed(self):
        # ⑤ 重写 / an optimization of the controller's own: "优化破坏了行为时，回到之前通过的候选". The owner named three
        # optimization attempts: under the default a call for a candidate that passed is refused as one that could
        # only be for size (advice.size_only). Authors: the lookup, an optimization that breaks it, another that
        # keeps it (other files than the first's, whose comparison would stand).
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"role": "implement"}),
                   call("save_candidate", {"reason": "The lookup"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done"))),
            answer(call("run_agent", {"role": "optimize"}),
                   call("save_candidate", {"reason": "An optimization"}, on(1, "completed")),
                   call("compare_behavior", {}, on(2, "done")),
                   call("restore_candidate", {"candidate_id": "candidate-1", "reason": "Back to the lookup that "
                                              "passed"}, on(3, "regressed"))),
            answer(call("run_agent", {"role": "optimize"}),
                   call("save_candidate", {"reason": "Another optimization"}, on(1, "completed")),
                   call("compare_behavior", {}, on(2, "done")),
                   call("deliver", {"reason": "It keeps the behavior"}, on(3, "checks_passed"))),
            then=self.never), bodies=[fixture.GOOD, fixture.BAD, fixture.GOOD + "# fewer steps\n"],
            max_attempts=5, max_optimization_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.ran(1)[len(FREEZE):], [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"),
            ("compare_behavior", "ok", "checks_passed")])
        self.assertEqual(self.ran(2), [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"), ("compare_behavior", "ok", "regressed"),
            ("restore_candidate", "ok", "done")])
        self.assertEqual(self.ran(3), [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"), ("compare_behavior", "ok", "checks_passed"),
            ("deliver", "ok", "completed_with_gaps")])
        self.assertEqual([entry["result"]["mode"] for entry in self.ops() if entry["tool"] == "run_agent"],
                         ["initial", "task_optimization", "task_optimization"])
        # The owner's limit is three optimizations; each call spent one. The advice asks for none: a candidate that
        # passed is delivered, so each was the controller's own choice.
        self.assertEqual([context["budget"]["optimization_attempts_left"] for context in self.contexts], [3, 3, 2])
        self.assertEqual([context["advice"]["next"]["action"] for context in self.contexts[1:]], ["deliver", "deliver"])
        self.assertEqual(read_state(self.config).progress["optimization_attempts"], 2)

    def test_an_optimization_beyond_the_owners_limit_is_refused_and_a_branch_delivers_what_there_is(self):
        # ⑤ 重写 / an optimization of the controller's own: the owner's limit (max_optimization_attempts, here one):
        # a call past it is refused before any author starts, and the batch's branch goes on to the delivery.
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent"),
            call("save_candidate", {"reason": "The lookup"}), call("compare_behavior"),      # 7: passed
            call("run_agent", {"role": "optimize"}, on(7, "checks_passed")),                # 8: the one allowed
            call("save_candidate", {"reason": "An optimization"}, on(8, "completed")),
            call("compare_behavior", {}, on(9, "done")),                                    # 10: passed again
            call("run_agent", {"role": "optimize"}, on(10, "checks_passed")),               # 11: past the limit
            call("deliver", {"reason": "No optimization is left"}, on(11, "blocked"))), then=self.never),
            bodies=[fixture.GOOD, fixture.GOOD + "# fewer steps\n"], max_attempts=5, max_optimization_attempts=1)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.contexts[0]["budget"]["optimization_attempts_left"], 1)
        refused = self.lines(1)[-2]
        self.assertEqual((refused["tool"], refused["status"], refused["result"]["reason"]),
                         ("run_agent", "blocked", "The owner's limit on optimization calls leaves none for this request"))
        self.assertEqual(self.lines(1)[-1]["status"], "ok")
        self.assertEqual(read_state(self.config).progress["optimization_attempts"], 1)


class VerifyTests(Flow, unittest.TestCase):
    """⑥ 验证: the claims of compare_behavior and run_checks; the flows 只比较几项检查, 给检查计时 (as
    run_checks(timing=true): run_benchmark is hidden by S8), 用诊断契约只看部分检查 and 比较出现回归."""

    def test_a_targeted_comparison_never_displaces_the_full_one_before_or_after_it(self):
        # ⑥ 验证 / flow 只比较几项检查: "不再顶掉全量比较，随时可以做" (step 1: after a full comparison passed, it
        # reopened the delivery conditions).
        self.manifest["checks"].append(IMPORTS)
        self.instructed()
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                   call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done"))),
            answer(call("run_agent", {"role": "repair", "instructions": "good"}),
                   call("save_candidate", {"reason": "The repair"}, on(1, "completed")),
                   # The failed check first: a screen that finds no failure says unverified (the checks it left
                   # out are; decision 40 keeps the word), so the full comparison runs after either word.
                   call("compare_behavior", {"check_names": ["check-1"]}, on(2, "done")),
                   call("compare_behavior", {}, on(3, "checks_passed", "unverified")),
                   call("compare_behavior", {"check_names": ["check-1"]}, on(4, "checks_passed")),  # and again
                   call("deliver", {"reason": "The repair passed"}, on(4, "checks_passed"))), then=self.never),
            max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        second = self.lines(2)
        self.assertEqual([(entry["tool"], entry["outcome"], entry["result"].get("scope")) for entry in second], [
            ("run_agent", "completed", None), ("save_candidate", "done", None),
            ("compare_behavior", "unverified", "targeted"), ("compare_behavior", "checks_passed", "full"),
            ("compare_behavior", "unverified", "targeted"), ("deliver", "completed_with_gaps", None)])
        self.assertEqual([second[index]["result"]["failed_checks"] for index in (2, 4)], [[], []])
        # ⑥ 验证 / step compare_behavior: "返回未验证的检查和原因" (step 1: no word of what was not verified): a screen
        # names check-2, which it left out, under its reason; the full comparison leaves none and says the size.
        screened = second[2]["result"]
        self.assertEqual([alias for aliases in screened["unverified"].values() for alias in aliases], ["check-2"])
        self.assertEqual(screened["unverified_checks"], 1)
        full = second[3]["result"]
        self.assertEqual(full["unverified"], {})
        self.assertEqual(sorted(full["size"]), ["baseline_tokens", "complete", "retained_percent", "status",
                                                "target_tokens", "total_tokens"])
        # What acceptance read is the full comparison, newer screens beside it.
        state = read_state(self.config)
        self.assertEqual(ledger.current(state, "verification")[0]["id"], second[3]["result"]["artifact"])
        self.assertEqual(ledger.latest(state, "verification")[0]["id"], second[4]["result"]["artifact"])
        self.assertEqual(result["result"]["acceptance"]["gaps"], ["installation_not_passed"])

    def test_run_checks_runs_the_owners_checks_by_default_and_a_timing_run_displaces_no_evidence(self):
        # ⑥ 验证 / step run_checks: "默认只跑 owner 检查" (step 1: every behavior check again), and flow 给检查计时 as
        # step 2 has it: run_checks(timing=true) (the page's run_benchmark is hidden by S8): "不再顶掉任何证据".
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent"), call("save_candidate", {"reason": "The implementation"}),
            call("run_checks"),                                                     # 7: the owner's checks alone
            call("compare_behavior"),                                               # 8
            call("run_checks", {"check_names": ["check-1"], "timing": True}),        # 9: how long one check takes
            call("deliver", {"reason": "Every check passed"}, on(8, "checks_passed"))), then=self.never),
            max_attempts=2, candidate_checks=GATES)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        lines = self.lines(1)[len(FREEZE):]
        ran, timed = lines[2]["result"], lines[4]["result"]
        self.assertEqual((ran["outcome"], ran["checks"], ran["passed"]), ("passed", 2, 2))
        state = read_state(self.config)
        record = ledger.get(self.job_dir, state.history, ran["artifact"])
        self.assertEqual(([row["name"] for row in record["results"]], record["behavior"]), (["gate-1", "gate-2"], []))
        self.assertNotIn("seconds", ran)
        self.assertEqual((sorted(timed["seconds"]), bool(timed["limitations"])), (["check-1"], True))
        self.assertEqual(ledger.current(state, "checks")[0]["id"], ran["artifact"])  # the timing run displaced nothing
        self.assertEqual(ledger.latest(state, "checks")[0]["id"], timed["artifact"])
        self.assertEqual(lines[5]["result"]["gaps"], ["installation_not_passed"])

    def test_a_diagnostic_contract_and_the_whole_one_again_are_a_round_trip_a_controller_can_still_take(self):
        # ⑥ 验证 / flow 用诊断契约只看部分检查: "仍然可用，但定向比较已经够用，通常不需要". The way back still
        # takes the capture as a step of its own. What that step costs has changed: the complete contract saved
        # with no selection holds the requirements whole, so the baseline they were sealed with is its
        # baseline, and the capture finds it and runs no check. Before, a baseline belonged to one contract by
        # its id, and the way back ran every check of the original again.
        self.manifest["checks"].append(IMPORTS)
        self.instructed()
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                   call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done"))),
            answer(call("save_contract", {"reason": "Diagnose the failing check", "check_names": ["check-1"]}),
                   call("capture_baseline", {}, on(1, "saved")),
                   call("run_agent", {"role": "repair", "instructions": "good"}, on(2, "ready")),
                   call("save_candidate", {"reason": "The repair"}, on(3, "completed")),
                   call("compare_behavior", {}, on(4, "done"))),
            answer(call("save_contract", {"reason": "Back to every check"}),
                   call("capture_baseline", {}, on(1, "saved")),
                   call("compare_behavior", {}, on(2, "ready")),
                   call("deliver", {"reason": "It passes every check"}, on(3, "checks_passed"))), then=self.never),
            max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual([(tool, outcome) for tool, _, outcome in self.ran(2)], [
            ("save_contract", "saved"), ("capture_baseline", "ready"), ("run_agent", "completed"),
            ("save_candidate", "done"), ("compare_behavior", "checks_passed")])
        # Under the diagnostic contract its comparison delivers nothing: the tools table says so before a call.
        blocked = {item["name"]: item["blocked"] for item in self.contexts[2]["tools"]}
        self.assertEqual(blocked["deliver"], acceptance.UNDELIVERABLE["diagnostic"])
        self.assertEqual(self.contexts[2]["advice"]["step"]["tool"], "save_contract")  # the mainline goes back too
        self.assertEqual([(tool, outcome) for tool, _, outcome in self.ran(3)], [
            ("save_contract", "saved"), ("capture_baseline", "ready"), ("compare_behavior", "checks_passed"),
            ("deliver", "completed_with_gaps")])
        sealed, narrowed, back = (self.lines(number)[index]["result"]
                                  for number, index in ((1, FREEZE.index("capture_baseline")), (2, 1), (3, 1)))
        # The diagnostic contract's baseline is its own, of the one check it names. The complete contract's is
        # the sealed one again: the same artifact, so what was exported at the seal is not stale.
        self.assertEqual((narrowed["reused"], narrowed["executed_checks"]), (False, 1))
        self.assertEqual((back["reused"], back["executed_checks"], back["artifact"]), (True, 0, sealed["artifact"]))
        diagnostic, whole = (self.lines(number)[0]["result"]["contract"] for number in (2, 3))
        self.assertEqual(ledger.head(read_state(self.config).progress)["contract"], whole)
        self.assertNotEqual(diagnostic, whole)

    def test_a_regression_is_repaired_in_one_round_whose_batch_delivers_too(self):
        # ⑥ 验证 / flow 比较出现回归: "仍是每次 1 轮，交付可以并入同一批" (step 1: the delivery took a round of
        # its own).
        self.instructed()
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                   call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done")),
                   call("select_candidate", {"candidate_id": "$6.candidate_id", "reason": "It passed"},
                        on(7, "checks_passed")),
                   call("deliver", {"reason": "It passed"}, on(8, "selected"))),
            answer(call("run_agent", {"role": "repair", "instructions": "good"}),
                   call("save_candidate", {"reason": "The repair"}, on(1, "completed")),
                   call("compare_behavior", {}, on(2, "done")),
                   call("select_candidate", {"candidate_id": "$2.candidate_id", "reason": "The repair passed"},
                        on(3, "checks_passed")),
                   call("deliver", {"reason": "The repair passed"}, on(4, "selected"))), then=self.never),
            max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.rounds_asked(), [1, 2])
        self.assertEqual(self.ran(1)[len(FREEZE):], [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"), ("compare_behavior", "ok", "regressed"),
            ("select_candidate", "not_triggered", "not_triggered"), ("deliver", "not_triggered", "not_triggered")])
        self.assertEqual(self.ran(2), [
            ("run_agent", "ok", "completed"), ("save_candidate", "ok", "done"), ("compare_behavior", "ok", "checks_passed"),
            ("select_candidate", "ok", "selected"), ("deliver", "ok", "completed_with_gaps")])
        self.assertEqual(self.contexts[1]["advice"]["next"]["action"], "behavior_repair")


class DeliverTests(Flow, unittest.TestCase):
    """⑧ 交付: deliver's require; the flows 交付前先看验收 (the context's acceptance: evaluate_acceptance is hidden
    by S8), 请 owner 追加检查, 标记可疑的检查 and 交付时还有缺口."""
    INSTALLATION = {"installation_checks": [{"name": "smoke", "argv": ["{python}", "-c", "pass"]}],
                    "installation_python": sys.executable}
    REVISION = {"reason": "Observe a falsy value once more", "checks": [{
        "name": "zero-contract", "capabilities": ["core"], "compare": "exit",
        "argv": [sys.executable, "-B", "-c", "from core import read; assert read({'x': 0}, 'x', 9) == 0"]}]}

    def resume(self, answers):
        """Launch the job again, as a resume does, with ``answers`` as its controller (JobToolTests.relaunch)."""
        execution._event(self.config["job_dir"], "queued", "Resumed.", status="queued", reopen=True)
        with patch("nanolize.effort_runner.run_agent", side_effect=self.agent(answers)):
            execution._pipeline(self.config)
        self.assert_no_hidden_tool()
        return self.owner.status(self.job["job_id"])

    def test_a_delivery_that_requires_more_is_blocked_with_its_gaps_and_delivers_once_one_is_filled(self):
        # ⑧ 交付 / flow 交付时还有缺口: "deliver(require) 返回 blocked 和缺口列表，可以先去补，或确认都关不掉再交付"
        # (step 1: it delivered with the gap, for good).
        self.instructed()
        result = self.drive(rounds(
            answer(*FROZEN, call("run_agent", {"instructions": "good"}),
                   call("save_candidate", {"reason": "The implementation"}, on(5, "completed")),
                   call("compare_behavior", {}, on(6, "done")),
                   call("deliver", {"reason": "Only what reaches best_reachable", "require": "best_reachable"},
                        on(7, "checks_passed"))),
            answer(call("check_installation"),
                   call("deliver", {"reason": "Installed too", "require": "best_reachable"}, on(1, "passed"))),
            then=self.never), max_attempts=3, **self.INSTALLATION)
        self.assertEqual(result["status"], "succeeded", result)
        held = self.lines(1)[-1]
        self.assertEqual((held["tool"], held["status"], held["result"]["status"]), ("deliver", "blocked", "completed_with_gaps"))
        self.assertEqual(held["result"]["gaps"], [{"gap": "installation_not_passed", "failed": False, "closable": True}])
        # The next round read the gaps, filled the one a tool could close, and delivered.
        shown = self.contexts[1]["last_results"][-1]
        self.assertEqual((shown["tool"], shown["status"], shown["result"]["gaps"]), ("deliver", "blocked",
                                                                                     held["result"]["gaps"]))
        self.assertEqual(self.ran(2), [("check_installation", "ok", "passed"), ("deliver", "ok", "succeeded")])
        self.assertTrue(ledger.head(read_state(self.config).progress)["delivered"])

    def test_the_round_reads_where_the_job_stands_and_delivers_with_a_requirement_without_asking_for_it(self):
        # ⑧ 交付 / flow 交付前先看验收, as step 2 has it: every round's context carries the delivery acceptance report of
        # the current code (acceptance: each gap with failed and closable, the status a delivery would give now and
        # best_reachable), so no evaluate_acceptance call (hidden by S8) is needed: "每个缺口标明还能不能关闭；交付
        # 自带门槛，通常不必单独调用" (step 1: the evaluation in the delivery's batch was read by no one).
        self.instructed()

        def answers(context):
            if context["round"] == 1:
                return answer(*FROZEN, call("run_agent"),
                              call("save_candidate", {"reason": "The implementation"}, on(5, "completed")),
                              call("compare_behavior", {}, on(6, "done")))
            if context["round"] == 2:  # one gap a tool can close: close it, then deliver at the best reachable
                closable = [item["gap"] for item in context["acceptance"]["gaps"] if item["closable"]]
                self.assertIn("installation_not_passed", closable)
                return answer(call("check_installation"),
                              call("deliver", {"reason": "Nothing left to close", "require": "best_reachable"},
                                   on(1, "passed")))
            return self.never(context)
        result = self.drive(answers, max_attempts=3, **self.INSTALLATION)
        self.assertEqual(result["status"], "succeeded", result)
        self.assertIsNone(self.contexts[0]["acceptance"])  # nothing planned yet
        before = self.contexts[1]["acceptance"]
        self.assertEqual((before["status"], before["best_reachable"]), ("completed_with_gaps", False))
        self.assertEqual({item["gap"]: (item["failed"], item["closable"]) for item in before["gaps"]},
                         {"installation_not_passed": (False, True), "candidate_not_selected": (False, True)})
        self.assertEqual(self.ran(2), [("check_installation", "ok", "passed"), ("deliver", "ok", "succeeded")])
        self.assertNotIn("evaluate_acceptance", [entry["tool"] for entry in self.ops()])

    def test_require_delivers_once_every_gap_left_cannot_be_closed(self):
        # ⑧ 交付 / step deliver: "require：剩下的缺口都关不掉才交付". Without installation checks the job cannot
        # close installation_not_passed: best_reachable delivers with it, succeeded never does.
        self.instructed()
        result = self.drive(rounds(answer(
            *FROZEN, call("run_agent", {"instructions": "good"}), call("save_candidate", {"reason": "The implementation"}),
            call("compare_behavior"),
            call("deliver", {"reason": "Only a success", "require": "succeeded"}, on(7, "checks_passed")),
            call("deliver", {"reason": "Nothing left to close", "require": "best_reachable"}, on(8, "blocked"))),
            then=self.never), max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        held, delivered = self.lines(1)[-2:]
        self.assertEqual((held["status"], held["result"]["require"], held["result"]["gaps"]),
                         ("blocked", "succeeded", [{"gap": "installation_not_passed", "failed": False, "closable": False}]))
        self.assertEqual((delivered["status"], delivered["outcome"], delivered["result"]["gaps"]),
                         ("ok", "completed_with_gaps", ["installation_not_passed"]))

    def test_a_check_is_flagged_for_the_owner_and_no_verdict_changes(self):
        # ⑧ 交付 / flow 标记可疑的检查: "新增：记录下来交给 owner，不改变任何判定" (no such tool in step 1).
        self.instructed()
        reports = {}

        def answers(context):
            if context["round"] == 1:
                return answer(*FROZEN, call("run_agent", {"instructions": "bad"}),
                              call("save_candidate", {"reason": "The first implementation"}, on(5, "completed")),
                              call("compare_behavior", {}, on(6, "done")))
            reports[context["round"]] = self.report()
            if context["round"] == 2:
                compared = next(item for item in context["last_results"] if item["tool"] == "compare_behavior")
                return answer(call("flag_check", {"check": "check-1", "reason": "It pins what the contract leaves open",
                                                  "evidence": [compared["result"]["artifact"]]}))
            if context["round"] == 3:  # the way it was going: deliver what there is
                self.assertEqual([item["check"] for item in context["flagged_checks"]], ["check-1"])
                return answer(call("deliver", {"reason": "The fewest failures"}))
            return self.never(context)
        result = self.drive(answers, max_attempts=3)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        self.assertEqual(self.ran(2), [("flag_check", "ok", "recorded")])
        self.assertEqual(reports[2], reports[3])  # the delivery report before and after the flag: the same
        self.assertEqual(acceptance.delivery(self.config, reports[2])["outcome"], "delivered_with_failures")
        state = read_state(self.config)
        looked = next(entry["result"] for entry in self.ops("decision") if entry["result"]["round"] == 2)
        self.assertFalse(controller._unusable(state, looked))  # a round that only flagged is no failure
        self.assertEqual(result["result"]["flagged_checks"], [{"check": "check-1", "reason":
                                                              "It pins what the contract leaves open",
                                                              "evidence": [self.lines(1)[-1]["result"]["artifact"]]}])

    def test_a_revision_request_says_nobody_attends_and_the_owners_grant_is_frozen_compared_and_delivered(self):
        # ⑧ 交付 / flow 请 owner 追加检查: "工具表写明 owner 不在场；其余不变" (step 1: the request was only
        # recorded, the job did not wait, and the tools table did not say so). The rest is as before: the owner
        # authorizes the delivered job, which a resume freezes again, compares and delivers.
        self.instructed()

        def first(context):
            if context["round"] != 1:
                return self.never(context)
            noted = {item["name"]: item.get("note") for item in context["tools"]}
            self.assertEqual(noted["request_revision"], controller.UNATTENDED)
            return answer(*FROZEN, call("run_agent", {"instructions": "good"}),
                          call("save_candidate", {"reason": "The implementation"}, on(5, "completed")),
                          call("compare_behavior", {}, on(6, "done")),
                          call("request_revision", {"revision": self.REVISION, "wait": True}),
                          call("deliver", {"reason": "What there is now"}, on(7, "checks_passed")))
        result = self.drive(first, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        requested = self.lines(1)[-2]
        self.assertEqual((requested["tool"], requested["outcome"]), ("request_revision", "requested"))
        self.assertIn("does not wait for its owner", requested["result"]["note"])  # nothing waited for the owner
        self.assertEqual(self.lines(1)[-1]["outcome"], "completed_with_gaps")
        # The owner authorizes what was requested: the delivered job is open again.
        granted = job_debug.authorize(self.job_dir, self.REVISION, request_id=requested["result"]["request_id"],
                                      allow_execution=True)
        self.assertEqual([step["step"] for step in granted["refreeze"] if step["needed"]], ["capture_baseline"])
        seen = {}

        def again(context):
            seen.setdefault("contract", context["contract"])
            if context["round"] == 2:
                return answer(call("capture_baseline"), call("compare_behavior", {}, on(1, "ready")),
                              call("deliver", {"reason": "It passes the added check too"}, on(2, "checks_passed")))
            return self.never(context)
        resumed = self.resume(again)
        self.assertEqual(resumed["status"], "completed_with_gaps", resumed)
        self.assertEqual([step["step"] for step in seen["contract"]["refreeze"]], ["capture_baseline"])
        self.assertEqual(seen["contract"]["id"], granted["contract"])
        self.assertEqual([item["id"] for item in seen["contract"]["obligations"]], ["check-1", "check-2"])  # one added
        self.assertEqual(self.ran(2), [("capture_baseline", "ok", "ready"), ("compare_behavior", "ok", "checks_passed"),
                                       ("deliver", "ok", "completed_with_gaps")])


if __name__ == "__main__":
    unittest.main()
