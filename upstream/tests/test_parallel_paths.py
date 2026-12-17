# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The paths of step 3 of docs/workflow-evolution.html, end to end, with the owner's parallel mode on (plan P9).

The page's step 3 (v[3] of the entries happy, repair, two, parts and stall of SC in its inline script, its ‖
chips, and the step-3 claims of STAGES: a group of authors, the layers, the wider concurrency settings) is the
requirement, but for what the owner's decision 49 left out of step 3: the mainline never speculates (no automatic
speculation after a stalled repair, no speculation_rounds), and the test design is not parallel by leaf. Each test
runs a real job in its worker loop (execution._pipeline in this process, as tests/test_flexible_paths.py's paths do)
with a scripted controller that answers each round as the page's row writes it, and asserts the rounds, the calls,
their receipts and outcomes, the groups' shapes (their requests, rerun, candidates) and the job's end. The authors
are offline: tests/test_parallel_mainline.py's, which writes a module of its own for the scope it is asked for
(Scoped), and tests/test_flexible_paths.py's, which writes the body its instructions name. The owner switches the
mode on with its defaults (controller_policy parallel {"enabled": true}: max_agents 4, speculation 2, widen).

- Paths: the page's step-3 rows as tests/test_flexible_paths.py writes step 2's (its chips, conditions and
  assert_page), with the round counts the page gives, which all still hold. Where the implementation correctly does
  otherwise, the test follows the implementation and a comment names the page entry ("page issue"): a speculate
  group's versions have no id a later call of the same answer may name (run_parallel_agents returns candidate_id
  only for a split, and parse refuses a reference to a speculate group's, decision 64; a list, its candidates, is
  read in the next round, decision 43), so the restores the page puts in the group's own round come one round
  later, with the selection and the delivery behind conditions; and the mainline's speculation after a stalled
  repair is the controller's choice (decision 49). The
  repair path also leaves its verification to a delegation, and to the job's own steps once the agent stops
  answering: a split's candidate is screened before the full comparison.
- Free composition (plan section 8, criterion 4): the controller groups authors as it chooses (two of four scopes,
  five at once), splits and then speculates from the split's candidate in the same answer and merges what each
  version changed, chains a group to its comparison, selection and delivery with when and $N.candidate_id, writes
  again itself the request a merge dropped, and delegates while the mainline writes the other layers on its own.
- Off: the old-way scripts of tests/test_flexible_mainline.py with parallel {enabled: false} leave its golden, line
  for line (plan section 7, its fourth test); a step-3 script with the mode off takes step 2's mainline, every
  round's tools table says why run_parallel_agents is blocked, and the job's configuration is that of a job without
  the setting.
"""
import copy
import json
import sys
import unittest
from unittest.mock import patch

import test_flexible_mainline as golden
import test_flexible_paths as paths
import test_parallel_mainline as layered
from test_flexible_conditions import answer, call, on
from test_flexible_delivery import IMPORTS
from test_flexible_follow import delegate
from test_flexible_paths import CLEARED, DELIVER, FZ, PASSED, REGRESSED, SAVE, select
from test_next_loop import FREEZE, MAINLINE

from nanolize import check_executor, execution, job_tools, scopes
from nanolize.job_tools import ledger, read_state, workspaces
from nanolize.strategies import advice, controller, fixed

ON = {"enabled": True, "layers": True}  # the owner's controller_policy parallel: the mode on, its mainline by layer
OFF = {"enabled": False}
BLOCKED = "The parallel mode is not on (the owner's strategy.parallel.enabled)"  # run_parallel_agents' requirement
SETTINGS = {**controller.PARALLEL, **ON}  # what a job keeps of ON: max_agents 8, speculation 2, widen, layers
# An author session's report of what it used (codex's turn.completed): 100 tokens in, 10 out.
USAGE = "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 100, 'output_tokens': 10}}))\n"
AUTHOR_TOKENS = 110
# The mainline's freeze (a delegation's) of the fixture's job, which has no leaf test policy, as followed lists it.
FROZE = [(name, "ok", advice.NORMAL[name][0]) for name in MAINLINE]


def last(context, tool):
    """The result of the latest call of ``tool`` among the round's results (what the agent reads of the last round)."""
    return next(item for item in reversed(context["last_results"]) if item["tool"] == tool)["result"]


def version(number):
    """A restore of the ``number``-th version of the latest speculate group, which the round's results list
    (candidates, in request order): the agent names the versions in the round after the group's."""
    return lambda context: {"candidate_id": last(context, "run_parallel_agents")["candidates"][number - 1],
                            "reason": "Version " + str(number) + " of the group"}


def current(context):
    """select_candidate of the candidate the job holds now (the context's head)."""
    return {"candidate_id": context["head"]["candidate"], "reason": "It passes every compared check"}


def implement(*scopes_):
    """A split's requests of the first implementation, one for each scope (as the mainline's layer writes them)."""
    return [{"role": "implement", "scope": name} for name in scopes_]


class Receipt(dict):
    """A round's receipt (as delegate and answer make them) that the agent makes from the round's context:
    test_flexible_paths.Paths.play answers with it as with any receipt, and assert_page leaves its calls to the test."""

    def __init__(self, make):
        super().__init__()
        self.make = make

    def __call__(self, context):
        return self.make(context)


class Parallel(paths.Paths):
    """tests/test_flexible_paths.py's paths, with the owner's parallel mode (``parallel``, the controller_policy
    setting; ON unless a test says otherwise)."""

    def play(self, rows, parallel=ON, **options):
        policy = dict(options.pop("policy", {}))
        if parallel is not None:
            policy["parallel"] = parallel
        return super().play(rows, policy=policy, **options)

    def groups(self):
        """The journal lines of the job's run_parallel_agents calls, in order."""
        return [entry for entry in self.ops() if entry["tool"] == "run_parallel_agents"]

    def requests(self, line, *keys):
        """``keys`` of each request of a group's result, in request order."""
        return [tuple(entry.get(key) for key in keys) for entry in line["result"]["requests"]]

    def record(self, identity):
        """The record of the saved candidate ``identity`` (how it was made, what its archive holds)."""
        return next(item for item in ledger.candidates(read_state(self.config)) if item["id"] == identity)

    def made(self, identity):
        return self.record(identity)["made"]

    def files(self, identity):
        """The generated files of the saved candidate ``identity``, by path."""
        return sorted(self.record(identity)["archive"]["files"])

    def attempts(self):
        """(author calls, repair rounds) the job counted."""
        progress = read_state(self.config).progress
        return progress["author_attempts"], progress["repair_attempts"]

    def answered(self, number):
        """(tool, status, outcome) of the calls of round ``number``'s answer, by their index (not its delegation's)."""
        found = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == number
                 and "index" in entry["ref"]]
        return [(entry["tool"], entry["status"], entry["outcome"]) for entry in
                sorted(found, key=lambda entry: entry["ref"]["index"])]

    def followed(self, number):
        """(tool, status, outcome) of the steps the delegation of round ``number`` took, in order."""
        steps = [entry for entry in self.ops() if "follow" in (entry.get("ref") or {})
                 and entry["ref"]["round"] == number]
        self.assertEqual([entry["ref"]["follow"] for entry in steps], list(range(1, len(steps) + 1)))
        self.assertEqual({entry["caller"] for entry in steps}, {controller.CALLER})
        return [(entry["tool"], entry["status"], entry["outcome"]) for entry in steps]


class Scoped(Parallel):
    """Jobs whose selection keeps core and extra (each with a check of its own) and whose author writes a module of
    its own for the scope it is asked for (tests/test_parallel_mainline.py's Job: its words are what it writes, good
    and extra by default; flag steers the next author of a scope)."""
    selection = layered.Job.selection
    flag = layered.Job.flag

    def scoped(self, *after):
        """The author, and the plan's partition: tests/test_parallel_mainline.py's scoped(*after) (scope-n builds on
        the scopes after[n - 1] lists; their capabilities alternate core and extra), or with no argument the job's
        own (core and extra a scope each, extra's after core's)."""
        layered.Job.author(self)
        with self.runner.open("a") as script:  # what each session used, as a runner reports it (AUTHOR_TOKENS)
            script.write(USAGE)
        if after:
            shape = layered.scoped(*after)
            self.enterContext(patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(shape)))
        else:
            self.enterContext(patch.object(scopes, "MAX_TOKENS", 1))

    def seen(self, line, request):
        """The feedback the author of a group's request (from 1) read in its workspace."""
        workspace = line["result"]["requests"][request - 1]["workspace_id"]
        return json.loads((self.job_dir / "implementation-workspaces" / workspace / "authoring" / ".nanolize-rewrite"
                           / "seen-1.json").read_text())


class HappyPathTests(Scoped, unittest.TestCase):
    """SC happy v[3], 顺利走完: "2 轮，重写阶段内部并行"."""

    def test_a_delegation_freezes_and_writes_the_layers_then_the_candidate_is_selected_and_delivered(self):
        self.scoped((), (), (1, 2), (1, 2))  # scope-3 and scope-4 build on scope-1 and scope-2: two layers of two
        rows = [delegate("verify", 20),  # R1 follow: "scope 要到封存之后才知道，所以交给主线按依赖层去走"
                [("select_candidate", current),  # 选定
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows)
        self.assert_page(result, rows, "completed_with_gaps")
        # R1: the freeze (the mainline's: the fixture's job has no leaf test policy), ‖scope A ∥ scope B, ‖合并,
        # ‖scope C ∥ scope D, ‖合并, 全量比较|通过; the delegation stops before the delivery the advice decides.
        self.assertEqual(self.followed(1), [*FROZE, ("run_parallel_agents", "ok", "done"),
                                            ("run_parallel_agents", "ok", "done"),
                                            ("compare_behavior", "ok", "checks_passed")])
        first, second = self.groups()
        self.assertEqual([line["params"] for line in (first, second)], [
            {"group": "split", "requests": implement("scope-1", "scope-2"),
             "reason": advice.LAYER.format(number=1, count=2)},
            {"group": "split", "requests": implement("scope-3", "scope-4"),
             "reason": advice.LAYER.format(number=2, count=2)}])
        # Each layer is merged into one candidate, the base the next layer's authors start from.
        for line, base in ((first, None), (second, first["result"]["candidate_id"])):
            self.assertEqual((line["result"]["base"], line["result"]["conflicts"], line["result"]["rerun"],
                              self.requests(line, "status")), (base, [], [], [("completed",), ("completed",)]))
            self.assertEqual(self.made(line["result"]["candidate_id"])["by"], "merge")
        delivered = second["result"]["candidate_id"]
        self.assertEqual(self.files(delivered), ["core.py", "extra.py", *("scope_%d.py" % n for n in (1, 2, 3, 4))])
        self.assertEqual((self.line(2, 1)["params"]["candidate_id"], self.delivered()["result"]["candidate"]),
                         (delivered, delivered))
        # Each author was told its scope and that the other scopes are written at the same time.
        briefs = [self.seen(line, n)["scope_brief"] for line in (first, second) for n in (1, 2)]
        self.assertEqual([(brief["scope"], "concurrent" in brief) for brief in briefs],
                         [("scope-" + str(n), True) for n in (1, 2, 3, 4)])
        # "scope 要到封存之后才知道": the first round's context has none, the second's the four, with after.
        self.assertEqual(self.contexts[0]["scopes"], [])
        self.assertEqual([(scope["id"], scope["after"]) for scope in self.contexts[1]["scopes"]],
                         [("scope-1", []), ("scope-2", []), ("scope-3", ["scope-1", "scope-2"]),
                          ("scope-4", ["scope-1", "scope-2"])])
        # 回合协议 / run_parallel_agents: "最多 4 个 author 同时；一组算一次调用": two groups, four sessions, two author
        # calls; the context says the settings and the groups that ran. CHANGES (step 3) 计数: "token 和时间按每个会话
        # 照实计入": each session's usage and time is a line of its own, under its workspace.
        self.assertEqual(self.attempts(), (2, 0))
        sessions = [entry["workspace_id"] for line in (first, second) for entry in line["result"]["requests"]]
        self.assertEqual(sorted((item["workspace"], item["tokens"], "duration_seconds" in item)
                                for item in execution.author_usage(self.job_dir)),  # in the order they ended
                         sorted((name, AUTHOR_TOKENS, True) for name in sessions))
        self.assertEqual(self.contexts[1]["budget"]["tokens_used"], 4 * AUTHOR_TOKENS + 10)  # and the first round's 10
        self.assertEqual(self.contexts[1]["parallel"], {**SETTINGS, "groups": 2, "speculate_groups": 0})
        self.assertEqual(self.contexts[1]["follow"], {"round": 1, "until": "verify", "max_steps": 20, "steps": 6})


class RepairPathTests(Scoped, unittest.TestCase):
    """SC repair v[3], 回归之后修复: "2 轮，修复并行". The job's own partition: core in scope-1, extra in scope-2."""

    def by_scope(self, context):
        """The repair the agent makes of the round's issues (its workspace's issues.jsonl) and the context's scopes:
        one split, a repair request for each scope with the ids of its unresolved issues, in the scopes' order."""
        lines = (self.workspaces[context["round"]] / "issues.jsonl").read_text().splitlines()
        owner = {name: scope["id"] for scope in context["scopes"] for name in scope["capabilities"]}
        failing = {}
        for issue in map(json.loads, lines):
            if issue["status"] == "unresolved":
                failing.setdefault(owner[issue["capabilities"][0]], []).append(issue["id"])
        return {"group": "split", "reason": "Each scope's failures at the same time", "requests": [
            {"role": "repair", "scope": scope["id"], "issue_ids": sorted(failing[scope["id"]])}
            for scope in context["scopes"] if scope["id"] in failing]}

    def test_a_regression_in_two_scopes_is_repaired_by_one_split_screened_compared_and_delivered_in_one_batch(self):
        self.manifest["checks"].append(IMPORTS)  # a check every body passes: naming the failed ones is a screen
        self.scoped()

        def failed(context):
            """The checks the first comparison failed, from the round's results: the screen compares those."""
            return {"check_names": last(context, "compare_behavior")["failed_checks"]}
        rows = [[*FZ, ("run_agent", {"role": "implement", "instructions": "bad"}),  # R1V2("回归"): 调用 author
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?compare_behavior", {}, REGRESSED),  # ?全量比较|回归: core is wrong and extra is missing
                 ("×select_candidate", select(6)),  # ×选定
                 ("×deliver", DELIVER)],  # ×交付
                [("run_parallel_agents", self.by_scope),  # ‖修复 scope A ∥ 修复 scope C, ‖合并
                 ("?~compare_behavior", failed, CLEARED),  # ?~只比失败的几项|通过 (page issue: unverified, cleared)
                 ("?compare_behavior", {}, PASSED),  # ?全量比较|通过
                 ("?select_candidate", select(1)),  # ?选定
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # "失败分属两个 scope，各用一个修复 author，同时进行": the issues of core's check and of extra's, each in its
        # scope; the agent's split is the one the mainline would take (the round's advice).
        (group,) = self.groups()
        failing = self.line(1, 7)["result"]["failed_checks"]
        self.assertEqual(len(failing), 2)
        self.assertEqual(self.contexts[1]["advice"]["step"], {"tool": "run_parallel_agents", "params": {
            **group["params"], "reason": advice.REPAIRS}})
        self.assertEqual([(request["scope"], len(request["issue_ids"])) for request in group["params"]["requests"]],
                         [("scope-1", 1), ("scope-2", 1)])
        self.assertEqual((group["result"]["outcome"], group["result"]["mode"], group["result"]["base"],
                          group["result"]["rerun"]), ("done", "behavior_repair", "candidate-1", []))
        self.assertEqual(self.requests(group, "request", "scope", "role", "status"),
                         [(1, "scope-1", "repair", "completed"), (2, "scope-2", "repair", "completed")])
        # The screen names the checks that failed; the full comparison and the delivery are of the split's candidate.
        merged = group["result"]["candidate_id"]
        self.assertEqual((self.line(2, 2)["params"], self.line(2, 4)["params"]["candidate_id"],
                          self.delivered()["result"]["candidate"]), ({"check_names": failing}, merged, merged))
        # 回合协议 / run_parallel_agents: "一组算一次调用、一轮修复".
        self.assertEqual(self.attempts(), (2, 1))

    def test_after_the_agents_repair_split_a_delegation_screens_compares_selects_and_delivers(self):
        # The page's flow 比较出现回归 (⑥ 验证) v[3]: "修复可以分组并行"; the repair is the agent's to decide, its
        # verification the mainline's: it screens what the split's candidate repaired first (a split of repair
        # requests is a behavior repair), then compares in full, selects and delivers (best_reachable).
        self.manifest["checks"].append(IMPORTS)
        self.scoped()
        rows = [[*FZ, ("run_agent", {"role": "implement", "instructions": "bad"}), ("?save_candidate", SAVE),
                 ("?compare_behavior", {}, REGRESSED), ("×select_candidate", select(6)), ("×deliver", DELIVER)],
                Receipt(lambda context: delegate("deliver", 20, call("run_parallel_agents", self.by_scope(context))))]
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        self.assertEqual(self.answered(2), [("run_parallel_agents", "ok", "done")])
        self.assertEqual(self.followed(2), [("compare_behavior", "ok", "unverified"),
                                            ("compare_behavior", "ok", "checks_passed"),
                                            ("select_candidate", "ok", "selected"),
                                            ("deliver", "ok", "completed_with_gaps")])
        screen, full, chosen, delivery = [entry for entry in self.ops() if "follow" in (entry.get("ref") or {})]
        (group,) = self.groups()
        self.assertEqual((screen["params"], screen["result"]["scope"], screen["result"]["cleared"]),
                         ({"check_names": self.line(1, 7)["result"]["failed_checks"]}, "targeted", True))
        self.assertEqual((full["params"], full["result"]["scope"]), ({}, "full"))
        self.assertEqual((chosen["params"]["candidate_id"], delivery["params"]["require"]),
                         (group["result"]["candidate_id"], "best_reachable"))
        self.assertEqual(self.attempts(), (2, 1))

    def test_when_the_agent_answers_no_more_the_jobs_own_steps_repair_the_two_scopes_in_one_split(self):
        # A delegation stops before a repair, the agent's decision; a job whose agent no longer answers takes the
        # advice's steps, and while the mode is on that repair is the mainline's split, screened, then compared.
        self.manifest["checks"].append(IMPORTS)
        self.scoped()
        first = [*[(name, {}) for name in FREEZE], ("run_agent", {"role": "implement", "instructions": "bad"}),
                 ("save_candidate", SAVE), ("compare_behavior", {})]
        result = self.drive(lambda context: first if context["round"] == 1 else None,
                            policy={"parallel": ON, "max_failures": 2}, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(self.outcomes(), ["applied", "unavailable", "unavailable", "disabled"])
        taken = [entry for entry in self.ops() if entry.get("ref") is None]
        self.assertEqual([(entry["tool"], entry["caller"], entry["outcome"]) for entry in taken], [
            ("run_parallel_agents", fixed.CALLER, "done"), ("compare_behavior", fixed.CALLER, "unverified"),
            ("compare_behavior", fixed.CALLER, "checks_passed"), ("select_candidate", fixed.CALLER, "selected"),
            ("deliver", fixed.CALLER, "completed_with_gaps")])
        (group,) = self.groups()
        self.assertEqual(([request["scope"] for request in group["params"]["requests"]], group["params"]["reason"],
                          group["result"]["mode"]), (["scope-1", "scope-2"], advice.REPAIRS, "behavior_repair"))
        self.assertEqual(taken[1]["params"], {"check_names": self.line(1, 7)["result"]["failed_checks"]})
        self.assertEqual(self.attempts(), (2, 1))


class TwoVersionsPathTests(Parallel, unittest.TestCase):
    """SC two v[3], 并行试两种写法: "2 轮，调用更少"."""
    GROUP = {"group": "speculate", "reason": "Two ways to write it", "requests": [{"instructions": "body:B1"},
                                                                                {"instructions": "body:good"}]}
    # The second round: the versions restored and compared in turn, the one that passes selected and delivered.
    SECOND = [("~restore_candidate", version(1), {"candidate_id": "candidate-3", "restored_from": "candidate-1"}),
              ("compare_behavior", {}, {**REGRESSED, "failures": 2}),  # 全量比较|2 项失败
              ("~restore_candidate", version(2), {"candidate_id": "candidate-4", "restored_from": "candidate-2"}),
              ("compare_behavior", {}, PASSED),  # 全量比较|通过
              ("?select_candidate", select(3), {"outcome": "selected", "candidate_id": "candidate-4"}),  # 选定
              ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]  # ?交付

    def test_one_group_writes_two_versions_and_the_next_batch_compares_both_and_delivers_the_one_that_passes(self):
        self.parts_contract()  # test_auto_repair's parts tests: B1 fails two items
        self.author()
        rows = [[*FZ, ("~run_parallel_agents", self.GROUP,  # ‖两个 author 同时各写一版
                       {"outcome": "done", "candidates": ["candidate-1", "candidate-2"]})],
                # Page issue: the page restores and compares both versions in the group's round. A speculate group's
                # versions have no id a later call of the same answer may name (the next test), so the agent names
                # them in the next round, from the group's result, where the selection and the delivery wait on
                # conditions.
                self.SECOND]
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # "run_parallel_agents 一个调用完成建工作区、并行调用和保存": one call, two authors in workspaces of their own
        # from the empty start, each version saved as a workspace's candidate; the job's candidate stays none.
        (group,) = self.groups()
        self.assertEqual((group["result"]["base"], group["result"]["mode"], "candidate_id" in group["result"]),
                         (None, "initial", False))
        self.assertEqual(self.requests(group, "request", "status", "candidate_id"),
                         [(1, "completed", "candidate-1"), (2, "completed", "candidate-2")])
        self.assertEqual(len({entry["workspace_id"] for entry in group["result"]["requests"]}), 2)
        self.assertEqual([(self.made(name)["by"], self.made(name)["group"]["kind"]) for name in ("candidate-1",
                                                                                               "candidate-2")],
                         [("workspace", "speculate"), ("workspace", "speculate")])
        self.assertIsNone(self.contexts[1]["head"]["candidate"])
        self.assertEqual(self.attempts(), (1, 0))
        # "调用更少": eleven calls where step 2's path made fifteen (two workspaces, their author batch and two saves
        # in place of the group); the page counts twelve and sixteen, each with the 写事实 no job has any more.
        self.assertEqual(len(self.ops()), 11)
        # Both versions were compared, and the one that passed is delivered on its own comparison.
        first, second = self.compared()
        self.assertEqual([self.line(2, index)["result"]["artifact"] for index in (2, 4)], [first, second])
        self.assertEqual(ledger.current(read_state(self.config), "verification")[0]["id"], second)
        self.assertEqual(self.delivered()["result"]["candidate"], "candidate-4")

    def test_restores_that_name_the_group_of_their_own_answer_are_refused_and_the_next_round_restores_the_versions(
            self):
        # The page's first round as an agent may write it, the restores naming the group of the same answer. A
        # speculate group returns candidates and never a candidate_id, so parse refuses each such restore before any
        # call runs (decision 64; before, the first was skipped once the group had run, as a reference that could
        # not be resolved): it is invalid, with where the versions are, and the calls after the first are dropped.
        # The calls before it run, the group too, so the answer is not refused whole and no correction is asked (one
        # is asked only of an answer none of whose calls can run). The next round reads the refusals among its
        # results and restores the versions from the group's candidates: still two rounds.
        self.parts_contract()
        self.author()
        restore = {"candidate_id": "$5.candidate_id", "reason": "The first version"}
        rows = [answer(*[call(name) for name in FREEZE], call("run_parallel_agents", self.GROUP),
                       call("restore_candidate", restore), call("compare_behavior"),
                       call("restore_candidate", restore), call("compare_behavior")),
                self.SECOND]
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        refusals = ["call %d (restore_candidate): reference $5.candidate_id: " % number
                    + controller.SPECULATED.format(number=5) for number in (6, 8)]
        record = self.ops("decision")[0]["result"]
        self.assertEqual((record["outcome"], [item["tool"] for item in record["calls"]], record["errors"],
                          "correction" in record), ("applied", [*FREEZE, "run_parallel_agents"], refusals, False))
        self.assertEqual(self.answered(1)[len(FREEZE):], [("run_parallel_agents", "ok", "done"),
                                                          ("restore_candidate", "invalid", "invalid"),
                                                          ("compare_behavior", "skipped", "skipped"),
                                                          ("restore_candidate", "invalid", "invalid"),
                                                          ("compare_behavior", "skipped", "skipped")])
        refused = [item for item in self.contexts[1]["last_results"] if item["status"] == "invalid"]
        self.assertEqual([(item["tool"], item["result"]["reason"]) for item in refused],
                         [("restore_candidate", refusal) for refusal in refusals])
        self.assertEqual([self.line(2, index)["params"]["candidate_id"] for index in (1, 3)],
                         ["candidate-1", "candidate-2"])
        self.assertEqual(self.delivered()["result"]["candidate"], "candidate-4")


class PartsPathTests(Parallel, unittest.TestCase):
    """SC parts v[3], 冻结时先看覆盖，再分批设计测试: "同第 2 步，设计会话更多": step 2's path (tests/test_flexible_paths.py,
    its rows and assertions), with the mode on and its leaf test policy's concurrency left unset by the owner."""
    DESIGNER, TESTS = paths.PartsPathTests.DESIGNER, paths.PartsPathTests.TESTS
    selection, repository = paths.PartsPathTests.selection, paths.PartsPathTests.repository

    def test_the_freeze_designs_in_batches_as_in_step_two_with_the_concurrency_settings_widened(self):
        paths.PartsPathTests.test_tests_are_designed_for_a_few_leaves_then_the_rest_and_the_mainline_follows_the_seal(
            self)
        # R2 "同时进行的设计会话从 8 个调到 16 个"; ③ 冻结: write_test_facts and design_leaf_tests "同时进行的会话 8 → 16",
        # capture_baseline "敲除 4 → 8 路；检查 1 → 多路" (the machine's CPU quota; both at most 16 since the freeze runs wider); the owner set none of them.
        # The design sessions are not widened: unset, a design runs one for each of its targets in every job.
        self.assertEqual({key: self.config["check_validation"].get(key) for key in ("runner_workers", "max_workers")},
                         {"runner_workers": None, "max_workers": 16})
        self.assertEqual(self.config["check_executor"]["workers"], min(check_executor.cpu_quota(), 16))
        self.assertEqual(self.config["strategy"]["parallel"], SETTINGS)
        # "之后回到主线": the selection is one scope, so the mainline writes it with one author call, as in step 2.
        self.assertEqual(len(self.contexts[3]["scopes"]), 1)
        self.assertEqual(self.groups(), [])


class StallPathTests(Parallel, unittest.TestCase):
    """SC stall v[3], 修复停滞: "4 轮；这个例子里第 2 个版本通过了". The page has the mainline speculate after a repair
    stalled a round (STAGES ⑤ 修复分组并行，或同时试两个版本: "修复停滞一轮后同时试 2 个版本，留下失败最少的"; CHANGES
    step 3: "每个 job 里主线最多自动投机 2 轮"); the owner's decision 49 left that out (page issue): the mainline never
    speculates, and here the agent chooses the group itself."""

    def test_after_a_stalled_repair_the_agent_tries_two_repairs_at_once_and_keeps_the_one_with_fewest_failures(self):
        self.parts_contract()  # B2 fails three items, B3 four, B4 five
        self.author()
        rows = [paths.R1V2("B2", {**REGRESSED, "failures": 3}),  # R1V2("回归")
                [("run_agent", paths.body("B4", "repair")),  # 修复
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?compare_behavior", {}, {**REGRESSED, "failures": 5}),  # ?全量比较|仍回归: "修复停滞一轮"
                 ("×select_candidate", select(2)),  # ×选定
                 ("×deliver", DELIVER)],  # ×交付
                [("~run_parallel_agents", {"group": "speculate", "reason": "Two repairs at once", "requests": [
                    {"role": "repair", "instructions": "body:B3"},  # ‖修复版本 1 ∥ 修复版本 2
                    {"role": "repair", "instructions": "body:good"}]},
                  {"outcome": "done", "base": "candidate-2", "candidates": ["candidate-3", "candidate-4"]})],
                # Page issue (as in two): the versions are restored and compared in the round after the group's.
                [("~restore_candidate", version(1), {"candidate_id": "candidate-5", "restored_from": "candidate-3"}),
                 ("compare_behavior", {}, {**REGRESSED, "failures": 4}),  # 全量比较|仍回归
                 ("~restore_candidate", version(2), {"candidate_id": "candidate-6", "restored_from": "candidate-4"}),
                 ("compare_behavior", {}, PASSED),  # 全量比较|通过
                 # 选定: the version that passed, none has fewer failures (one that only had fewer than the others
                 # would be selected in the next round, from the advice's candidates, as step 2's stall path does).
                 ("?select_candidate", select(3)),
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows, max_attempts=4)
        self.assert_page(result, rows, "completed_with_gaps")
        # The third round's advice: the repair stalled a round, and the mainline's step is one more repair call, never
        # a group (decision 49); the agent speculates instead.
        advised = self.contexts[2]["advice"]
        self.assertEqual((advised["stalled_rounds"], advised["next"]["action"], advised["step"]),
                         (1, "behavior_repair", {"tool": "run_agent", "params": {"role": "repair"}}))
        # "同一个修复同时试 2 个版本，多 1 个修复会话": two repair sessions in one call, from the current candidate.
        (group,) = self.groups()
        self.assertEqual((group["result"]["role"], group["result"]["mode"]), ("repair", "behavior_repair"))
        self.assertEqual(self.requests(group, "request", "role", "status"), [(1, "repair", "completed"),
                                                                              (2, "repair", "completed")])
        self.assertEqual(self.attempts(), (3, 2))  # the first implementation, a repair, the group: one each
        self.assertEqual(self.contexts[3]["parallel"], {**SETTINGS, "groups": 1, "speculate_groups": 1})
        # "留下失败最少的": of every candidate compared, the one delivered has the fewest failures.
        failures = {row["candidate"]: row["failures"] for row in advice.advise(read_state(self.config))["candidates"]}
        self.assertEqual(failures, {"candidate-1": 3, "candidate-2": 5, "candidate-5": 4, "candidate-6": 0})
        self.assertEqual(self.delivered()["result"]["candidate"], min(failures, key=failures.get))


class CompositionTests(Scoped, unittest.TestCase):
    """The controller composes groups as it chooses (plan section 8, criterion 4): which scopes a group holds, split or
    speculate, its base, conditions and references around it, and a delegation in which the mainline goes on."""

    def test_a_group_of_two_of_four_scopes_and_during_a_delegation_the_mainline_writes_the_other_two(self):
        self.scoped((), (), (), ())  # four scopes that build on none: one layer
        mine = {"group": "split", "reason": "Two of the four first", "requests": [{"scope": "scope-1"},
                                                                                 {"scope": "scope-3"}]}
        rows = [delegate("verify", 20, *[call(name) for name in FREEZE], call("run_parallel_agents", mine)),
                [("select_candidate", current), ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]
        result = self.play(rows)
        self.assert_page(result, rows, "completed_with_gaps")
        self.assertEqual(self.answered(1)[-1], ("run_parallel_agents", "ok", "done"))
        # The delegation: the mainline writes the scopes of the layer no group wrote, on the agent's candidate.
        self.assertEqual(self.followed(1), [("run_parallel_agents", "ok", "done"),
                                            ("compare_behavior", "ok", "checks_passed")])
        agents, layer = self.groups()
        self.assertEqual((agents["caller"], layer["caller"], layer["params"]), (controller.CALLER, controller.CALLER, {
            "group": "split", "requests": implement("scope-2", "scope-4"),
            "reason": advice.LAYER.format(number=1, count=1)}))
        self.assertEqual(layer["result"]["base"], agents["result"]["candidate_id"])
        delivered = layer["result"]["candidate_id"]
        self.assertEqual(self.files(delivered), ["core.py", "extra.py", *("scope_%d.py" % n for n in (1, 2, 3, 4))])
        self.assertEqual(self.delivered()["result"]["candidate"], delivered)
        self.assertEqual(self.attempts(), (2, 0))

    def test_a_split_and_a_speculate_from_its_candidate_in_one_batch_then_a_merge_of_what_each_version_changed(self):
        self.scoped((), ())  # scope-1 holds core, scope-2 extra: one layer
        split = {"group": "split", "reason": "Both scopes at once", "requests": [
            {"scope": "scope-1", "instructions": "bad"}, {"scope": "scope-2", "instructions": "bad"}]}
        # From the split's candidate ($5.candidate_id), when its comparison regressed: one version repairs core, the
        # other writes extra.
        versions = {"group": "speculate", "reason": "Two repairs of the split", "base": "$5.candidate_id", "requests": [
            {"role": "repair", "instructions": "good"}, {"role": "repair", "instructions": "bad extra"}]}

        def merge(context):
            """⑤ flow 合并两个候选的文件: "还可以按“相对基准改动过的文件”合并，冲突时保留前一个"."""
            group = last(context, "run_parallel_agents")
            return {"reason": "What each version changed", "on_conflict": "first", "parts": [
                {"candidate_id": name, "changed_since": group["base"]} for name in group["candidates"]]}
        rows = [answer(*[call(name) for name in FREEZE], call("run_parallel_agents", split),
                       call("compare_behavior", {}, on(5, "done", "partial")),
                       call("run_parallel_agents", versions, on(6, "regressed"))),
                [("merge_candidate_parts", merge), ("compare_behavior", {}, PASSED),  # a refused merge would end it
                 ("?select_candidate", select(1)), ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        self.assertEqual(self.answered(1)[len(FREEZE):], [("run_parallel_agents", "ok", "done"),
                                                          ("compare_behavior", "ok", "regressed"),
                                                          ("run_parallel_agents", "ok", "done")])
        first, second = self.groups()
        merged = first["result"]["candidate_id"]
        self.assertEqual((second["params"]["base"], second["result"]["base"], second["result"]["mode"]),
                         (merged, merged, "behavior_repair"))  # the reference, resolved
        repaired, extended = second["result"]["candidates"]
        self.assertEqual([self.files(name) for name in (merged, repaired, extended)],
                         [["core.py", "scope_1.py", "scope_2.py"], ["core.py", "scope_1.py", "scope_2.py"],
                          ["core.py", "extra.py", "scope_1.py", "scope_2.py"]])
        # The merge takes from each version what it changed since the split's candidate: core.py, then extra.py.
        combined = self.line(2, 1)["result"]
        self.assertEqual((combined["parts"], combined["conflicts"], combined["deleted"]), (
            [{"candidate_id": repaired, "files": 1, "changed_since": merged},
             {"candidate_id": extended, "files": 1, "changed_since": merged}], [], []))
        self.assertEqual(self.delivered()["result"]["candidate"], combined["candidate_id"])
        self.assertEqual(self.attempts(), (2, 1))  # a group is one author call; the speculate one a repair round
        self.assertEqual(self.contexts[1]["parallel"], {**SETTINGS, "groups": 2, "speculate_groups": 1})

    def test_a_split_of_five_scopes_runs_four_at_a_time_and_is_chained_to_its_comparison_selection_and_delivery(self):
        self.scoped(*[()] * 5)
        rows = [[*FZ, ("run_parallel_agents", {"group": "split", "reason": "Every scope at once", "requests": [
                    {"scope": "scope-" + str(n)} for n in range(1, 6)]}, {"outcome": "done", "rerun": []}),
                 ("?compare_behavior", {}, PASSED),
                 ("?select_candidate", select(5), {"outcome": "selected"}),  # $5.candidate_id: the split's candidate
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]
        result = self.play(rows)
        self.assert_page(result, rows, "completed_with_gaps")  # one round
        (group,) = self.groups()
        self.assertEqual(self.line(1, 7)["params"]["candidate_id"], group["result"]["candidate_id"])
        self.assertEqual(len(group["result"]["merge"]["parts"]), 5)
        # 回合协议 / run_parallel_agents: max_agents (8) authors at once, so the five sessions of one author call all run.
        self.assertIn("A parallel group (split) of 5 author sessions in implementation workspaces, 5 at a time.",
                      [event["message"] for event in result["events"]])
        self.assertEqual(self.attempts(), (1, 0))

    def test_a_split_that_lost_a_path_and_the_request_the_agent_writes_again_itself(self):
        self.scoped((), ())
        self.flag("share")  # every author of a scope also writes shared.py, with its scope's name in it

        def again(context):
            """The request of the round's split that lost a path (its rerun), as the agent asked for it."""
            item = next(item for item in reversed(context["last_results"]) if item["tool"] == "run_parallel_agents")
            (number,) = item["result"]["rerun"]
            return {"role": "implement", **item["params"]["requests"][number - 1]}
        rows = [[*FZ, ("run_parallel_agents", {"group": "split", "reason": "Both scopes at once", "requests": [
                    {"scope": "scope-1"}, {"scope": "scope-2"}]},
                  {"outcome": "partial", "conflicts": [{"path": "shared.py", "kept": 1, "dropped": [2]}],
                   "rerun": [2]})],
                [("run_agent", again), ("?save_candidate", SAVE), ("?compare_behavior", {}, PASSED),
                 ("?select_candidate", select(2)), ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]
        result = self.play(rows)
        self.assert_page(result, rows, "completed_with_gaps")
        # The agent writes again what the mainline would (decision 60): the request that lost a path, by itself, on
        # the split's candidate; then it is saved and compared.
        self.assertEqual(self.contexts[1]["advice"]["step"], {"tool": "run_agent", "params": {
            "role": "implement", "scope": "scope-2"}})
        self.assertEqual(self.line(2, 1)["params"], {"role": "implement", "scope": "scope-2"})
        (group,) = self.groups()
        self.assertEqual(self.files(group["result"]["candidate_id"]), ["core.py", "extra.py", "scope_1.py",
                                                                       "scope_2.py", "shared.py"])
        delivered = self.line(2, 2)["result"]["candidate_id"]
        self.assertEqual((self.delivered()["result"]["candidate"], (self.job_dir / "worktree/shared.py").read_text()),
                         (delivered, "OWNER = 'scope-2'\n"))
        self.assertEqual(self.attempts(), (2, 0))


class OffJournalTests(golden.OldWayTests):
    """Plan section 7, its fourth test: with the mode off (parallel {enabled: false}), tests/test_flexible_mainline.py's
    old-way scripts leave its golden, line for line (the intended changes of step 2 and no other)."""

    def submit(self, bodies=None, **options):
        self.assertEqual(options["policy"]["parallel"], OFF)  # each scenario's job is submitted with the setting
        return super().submit(bodies, **options)

    def journal(self, name):
        options, answers, then = golden.SCENARIOS[name]
        off = {**options, "policy": {**options.get("policy", {}), "parallel": OFF}}
        with patch.dict(golden.SCENARIOS, {name: (off, answers, then)}):
            lines = super().journal(name)
        self.assertNotIn("parallel", self.config["strategy"])
        return lines

    @unittest.skipIf(golden.RECORDING, "the golden is recorded without the setting")
    def test_an_old_way_answer_leaves_the_journal_it_left_before_but_what_the_plan_intends(self):
        super().test_an_old_way_answer_leaves_the_journal_it_left_before_but_what_the_plan_intends()


class OffPathTests(Scoped, unittest.TestCase):
    """With the mode off the mainline still writes a first implementation of several scopes layer by layer
    (job_tools.layering: no round comes before the first comparison, so nobody else would cut the selection into
    scopes), and nothing else of the mode is there: a group that is no such layer is blocked, the tools table
    says so, and the job's configuration and context are those of a job that never heard of the mode."""

    def test_with_the_mode_off_the_mainline_writes_the_layers_and_any_other_group_is_blocked(self):
        self.scoped((), (), (1, 2), (1, 2))  # the happy path's scopes: two layers of two
        versions = {"group": "speculate", "reason": "Two versions",
                    "requests": [{"role": "implement", "instructions": "One way"},
                                 {"role": "implement", "instructions": "Another way"}]}
        # A blocked group is a call that changes the job and did not run: its batch did not run to its end, so the
        # answer's follow takes no step (the owner's decision 62), and the next round delegates.
        rows = [delegate("verify", 20, call("run_parallel_agents", versions)), delegate("verify", 20),
                [("select_candidate", current), ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]
        result = self.play(rows, parallel=OFF)
        self.assert_page(result, rows, "completed_with_gaps")
        # The group that is no layer is blocked with the tool's reason, before anything is made or spent.
        blocked, first, second = self.groups()
        self.assertEqual((blocked["status"], blocked["result"]["reason"]), ("blocked", BLOCKED))
        self.assertEqual([entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 1
                          and "follow" in entry["ref"]], [])
        # The delegation is the mainline: the freeze, each layer's scopes at once, the comparison.
        self.assertEqual(self.followed(2), [*FROZE, ("run_parallel_agents", "ok", "done"),
                                            ("run_parallel_agents", "ok", "done"),
                                            ("compare_behavior", "ok", "checks_passed")])
        self.assertEqual([line["params"] for line in (first, second)], [
            {"group": "split", "requests": implement("scope-1", "scope-2"),
             "reason": advice.LAYER.format(number=1, count=2)},
            {"group": "split", "requests": implement("scope-3", "scope-4"),
             "reason": advice.LAYER.format(number=2, count=2)}])
        for line, base in ((first, None), (second, first["result"]["candidate_id"])):
            self.assertEqual((line["result"]["base"], line["result"]["conflicts"], line["result"]["rerun"],
                              self.requests(line, "status")), (base, [], [], [("completed",), ("completed",)]))
        self.assertEqual(self.files(second["result"]["candidate_id"]),
                         ["core.py", "extra.py", *("scope_%d.py" % n for n in (1, 2, 3, 4))])
        # A layer is one author call of the owner's limits, as under the mode.
        self.assertEqual(self.attempts(), (2, 0))
        # A layer the agent asks for itself runs too (the same call), but a split that is no layer does not:
        # requests with instructions or by capability, a base, a repair.
        state = read_state(self.config)
        spec = job_tools.lookup("run_parallel_agents")
        layer = {"group": "split", "reason": "r", "requests": implement("scope-1", "scope-2")}
        for params, waived in ((layer, True), ({**layer, "base": "candidate-1"}, False),
                               ({**layer, "group": "speculate"}, False),
                               ({**layer, "requests": [*implement("scope-1"), {"role": "implement", "scope": "scope-2",
                                                                              "instructions": "Mind the cache"}]}, False),
                               ({**layer, "requests": [{"role": "repair", "scope": "scope-1"},
                                                       {"role": "repair", "scope": "scope-2"}]}, False),
                               ({**layer, "requests": implement("scope-1")}, False)):
            with self.subTest(params=params):
                with patch.object(workspaces, "authorable", return_value=None):
                    self.assertEqual(spec.waived(state, params), waived)
        # Every round's tools table says why run_parallel_agents is blocked, and no context has parallel.
        for context in self.contexts:
            tools = {item["name"]: item["blocked"] for item in context["tools"]}
            self.assertEqual(tools["run_parallel_agents"], BLOCKED)
            self.assertNotIn("parallel", context)
        # The job's configuration, but what names the job, is that of a job whose owner names no parallel mode
        # (scratch: the verifier's directory for copies of the tree, named after the job when it is submitted).
        today = self.controller(strategy="controller",
                                controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        named = ("job_id", "branch", "selection", "job_dir", "execution_authorized", "created_epoch", "runtime",
                 "scratch")
        self.assertEqual({key: value for key, value in self.config.items() if key not in named},
                         {**today._config, "owner_profile": today._profile})


if __name__ == "__main__":
    unittest.main()
