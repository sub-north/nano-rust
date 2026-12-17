# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The example paths of step 2 of docs/workflow-evolution.html, end to end (implementation plan S10).

The page draws each path (the entries happy, repair, read, two, back, diag, parts and stall
of SC in its inline script) as rows, one per controller round; a row's chips are the round's calls
in order, each a tool (the page's TIP) with the page's prefixes: ~ off the mainline (nothing for the
call), ? a condition on the call before it (it runs only when that call succeeded), × the same
condition, not met (receipt not_triggered), and after | the outcome the page shows. Each test
transcribes a path's step 2 (v[2]) rows as chips (label, parameters, the result fields the page's
outcome means), answers each round with exactly those calls (row: a condition is
{"call": the one before, "outcome": what that call ends with when it succeeds, advice.NORMAL's
words}; "$N.field" where the page relies on an id of the same batch) and asserts from the journal
and the decision records what the page claims: the number of rounds (sum), each round's calls with
the conditions the answer gave and each call's status, the outcomes, the job's status, and where
the page says the evidence is reused, that no comparison ran and which comparison the delivery
stands on. The page's own words are in the comments beside each chip.

A path is a real job directory driven by its worker loop in this process (execution._pipeline,
as test_next_loop's jobs are), with a scripted controller (effort_runner.run_agent for the role
controller, see test_next_loop.Loop.agent) and an offline author whose instructions name the body
it writes ("body:NAME", see AUTHOR), so each check's outcome is that of a real run of the fixture's
checks on that body: test_auto_repair's parts tests count the failing items (B1 two, B4 five).

A round reads what plan S7 gives it in its context and workspace as a controller would: read's
repair names the records of knowledge/<capability_id>.json, and parts designs for the leaves
capture_baseline said are without a valid test (the rest read in history.jsonl).

Where the page and the implementation part, the test follows what the implementation correctly
does and a comment names the page entry: a screen that finds nothing ends unverified, never
checks_passed (repair and diag), and the coverage look of parts is a tool the controller no longer
has (plan S8): capture_baseline's result says it instead."""
import json
import sys
import unittest
from pathlib import Path

import test_auto_repair as repair
import test_execution as fixture
import test_flexible_conditions as conditions
import test_flexible_delivery as delivery
import test_leaf_test_design as design
from test_flexible_conditions import answer, call, on
from test_flexible_follow import delegate

from nanolize import effort_runner
from nanolize.job_tools import ledger, read_state
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.strategies import advice, controller

REAL_RUNNER = effort_runner.run_agent  # the runner of every role but the controller's (test designers and their reviewers)
GOOD = "def read(config, key, default):\n    return config.get(key, default)\n"
EXTRA = "def export(value):\n    return str(value)\n"
FMT = "def render(value):\n    return '[' + str(value) + ']'\n"
# The author's bodies, by the name its instructions give: the files each writes (None: the file goes). The fixture's
# selection leaves extra out, so an author drops it, as test_execution's runner does.
BODIES = {name: {"core.py": text, "extra.py": None} for name, text in (
    ("good", GOOD), ("B1", repair.B1), ("B2", repair.B2), ("B3", repair.B3), ("B4", repair.B4),
    ("B4-again", repair.B4 + "# the same lookup again\n"))}
AUTHOR = r'''"""The author of tests/test_flexible_paths.py: it writes the files of the body its instructions name."""
from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3])
sys.stdin.read()
bodies, default = json.loads(%r), %r
feedback = control / "feedback.json"
asked = (json.loads(feedback.read_text()).get("controller_request") or {}) if feedback.is_file() else {}
named = [word[len("body:"):] for word in (asked.get("instructions") or "").split() if word.startswith("body:")]
for name, text in bodies[named[0] if named else default].items():
    if text is None:
        (root / name).unlink(missing_ok=True)
    else:
        (root / name).write_text(text)
'''
# FZ: the page's five chips without its 写事实 (write_test_facts), a step no job has any more, so every call after
# the freeze is one place earlier in its batch than the page numbers it.
FREEZE = ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"]
FZ = [(name, {}) for name in FREEZE]
SAVE = {"reason": "The author's drafts"}
DELIVER = {"reason": "Nothing more a tool can close", "require": "best_reachable"}  # the page's threshold (happy)
AS_IS = {"reason": "The candidate with the fewest failures"}  # a delivery the page makes with failures (back, stall)
# The outcomes the page shows (after |), as the result fields that say them.
PASSED, REGRESSED = {"outcome": "checks_passed", "failures": 0}, {"outcome": "regressed"}
# A screen (a comparison that names checks) that finds no failure ends unverified: the checks it leaves out are not
# verified, and it is never acceptance; its result says it cleared (decision 40). The page shows it as passed (通过), and
# the design's example (3.3) has the full comparison wait for "the screen checks_passed", a word a screen never ends
# with: the condition names unverified.
CLEARED = {"outcome": "unverified", "scope": "targeted", "failures": 0, "cleared": True}


def body(name, role="implement"):
    return {"role": role, "instructions": "body:" + name}


def select(number):
    """select_candidate of the candidate call ``number`` of the same batch saved (the page relies on its id)."""
    return {"candidate_id": "$" + str(number) + ".candidate_id", "reason": "It passes every compared check"}


def split(label):
    """A chip's label: (its tool, whether it has a condition, whether that condition is not met)."""
    prefix = label[:len(label) - len(label.lstrip("~?×"))]
    return label[len(prefix):], "?" in prefix or "×" in prefix, "×" in prefix


def words(tool, params):
    """What a call ends with when it succeeds, which a condition on it names: advice.NORMAL's outcomes (the mainline
    goes on from them), and unverified for a screen (CLEARED)."""
    if tool == "compare_behavior" and params.get("check_names"):
        return ["unverified"]
    return list(advice.NORMAL[tool])


def row(chips):
    """A round's answer as the page's row writes it: each chip (label, parameters[, seen]) one call, in order, a
    chip with ? or × on the call before it. Parameters may be a function of the round's context."""
    def reply(context):
        calls, previous = [], None
        for number, (label, params, *_) in enumerate(chips, 1):
            tool, conditional, _ = split(label)
            params = params(context) if callable(params) else params
            calls.append(call(tool, params, on(number - 1, *words(*previous)) if conditional else None))
            previous = tool, params
        return answer(*calls)
    return reply


def R1V2(name, seen):
    """The first round of step 2 (the page's R1V2): the freeze, the author's first implementation (``name``), its save
    and comparison (the page's outcome ``seen``), then a selection and a delivery that wait for a pass."""
    return [*FZ, ("run_agent", body(name)),  # 调用 author
            ("?save_candidate", SAVE),  # ?保存候选
            ("?compare_behavior", {}, seen),  # ?全量比较|out
            ("×select_candidate", select(6)),  # ×选定
            ("×deliver", DELIVER)]  # ×交付


class Paths(conditions.Conditions):
    """Jobs whose controller answers as a path's rows (test_next_loop.Loop's in-process worker loop); the agents of
    other roles (test designers, fact writers) run as the job runs them, unless a path has its own (others)."""
    others = staticmethod(REAL_RUNNER)

    def author(self, bodies=BODIES, default="good"):
        self.runner.write_text(AUTHOR % (json.dumps(bodies), default))

    def agent(self, reply):
        """Loop.agent for the controller, which also keeps each round's workspace (self.workspaces, by round: an
        answer may read its files, as a controller does) and what it holds of the knowledge (self.knowledge), and
        others for every other role."""
        asked, self.knowledge, self.workspaces = conditions.loop.Loop.agent(self, reply), {}, {}

        def run(role, workspace, *arguments, **options):
            if role != "controller":
                return self.others(role, workspace, *arguments, **options)
            workspace = Path(workspace)
            number = json.loads((workspace / "context.json").read_text())["round"]
            self.workspaces[number] = workspace
            self.knowledge[number] = {path.relative_to(workspace).as_posix(): json.loads(path.read_text())
                                      for path in sorted((workspace / "knowledge").rglob("*.json"))}
            return asked(role, workspace, *arguments, **options)
        return run

    def play(self, rows, **options):
        """Drive a job whose controller answers round n with rows[n - 1] (chips, or a receipt); a round more is a
        failure of the page's count. Returns the job's record."""
        replies = [item if isinstance(item, dict) else row(item) for item in rows]

        def reply(context):
            number = context["round"]
            if number > len(replies):
                self.fail("The controller was asked in round " + str(number) + ", after the page's " + str(len(rows)))
            item = replies[number - 1]
            return item(context) if callable(item) else item
        return self.drive(reply, **options)

    def line(self, number, index):
        """The journal line of call ``index`` (from 1) of round ``number``."""
        return next(entry for entry in self.ops() if entry.get("ref") == {"round": number, "index": index - 1})

    def assert_page(self, result, rows, status):
        """What every path's rows claim: the rounds (sum; each an answer that ran, none taken by the advice), each
        round's calls with the conditions the answer gave and the status each call ended with (× not_triggered,
        every other call ran), the outcome the page shows for a call, and the job's status."""
        self.assertEqual(result["status"], status, result)
        records = [entry["result"] for entry in self.ops("decision")]
        self.assertEqual([(record["round"], record["outcome"]) for record in records],
                         [(number, "applied") for number in range(1, len(rows) + 1)])
        self.assertEqual(len(self.contexts), len(rows))
        strategy = result["result"]["strategy"]
        self.assertEqual((strategy["rounds"], strategy["applied"], strategy["fixed_steps"]), (len(rows), len(rows), 0))
        for number, (chips, record) in enumerate(zip(rows, records), 1):
            if isinstance(chips, dict):  # a receipt (a delegation): what it ran is the path's own to say
                continue
            with self.subTest(round=number):
                tools, chosen = [split(label) for label, *_ in chips], record["calls"]
                # The calls as the round's record keeps them, each chip's condition naming the call before it and what
                # that call ends with when it succeeds.
                self.assertEqual([(item["tool"], item.get("when")) for item in chosen],
                                 [(tool, {"call": index, "outcome": words(chosen[index - 1]["tool"],
                                                                          chosen[index - 1]["params"])}
                                   if conditional else None) for index, (tool, conditional, _) in enumerate(tools)])
                self.assertEqual(self.statuses(number), [(tool, "not_triggered" if unmet else "ok")
                                                         for tool, _, unmet in tools])
                for index, (_, _, unmet) in enumerate(tools, 1):
                    if unmet:  # the receipt says which call it waited for, what that call ended with and what it needed
                        self.assertEqual(self.line(number, index)["result"]["reason"], controller.NOT_TRIGGERED.format(
                            call=index - 1, word=controller._word(self.line(number, index - 1)),
                            outcomes=" or ".join(chosen[index - 1]["when"]["outcome"])))
                for index, (_, _, *seen) in enumerate(chips, 1):
                    if seen:
                        found = self.line(number, index)["result"]
                        self.assertEqual({key: found.get(key) for key in seen[0]}, seen[0], (index, found))

    def delivered(self):
        """The journal line of the job's delivery."""
        return next(entry for entry in self.ops() if entry["tool"] == "deliver" and entry["status"] == "ok")

    def compared(self):
        """The artifact ids of the job's comparisons, in order."""
        return [entry["result"]["artifact"] for entry in self.ops() if entry["tool"] == "compare_behavior"
                and entry["status"] == "ok"]

    def candidate(self, identity):
        """How the saved candidate ``identity`` was made."""
        return next(item for item in ledger.candidates(read_state(self.config)) if item["id"] == identity)["made"]


class HappyPathTests(Paths, unittest.TestCase):
    """SC happy, 顺利走完: "1 轮"."""

    def test_one_batch_freezes_implements_compares_selects_and_delivers(self):
        self.author()
        rows = [[*FZ, ("run_agent", body("good")),  # 调用 author
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?compare_behavior", {}, PASSED),  # ?全量比较|通过
                 ("?select_candidate", select(6), {"outcome": "selected", "candidate_id": "candidate-1"}),  # ?选定
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows)
        # "交付带门槛，剩下的缺口都关不掉才交付": the fixture's job has no installation checks, so that gap is all
        # that is left, and no tool can close it.
        self.assert_page(result, rows, "completed_with_gaps")
        self.assertEqual(self.line(1, 8)["params"]["candidate_id"], "candidate-1")  # $6.candidate_id, resolved
        self.assertEqual(self.delivered()["result"]["gaps"], ["installation_not_passed"])
        self.assertEqual(result["result"]["acceptance"]["details"]["installation_not_passed"]["closable"], False)
        self.assertEqual(self.author_calls(), 1)


class RepairPathTests(Paths, unittest.TestCase):
    """SC repair, 回归之后修复: "2 轮"."""

    def test_a_regression_is_repaired_screened_compared_and_delivered_in_the_next_batch(self):
        self.manifest["checks"].append(delivery.IMPORTS)  # a check every body passes: naming check-1 is a screen
        self.author()

        def failed(context):
            """The checks the first comparison failed, from the round's results: the screen compares those."""
            found = next(item for item in context["last_results"] if item["tool"] == "compare_behavior")
            return {"check_names": found["result"]["failed_checks"]}
        rows = [R1V2("B4", {**REGRESSED, "failed_checks": ["check-1"]}),  # R1V2("回归")
                [("run_agent", body("good", "repair")),  # 修复
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?~compare_behavior", failed, CLEARED),  # ?~只比失败的几项|通过 (see CLEARED)
                 ("?compare_behavior", {}, PASSED),  # ?全量比较|通过
                 ("?select_candidate", select(2)),  # ?选定
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # "比较出现回归，后面两步记为“未触发”；这一批里已经做完的不受影响": the selection waited for the comparison
        # (assert_page), and the first candidate stays with its comparison, which the second round's screen read.
        self.assertEqual(self.line(1, 8)["result"]["reason"],
                         controller.NOT_TRIGGERED.format(call=7, word="regressed", outcomes="checks_passed"))
        self.assertEqual((self.line(1, 6)["result"]["candidate_id"], self.line(1, 7)["result"]["failed_checks"]),
                         ("candidate-1", ["check-1"]))
        self.assertEqual(self.line(2, 3)["params"], {"check_names": ["check-1"]})
        self.assertEqual([entry["params"]["role"] for entry in self.ops() if entry["tool"] == "run_agent"],
                         ["implement", "repair"])
        self.assertEqual(self.delivered()["result"]["candidate"], "candidate-2")


class DelegatedRepairPathTests(Paths, unittest.TestCase):
    """SC repair with the verification left to the mainline (follow): still "2 轮", as the page's flow 比较出现回归
    says of step 2 ("仍是每次 1 轮"). The mainline screens the repaired candidate's failed checks first; before
    decision 41 the delegation stopped at that screen when it cleared (outcome unverified), and the controller was
    asked once more for the full comparison the mainline takes next."""

    def test_a_delegation_goes_on_from_the_screen_that_cleared_to_the_full_comparison_and_the_delivery(self):
        self.manifest["checks"].append(delivery.IMPORTS)  # every body passes it: the mainline's screen leaves it out
        self.author()
        rows = [R1V2("B4", {**REGRESSED, "failed_checks": ["check-1"]}),  # R1V2("回归")
                delegate("deliver", 20, call("run_agent", body("good", "repair")), call("save_candidate", SAVE))]
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # The second round: its two calls, then the mainline: the screen, which cleared, the full comparison, the
        # selection and the delivery, which requires best_reachable.
        steps = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 2]
        self.assertEqual([(entry["ref"], entry["tool"], entry["status"], entry["outcome"]) for entry in steps], [
            ({"round": 2, "index": 0}, "run_agent", "ok", "completed"),
            ({"round": 2, "index": 1}, "save_candidate", "ok", "done"),
            ({"round": 2, "follow": 1}, "compare_behavior", "ok", "unverified"),
            ({"round": 2, "follow": 2}, "compare_behavior", "ok", "checks_passed"),
            ({"round": 2, "follow": 3}, "select_candidate", "ok", "selected"),
            ({"round": 2, "follow": 4}, "deliver", "ok", "completed_with_gaps")])
        screen, full = steps[2], steps[3]
        self.assertEqual((screen["params"], screen["result"]["scope"], screen["result"]["cleared"]),
                         ({"check_names": ["check-1"]}, "targeted", True))
        self.assertEqual((full["params"], full["result"]["scope"], full["result"]["cleared"]), ({}, "full", False))
        self.assertEqual(steps[-1]["params"]["require"], "best_reachable")
        self.assertEqual(self.ops("decision")[1]["result"]["follow"], {"until": "deliver", "max_steps": 20})


class ReadPathTests(Paths, unittest.TestCase):
    """SC read, 先查知识，再修复: "2 轮"; "知识放在 controller 的工作区里，作答之前直接读，不占调用，也不占轮次"."""

    @staticmethod
    def named(records):
        """The repair's instructions from a capability's records: each requirement by id, kind and statement."""
        return "body:good Keep core's requirements: " + "; ".join(
            item["id"] + " (" + item["kind"] + "): " + item["statement"] for item in records["contracts"])

    def test_the_knowledge_is_read_from_the_workspace_before_the_repair_without_a_call(self):
        self.author()

        def repair_(context):
            """~读知识文件: the round's workspace, read before it answers (the index names each capability's file),
            and the repair names the requirements of the capability that failed."""
            files = self.knowledge[context["round"]]
            core = files["knowledge/" + files["knowledge/index.json"]["record_files"]["capabilities"]["core"]]
            return {**body("good", "repair"), "instructions": self.named(core)}
        rows = [R1V2("B4", REGRESSED),  # R1V2("回归")
                [("run_agent", repair_),  # ~读知识文件 (no call), 修复
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?compare_behavior", {}, PASSED),  # ?全量比较|通过
                 ("?select_candidate", select(2)),  # ?选定
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")  # no get_knowledge, no get_feedback_history: no call
        # "知识放在 controller 的工作区里": the second round's workspace held the index and, in a file of its own named
        # by the index, each selected capability's records and the global requirements' (plan S7).
        files = self.knowledge[2]
        named = files["knowledge/index.json"]["record_files"]
        self.assertEqual(sorted(files), sorted(["knowledge/index.json", "knowledge/" + named["global"],
                                                *("knowledge/" + name for name in named["capabilities"].values())]))
        self.assertEqual(self.contexts[1]["files"]["knowledge_records"], "knowledge/<capability_id>.json")
        package = self.job_dir / "authoring/.nanolize-rewrite/knowledge"
        contracts = [json.loads(line) for line in (package / "contracts.jsonl").read_text().splitlines()]
        core = files["knowledge/" + named["capabilities"]["core"]]
        self.assertEqual(core["contracts"], [item for item in contracts if "core" in item["capabilities"]])
        self.assertTrue(core["contracts"])
        # What reached the repair author from them, with no call.
        requests = [json.loads(path.read_text())
                    for path in (self.job_dir / "author-calls").glob("author-request-*.json")]
        asked = next(item["controller_request"] for item in requests if item["controller_request"]["role"] == "repair")
        self.assertEqual(asked["instructions"], " ".join(self.named(core).split()))  # as guidance keeps text
        self.assertEqual(self.knowledge[1], {})  # before the seal there is no knowledge


class TwoVersionsPathTests(Paths, unittest.TestCase):
    """SC two, 并行试两种写法: "2 轮，两版都比较过"."""

    def test_two_versions_are_written_saved_and_both_compared_in_one_batch(self):
        self.parts_contract()  # test_auto_repair's parts tests: B1 fails two items
        self.author()
        requests = {"requests": [{"workspace_id": "$5.workspace_id", "instructions": "body:B1"},
                                 {"workspace_id": "$6.workspace_id", "instructions": "body:good"}]}
        rows = [[*FZ, ("~create_implementation_workspace", {"reason": "The first version"}),  # ~建实现工作区 ×2
                 ("~create_implementation_workspace", {"reason": "The second version"}),
                 ("~run_workspace_agents", requests),  # ~两个工作区各写一版
                 ("~save_workspace_candidate", {"workspace_id": "$5.workspace_id", "reason": "The first version"}),
                 ("~save_workspace_candidate", {"workspace_id": "$6.workspace_id", "reason": "The second version"}),
                 ("~restore_candidate", {"candidate_id": "$8.candidate_id", "reason": "The first version"},  # ~恢复第 1 版
                  {"candidate_id": "candidate-3", "restored_from": "candidate-1"}),
                 ("compare_behavior", {}, {**REGRESSED, "failures": 2}),  # 全量比较|2 项失败
                 ("~restore_candidate", {"candidate_id": "$9.candidate_id", "reason": "The second one"},  # ~恢复第 2 版
                  {"candidate_id": "candidate-4", "restored_from": "candidate-2"}),
                 ("compare_behavior", {}, PASSED)],  # 全量比较|通过
                [("select_candidate", lambda context: {"candidate_id": context["head"]["candidate"],  # 选定
                                                       "reason": "The version that passes"},
                  {"outcome": "selected", "candidate_id": "candidate-4"}),
                 ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})]]  # ?交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # "同一批里引用刚建好的工作区和候选，两版都做了比较": the references named this batch's workspaces and candidates.
        workspaces = [self.line(1, index)["result"]["workspace_id"] for index in (5, 6)]
        self.assertEqual([item["workspace_id"] for item in self.line(1, 7)["params"]["requests"]], workspaces)
        self.assertEqual([self.line(1, index)["params"]["workspace_id"] for index in (8, 9)], workspaces)
        self.assertEqual([self.line(1, index)["params"]["candidate_id"] for index in (10, 12)],
                         ["candidate-1", "candidate-2"])
        self.assertEqual([self.candidate(identity)["by"] for identity in ("candidate-1", "candidate-2")],
                         ["workspace", "workspace"])
        self.assertEqual(len(self.line(1, 7)["result"]["calls"]), 2)  # one call, two authors
        # "选中的那一版已经比较过，内容相同，证据直接复用": no comparison after the first round; the delivery stands on the
        # second version's comparison (its restore, candidate-4, is the candidate compared there and delivered).
        first, second = self.compared()
        self.assertEqual([self.line(1, index)["result"]["artifact"] for index in (11, 13)], [first, second])
        self.assertEqual(self.delivered()["result"]["candidate"], "candidate-4")
        self.assertEqual(ledger.current(read_state(self.config), "verification")[0]["id"], second)
        self.assertNotIn("reused_evidence", self.delivered()["result"])


class BackPathTests(Paths, unittest.TestCase):
    """SC back, 新候选更差，回到旧候选: "3 轮，不用重新验证"."""

    def test_the_better_older_candidate_is_delivered_on_its_comparison_without_a_new_one(self):
        self.parts_contract()  # B1 fails two items, B4 five
        self.author()
        rows = [R1V2("B1", {**REGRESSED, "failures": 2}),  # R1V2("2 项失败")
                [("run_agent", body("B4", "repair")),  # 修复
                 ("?save_candidate", SAVE),  # ?保存候选
                 ("?compare_behavior", {}, {**REGRESSED, "failures": 5}),  # ?全量比较|5 项失败
                 ("×select_candidate", select(2)),  # ×选定
                 ("×deliver", DELIVER)],  # ×交付
                [("~select_candidate", {"candidate_id": "candidate-1", "reason": "Two failures, not five"},  # ~选定旧候选
                  {"outcome": "done", "candidate_id": "candidate-3", "restored_from": "candidate-1"}),
                 ("deliver", AS_IS, {"outcome": "delivered_with_failures", "unresolved": 2})]]  # 交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "delivered_with_failures")
        # "内容相同，证据直接复用，不用再比较": the third round compares nothing; the restored candidate is delivered on the
        # first candidate's comparison.
        first, _ = self.compared()
        self.assertEqual(self.line(1, 7)["result"]["artifact"], first)
        reused = {"verification": {"artifact": first, "candidate": "candidate-1"}}
        self.assertEqual(self.delivered()["result"]["reused_evidence"], reused)
        self.assertEqual((result["result"]["candidate"], result["result"]["reused_evidence"]), ("candidate-3", reused))
        self.assertEqual(self.candidate("candidate-3")["restored_from"], "candidate-1")


class DiagnosisPathTests(Paths, unittest.TestCase):
    """SC diag, 只看几项检查来诊断: "3 轮，不用重采基线"."""

    def test_screens_diagnose_the_repairs_and_the_full_comparison_follows_under_the_same_contract(self):
        self.manifest["checks"].append(delivery.IMPORTS)  # a check every body passes: naming check-1 is a screen
        self.author()

        def repaired(name, screened, full):
            return [("run_agent", body(name, "repair")),  # 修复
                    ("?save_candidate", SAVE),  # ?保存候选
                    ("?~compare_behavior", {"check_names": ["check-1"]}, screened),  # ?~只比那几项|仍失败 / 通过 (CLEARED)
                    *full]
        rows = [R1V2("B4", REGRESSED),  # R1V2("回归")
                repaired("B1", {**REGRESSED, "scope": "targeted", "failures": 1, "cleared": False},
                         [("×compare_behavior", {}),  # ×全量比较
                          ("×select_candidate", select(2)),  # ×选定
                          ("×deliver", DELIVER)]),  # ×交付
                repaired("good", CLEARED,
                         [("?compare_behavior", {}, {**PASSED, "scope": "full"}),  # ?全量比较|通过
                          ("?select_candidate", select(2)),  # ?选定
                          ("?deliver", DELIVER, {"outcome": "completed_with_gaps"})])]  # ?交付
        result = self.play(rows, max_attempts=3)
        self.assert_page(result, rows, "completed_with_gaps")
        # "契约不变，不用回到冻结阶段": no contract was saved and no baseline captured after the seal.
        ran = [entry["tool"] for entry in self.ops() if entry["status"] == "ok"]
        self.assertEqual(ran.count("capture_baseline"), 1)
        self.assertNotIn("save_contract", ran)
        self.assertEqual(ledger.head(read_state(self.config).progress)["contract"], "initial")
        # "定向比较也不会顶掉全量比较": the delivery stands on the full comparison of the third round.
        self.assertEqual(ledger.current(read_state(self.config), "verification")[0]["id"],
                         self.line(3, 4)["result"]["artifact"])
        self.assertEqual(self.delivered()["result"]["candidate"], "candidate-3")


class PartsPathTests(Paths, unittest.TestCase):
    """SC parts, 冻结时先看覆盖，再分批设计测试: "冻结占 3 轮，可以分批设计". Two leaves have no valid test (extra and
    fmt: a check that only imports them is no test of their behavior); the scripted designer writes one for each."""
    DESIGNER = r'''"""Every role of a leaf test policy of tests/test_flexible_paths.py, by its payload (as the job
mode of test_leaf_test_design's runner)."""
import json, re, sys
result, tests = sys.argv[1], json.loads(sys.argv[2])
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:  # a test designer: the leaf's one test
    leaf = payload["leaf"]["id"]
    answer = {"tests": [{"path": payload.get("directory", "") + "test_" + leaf + ".py", "content": tests[leaf][0],
                         "features": [], "knowledge_ids": []}] if leaf in tests else []}
else:  # a reviewer of designed tests
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
open(result, "w").write(json.dumps(answer))
'''
    TESTS = {"extra": ("import extra\n\n\ndef test_export():\n    assert extra.export(5) == '5'\n",
                       "export returns its argument as a decimal string."),
             "fmt": ("import fmt\n\n\ndef test_render():\n    assert fmt.render(3) == '[3]'\n",
                     "render puts its argument in square brackets.")}

    def selection(self, owner, percent=50):
        return {**fixture.ExecutionTests.selection(self, owner, percent), "excluded": []}  # every leaf

    def repository(self):
        """The fixture's original with a leaf fmt, a pytest stand-in and checks that leave extra and fmt without a
        valid test (test_regressions_freeze's DesignJob, with a second such leaf); returns the leaf test policy."""
        (self.root / "fmt.py").write_text(FMT)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design.FAKE_PYTEST)
        (self.root / "tests/test_values.py").write_text("from core import read\n\n\ndef test_read():\n"
                                                        "    assert read({'x': 0}, 'x', 9) == 0\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Formatting, and a pytest runner")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["capabilities"].append({"id": "fmt", "label": "Format", "parent": "app", "paths": ["fmt.py"]})
        self.manifest["checks"] += [
            {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "bin/pytest", "tests/test_values.py"]},
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]},
            {"name": "fmt-weak", "capabilities": ["fmt"], "argv": [sys.executable, "-B", "-c", "import fmt"]}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        (self.base / "designer.py").write_text(self.DESIGNER)
        writer = [sys.executable, "-B", str(self.base / "designer.py"), "{result_path}", json.dumps(self.TESTS)]
        return {**design.POLICY, "strict": False, "runner_argv": writer, "budget_seconds": 1200}

    def test_tests_are_designed_for_a_few_leaves_then_the_rest_and_the_mainline_follows_the_seal(self):
        policy = self.repository()
        self.author({"good": {"core.py": GOOD, "extra.py": EXTRA, "fmt.py": FMT}})

        def uncovered(item):
            return item["result"]["leaves_without_valid_test"]

        def key(context):
            """The first of the leaves the baseline left without a valid test, as the round's results say."""
            return {"leaves": uncovered(next(item for item in context["last_results"]
                                             if item["tool"] == "capture_baseline"))[:1]}

        def rest(context):
            """The others: the leaves the first capture named (the workspace's history.jsonl keeps every call), but
            those the last design accepted a test for (its per_leaf, among the round's results; whether a leaf
            has a valid test now, only the capture after the designs says)."""
            with (self.workspaces[context["round"]] / "history.jsonl").open() as lines:
                captured = next(row for row in map(json.loads, lines) if row["tool"] == "capture_baseline")
            designed = next(item for item in context["last_results"] if item["tool"] == "design_leaf_tests")
            covered = {row["leaf"] for row in designed["result"]["per_leaf"] if row["accepted"]}
            return {"leaves": [leaf for leaf in uncovered(captured) if leaf not in covered]}
        rows = [[("create_workspace", {}),  # 建工作区 (the page's 写事实 after it is a step no job has any more)
                 ("capture_baseline", {},  # 采基线
                  {"outcome": "ready", "usable": True, "leaves_without_valid_test": ["extra", "fmt"],
                   "missing_leaves": 2})],
                # The page's ~覆盖审计 (audit_coverage) is not called: the controller has that tool no more (plan S8).
                # What it would say, capture_baseline's result says: which leaves have no valid test.
                [("~design_leaf_tests", key,  # ~只设计关键的几个叶节点
                  {"outcome": "done", "plan_changed": True, "recapture_owed": True})],
                [("~design_leaf_tests", rest,  # ~再设计其余的叶节点
                  {"outcome": "done", "plan_changed": True, "recapture_owed": True}),
                 # Not on the page: a design ends at its commit, and the seal is refused while the job owes the
                 # capture of the tree that holds the designed tests. The two designs owe one.
                 ("capture_baseline", {},
                  {"outcome": "ready", "reused": False, "leaves_without_valid_test": [], "missing_leaves": 0}),
                 ("seal_contract", {}, {"outcome": "done"})],  # 封存
                delegate("deliver", 20)]  # "之后回到主线：重写、验证、交付"
        result = self.play(rows, max_attempts=3, check_validation=policy)
        self.assert_page(result, rows, "completed_with_gaps")
        # The second and third rounds designed for the leaves the first capture named: the first one, then the rest;
        # each call's result says what each leaf it gave a designer got.
        self.assertEqual([self.line(number, 1)["params"] for number in (2, 3)], [{"leaves": ["extra"]},
                                                                                  {"leaves": ["fmt"]}])
        self.assertEqual([[(row["leaf"], row["accepted"]) for row in self.line(number, 1)["result"]["per_leaf"]]
                          for number in (2, 3)], [[("extra", 1)], [("fmt", 1)]])
        # "冻结占 3 轮": the freeze took the first three rounds; the fourth delegated the rest to the mainline.
        self.assertEqual({entry["ref"]["round"] for entry in self.ops() if entry["tool"] in FREEZE}, {1, 2, 3})
        steps = [entry for entry in self.ops() if (entry.get("ref") or {}).get("round") == 4]
        self.assertEqual([(entry["ref"], entry["tool"], entry["status"]) for entry in steps], [
            ({"round": 4, "follow": number}, tool, "ok") for number, tool in enumerate(
                ["run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"], 1)])
        self.assertEqual(self.delivered()["params"]["require"], "best_reachable")
        # "可以指定叶节点": each call designed for its leaves. The page's "每次接受了测试都会重采基线" was the capture a
        # design made inside itself; now the designs of several calls pay one capture, the step before the seal.
        record = json.loads((self.job_dir / "designed-tests.json").read_text())
        self.assertEqual([call_["leaves"] for call_ in record["calls"]], [["extra"], ["fmt"]])
        self.assertEqual([[test["capability"] for test in call_["accepted"]] for call_ in record["calls"]],
                         [["extra"], ["fmt"]])
        baselines = [item["id"] for item in ledger.index(read_state(self.config).history) if item["kind"] == "baseline"]
        self.assertEqual(baselines, [self.line(1, 2)["result"]["artifact"], self.line(3, 2)["result"]["artifact"]])
        self.assertEqual(len(set(baselines)), 2)


class StallPathTests(Paths, unittest.TestCase):
    """SC stall, 修复停滞: "5 轮，带失败交付"."""

    def test_a_stalled_repair_delivers_the_candidate_of_fewest_failures_on_its_comparison(self):
        self.parts_contract()  # B2 fails three items, B3 four, B4 five
        self.author()

        def repaired(name, failures):
            return [("run_agent", body(name, "repair")),  # 修复
                    ("?save_candidate", SAVE),  # ?保存候选
                    ("?compare_behavior", {}, {**REGRESSED, "failures": failures}),  # ?全量比较|仍回归
                    ("×select_candidate", select(2)),  # ×选定
                    ("×deliver", DELIVER)]  # ×交付

        def fewest(context):
            """The candidate with the fewest failures, from the round's advice (its candidates and what each fails)."""
            found = context["advice"]["candidates"]
            least = min(item["failures"] for item in found)
            return {"candidate_id": next(item["candidate"] for item in found if item["failures"] == least),
                    "reason": "The fewest failures"}
        rows = [R1V2("B2", {**REGRESSED, "failures": 3}),  # R1V2("回归")
                # R2–R4: "重复 3 轮，失败没有减少，停止修复"
                repaired("B4", 5), repaired("B3", 4), repaired("B4-again", 5),
                [("~select_candidate", fewest,  # ~选定失败最少的候选
                  {"outcome": "done", "candidate_id": "candidate-5", "restored_from": "candidate-1"}),
                 ("deliver", AS_IS, {"outcome": "delivered_with_failures", "unresolved": 3})]]  # 交付
        result = self.play(rows, max_attempts=5)
        self.assert_page(result, rows, "delivered_with_failures")
        # The advice the fifth round read stops the repair too: three rounds without fewer failures restore the best.
        advised = self.contexts[4]["advice"]
        self.assertEqual((advised["next"]["action"], advised["next"]["stop_reason"], advised["next"]["restore"],
                          advised["stalled_rounds"]), ("restore_best", "repair_stalled", "candidate-1", 3))
        # "证据直接复用": the fifth round compares nothing; the restored candidate is delivered on candidate-1's comparison.
        self.assertEqual(len(self.compared()), 4)
        reused = {"verification": {"artifact": self.line(1, 7)["result"]["artifact"], "candidate": "candidate-1"}}
        self.assertEqual(self.delivered()["result"]["reused_evidence"], reused)
        self.assertEqual((result["result"]["candidate"], result["result"]["reused_evidence"]), ("candidate-5", reused))
        self.assertEqual(self.author_calls(), 4)


if __name__ == "__main__":
    unittest.main()
