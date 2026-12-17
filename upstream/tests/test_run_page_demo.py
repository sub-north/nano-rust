# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pages that play runs on the run page (scripts/run_page_demo.py), and the page of real runs
rebuilt from their trajectories (scripts/run_page_trajectory.py: docs/run-page-demo.html).

Until 2026-11-24 the page played seven runs of a small fixture project, recorded with offline
runners. Those runs and their recorder are gone: the page plays real runs. A trajectory is a
Markdown file made from a run's own records; the tests here read one written for them (two jobs of
a pair, a design with two designers, a parallel group, a controller round, a comparison) and hold
the rebuilt frames to what its tables say.

A run can also be replayed from the views its live page showed (scripts/run_page_recorded.py): each
view's flow is made again from the journal as it stood at the view's moment, which RecordedTests
holds against the views of the same trajectory at those moments.

The same Markdown is also rebuilt into a trajectory of the recorder's own shape
(scripts/trajectory_markdown.py), which the trajectory page shows beside recorded runs:
MarkdownTrajectoryTests.

The player plays the same runs on the overview page too (run_page_demo.render with page="overview",
run_page_demo.overview: docs/run-overview-demo.html). That page also asks for the run's plan: OverviewTests
holds what the player answers, by running the built page's player in Node."""
import base64
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_page_demo as demo  # noqa: E402
import run_page_recorded as recorded  # noqa: E402
import run_page_trajectory as replay  # noqa: E402
import trajectory_markdown  # noqa: E402

from nanolize import run_dashboard, run_flow, trajectory, trajectory_site  # noqa: E402

ASSETS = ROOT / "src" / "nanolize" / "assets"
MAIN, DRAFT = "aaaaaaaa" + "1" * 24, "bbbbbbbb" + "2" * 24
TRAJECTORY = """# confkit 压缩实验的轨迹：示例

到 **2026-11-22 12:00（PST）** 为止。

## 1. 配置

| 项目 | 内容 |
| --- | --- |
| 实验 | 用 nanolize 压缩 confkit（`main` @ `0000000`），选中 3 项，留下 4 条检查 |
| 选项 | `unattended=on parallel=on pair=on` |
| 作业 | 主作业 `aaaaaaaa`（completed_with_gaps）；草稿作业 `bbbbbbbb`（draft_ready） |
| 结束状态 | `completed_with_gaps`；缺口：`original_checks_not_verified` |
| 体积 | 1,000 → 250 token，25.00% |
| 原测试的迁移 | 给了 2 条，迁移成 1 条；没能验证的原测试函数 1 个 |

## 2. 主持会话

| 时间 | 第几分钟 | 类型 | 内容 |
| --- | --- | --- | --- |
| 10:00:05 | 0.1 | 调用 | `nanolize:record_run_progress` {"stage": "discover", "status": "active", "summary": "Mapping", "steps": [{"id": "env", "status": "active"}]} |
| 10:00:30 | 0.5 | 调用 | `Bash` ls |
| 10:01:00 | 1.0 | 调用 | `nanolize:record_run_progress` {"stage": "discover", "status": "done", "summary": "Mapped a long story that the trajectory cuts sh … |
| 10:01:30 | 1.5 | 调用 | `nanolize:record_run_progress` {"stage": "scope", "status": "active"} |

## 3. 两个作业的事件和操作（按时间）

| 时间 | 第几分钟 | 作业 | 类型 | 内容 |
| --- | --- | --- | --- | --- |
| 10:02:00 | 2.0 | 主 | 事件 | `pair_started` [queued] This run is two jobs: a draft job (%(draft)s) writes meanwhile. |
| 10:02:00 | 2.0 | 草稿 | 事件 | `pair_started` [queued] The draft job of a pair: its main job (%(main)s) freezes. |
| 10:02:05 | 2.1 | 草稿 | 操作 | `create_workspace` → created（10 秒），由 strategy:fixed 发起 |
| 10:02:05 | 2.1 | 主 | 操作 | `create_workspace` → created（20 秒），由 strategy:fixed 发起 |
| 10:02:06 | 2.1 | 主 | 事件 | [preparing] Creating isolated original and candidate worktrees. |
| 10:02:25 | 2.4 | 主 | 操作 | `capture_baseline` → ready（60 秒），由 strategy:fixed 发起 |
| 10:02:26 | 2.4 | 主 | 事件 | [baseline] Capturing the original baseline. |
| 10:02:30 | 2.5 | 草稿 | controller | 第 1 轮（applied，20 秒，2 个调用：`run_parallel_agents`、`save_candidate`）：Two scopes | at once. |
| 10:02:30 | 2.5 | 草稿 | 操作 | `run_parallel_agents` → done（600 秒），由 strategy:controller 发起 |
| 10:03:25 | 3.4 | 主 | 操作 | `design_leaf_tests` → done（900 秒），由 strategy:fixed 发起 |
| 10:03:26 | 3.4 | 主 | 事件 | [baseline] Designing tests for 2 selected leaves without a valid test. |
| 10:12:30 | 12.5 | 草稿 | 操作 | `save_candidate` → done（5 秒），候选 candidate-3，由 strategy:controller 发起 |
| 10:12:36 | 12.6 | 草稿 | 事件 | `candidate_saved` [refactoring] The drafts are saved as candidate-3. |
| 10:12:40 | 12.7 | 草稿 | 操作 | `compare_behavior` → regressed（30 秒），候选 candidate-3，由 strategy:controller 发起 |
| 10:13:15 | 13.2 | 草稿 | 事件 | [draft_ready] The first implementation is written and saved (candidate-3). |
| 10:18:25 | 18.4 | 主 | 操作 | `seal_contract` → done（10 秒），由 strategy:fixed 发起 |
| 10:18:40 | 18.7 | 主 | 操作 | `import_draft` → imported（5 秒），由 strategy:fixed 发起 |
| 10:18:50 | 18.8 | 主 | 操作 | `compare_behavior` → regressed（60 秒），候选 candidate-1，由 strategy:fixed 发起 |
| 10:20:00 | 20.0 | 主 | controller | 第 1 轮（applied，30 秒，3 个调用：`run_agent`、`save_candidate`、`compare_behavior`）：Repair the reader. |
| 10:20:00 | 20.0 | 主 | 操作 | `run_agent` → completed（300 秒），候选 candidate-1，由 strategy:controller 发起 |
| 10:25:05 | 25.1 | 主 | 操作 | `save_candidate` → done（5 秒），候选 candidate-1，由 strategy:controller 发起 |
| 10:25:10 | 25.2 | 主 | 事件 | `candidate_saved` [refactoring] The drafts are saved as candidate-2. |
| 10:25:15 | 25.3 | 主 | 操作 | `compare_behavior` → checks_passed（60 秒），候选 candidate-2，由 strategy:controller 发起 |
| 10:26:20 | 26.3 | 主 | 操作 | `check_installation` → passed（20 秒），候选 candidate-2，由 strategy:controller 发起 |
| 10:26:45 | 26.8 | 主 | 操作 | `deliver` → completed_with_gaps（30 秒），候选 candidate-2，由 strategy:controller 发起 |
| 10:27:20 | 27.3 | 主 | 事件 | [completed] Delivered with gaps (original checks not verified); no full preservation claim is made. |

## 4. 模型会话（每次调用）

| 开始 | 结束 | 第几分钟 | 作业 | 角色 | 位置 | 秒 | 轮数 | 美元 | 输入 token（含缓存） | 输出 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10:02:10 | 10:02:30 | 2.2 | 草稿 | controller | controller/0001 | 20 | 2 | 0.10 | 1,000 | 100 |
| 10:02:35 | 10:10:00 | 2.6 | 草稿 | 作者 | implementation-workspaces/workspace-000000000001/authoring | 445 | 20 | 1.00 | 20,000 | 500 |
| 10:02:35 | 10:12:20 | 2.6 | 草稿 | 作者 | implementation-workspaces/workspace-000000000002/authoring | 585 | 20 | 1.00 | 30,000 | 500 |
| 10:03:30 | 10:08:00 | 3.5 | 主 | 测试设计者 | design/round-1/read_values_0a1b2c3d | 270 | 9 | 0.50 | 9,000 | 300 |
| 10:03:30 | 10:09:00 | 3.5 | 主 | 测试设计者 | design/round-1/merge | 330 | 9 | 0.50 | 9,000 | 300 |
| 10:12:00 | 10:14:00 | 12.0 | 主 | 测试评审者 | design/review/merge | 120 | 4 | 0.20 | 4,000 | 100 |
| 10:14:10 | 10:17:00 | 14.2 | 主 | 测试设计者 | design/round-2/merge | 170 | 5 | 0.30 | 5,000 | 200 |
| 10:19:30 | 10:20:00 | 19.5 | 主 | controller | controller/0001 | 30 | 2 | 0.10 | 2,000 | 100 |
| 10:20:05 | 10:25:00 | 20.1 | 主 | 作者 | authoring | 295 | 12 | 0.60 | 12,000 | 400 |

每个叶子的结果：

| 叶子 | 通过的测试文件 | 通过的场景文件 | 固定测试 | 被拒的测试（按原因） |
| --- | --- | --- | --- | --- |
| read-values | 2 | 1 | 0 | – |
| merge | 1 | 0 | 1 | reviewer_veto 1 |

## 5. 候选、对比和修复

| 开始 | 第几分钟 | 作业 | 做什么 | 范围或叶子 | 分钟 | 轮数 | 美元 | 文件（加 / 改 / 删） | 候选 | 退出码 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10:02:35 | 2.6 | 草稿 | 并行组（split）的请求 1：第一版 | scope-1 | 7.4 | 20 | 1.00 | +3 / 改 0 / 删 0 | candidate-1 | 0 |
| 10:02:35 | 2.6 | 草稿 | 并行组（split）的请求 2：第一版 | scope-2 | 9.8 | 20 | 1.00 | +2 / 改 1 / 删 0 | candidate-2 | 0 |
| 10:02:30 | 2.5 | 草稿 | ↑ 这个并行组整体（含合并） | 2 个请求，冲突 0 处 | 10.0 | – | – | – | candidate-3 | – |
| 10:20:05 | 20.1 | 主 | 单个作者：行为修复 | read-values、merge | 4.9 | 12 | 0.60 | +0 / 改 2 / 删 0 | candidate-1 | 0 |

行为对比：

| 开始 | 第几分钟 | 作业 | 范围 | 候选 | 分钟 | 结果 | 失败的检查 | 没有运行的检查 | 体积 | 记录 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10:12:40 | 12.7 | 草稿 | 完整 | candidate-3 | 0.5 | regressed | 2 | 0 | 26% | `verification-1` |
| 10:18:50 | 18.8 | 主 | 完整 | candidate-1 | 1.0 | regressed | 1 | 0 | 26% | `verification-2` |
| 10:25:15 | 25.3 | 主 | 完整 | candidate-2 | 1.0 | checks_passed | 0 | 0 | 25% | `verification-3` |

<details><summary>草稿作业 `verification-1`（candidate-3，完整对比，10:13:10）里没过的 2 条检查</summary>

| 检查 | 叶子 | 结果变了的用例 | 出错的类型和位置（次数） |
| --- | --- | --- | --- |
| `tests-test-reader` | read-values、schema | `test_keeps_zero` | AssertionError ×1 |
| `scenario-merge-bbbbbb-2` | merge | – | – |

</details>

<details><summary>主作业 `verification-2`（candidate-1，完整对比，10:19:50）里没过的 1 条检查</summary>

| 检查 | 叶子 | 结果变了的用例 | 出错的类型和位置（次数） |
| --- | --- | --- | --- |
| `tests-test-reader` | read-values、schema | `test_keeps_zero`、`test_reads_a_stored_key` | AssertionError ×2 |

</details>
""".replace("%(main)s", MAIN).replace("%(draft)s", DRAFT)


def written(directory, text=TRAJECTORY):
    path = Path(directory) / "confkit-trajectory.md"
    path.write_text(text, encoding="utf-8")
    return path


def tools(steps, state=None):
    return [step["tool"] for step in steps if step["kind"] == "tool" and (state is None or step["state"] == state)]


class PlayerTests(unittest.TestCase):
    """The page of the player, whatever runs it holds (run_page_demo.render, refresh)."""
    FRAMES = [{"at": 0.0, "view": {"project": "p", "updated_at": "2026-11-14T10:00:00+00:00", "note": "a </script> in data"}},
              {"at": 1.5, "view": {"project": "p", "updated_at": "2026-11-14T10:00:02+00:00"}}]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.page = Path(temporary.name) / "demo.html"
        held = {"frames": self.FRAMES, "graphs": [{"frame": 2, "graph": {"available": False}}]}
        self.scenarios = [{"id": "one", "title": "A run", "note": "What it is.", "data": demo.pack(held)}]
        self.catalog = {"stages": [], "actors": [], "tools": {"t": {"summary": "</script>"}}}
        self.page.write_text(demo.render(self.scenarios, self.catalog, "A page of runs", [["What it shows.", "它展示什么。"]]), encoding="utf-8")

    def test_the_page_needs_no_server_and_holds_the_run_pages_own_scripts_and_the_frames(self):
        html = self.page.read_text(encoding="utf-8")
        self.assertNotRegex(html, r'<script src=|<link [^>]*stylesheet')
        for name in ("run-flow.js", "run-dashboard.js", "run-graph.js", "theme-assets.css", "theme.css", "run-flow.css", "run-dashboard.css"):
            self.assertIn((ASSETS / name).read_text(encoding="utf-8")[:300], html, name)
        for part in ('id="demo-bar"', 'id="now"', 'id="flow"', 'id="agents"', 'id="detail-main"', 'id="activity"'):
            self.assertIn(part, html)
        self.assertIn("<title>A page of runs</title>", html)
        # Data never ends a script early, and comes back as it was given.
        self.assertEqual(html.count("<script>"), html.count("</script>"))
        held = json.loads(demo.DATA.search(html).group(1))
        self.assertEqual(held["catalog"]["tools"]["t"]["summary"], "</script>")
        self.assertEqual((held["title"], held["about"]), ("A page of runs", [["What it shows.", "它展示什么。"]]))
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(held["scenarios"][0]["data"]))),
                         {"frames": self.FRAMES, "graphs": [{"frame": 2, "graph": {"available": False}}]})
        # The player answers nothing but what it holds: a button's request and a link to a route of the server
        # are told that nothing is running.
        self.assertEqual(html.count("This page replays a run: nothing is running, so the action does nothing."), 3)

    def test_a_refresh_keeps_the_frames_and_takes_the_assets_as_they_are(self):
        built = self.page.read_text(encoding="utf-8")
        self.assertEqual(demo.refresh(self.page, check=True)["changed"], False)
        stale = built.replace("NanolizeRunFlow", "NanolizeOldFlow")
        self.page.write_text(stale, encoding="utf-8")
        self.assertEqual(demo.refresh(self.page, check=True)["changed"], True)
        self.assertEqual(self.page.read_text(encoding="utf-8"), stale, "a check writes nothing")
        self.assertEqual(demo.refresh(self.page)["changed"], True)
        self.assertEqual(self.page.read_text(encoding="utf-8"), built)

    def test_the_script_records_no_run_any_more(self):
        # The seven recorded runs of the fixture project, their recorder and what built a page from recordings.
        for gone in ("record", "SCENARIOS", "build", "unpack", "recording", "unlike"):
            self.assertFalse(hasattr(demo, gone), gone)
        with self.assertRaises(SystemExit):
            demo.main(["record", "somewhere"])


    def test_the_run_pages_player_holds_nothing_of_another_page(self):
        html = self.page.read_text(encoding="utf-8")
        for other in ("@@", "/api/plan", "run-overview", "This replay holds one page", "?frame=N"):
            self.assertNotIn(other, html)
        self.assertNotIn("page", json.loads(demo.DATA.search(html).group(1)))
        self.assertIn("// The selection page is another service's: in its place, a line that says so.", html)

    def test_the_same_runs_play_on_the_overview_page_under_the_same_bar(self):
        page = self.page.with_name("overview.html")
        page.write_text(demo.render(self.scenarios, self.catalog, page="overview"), encoding="utf-8")
        html, run = page.read_text(encoding="utf-8"), self.page.read_text(encoding="utf-8")
        self.assertNotRegex(html, r'<script src=|<link [^>]*stylesheet|@@')
        # The overview's own markup, styles and scripts: the ones its page names, whatever they are.
        source = (ASSETS / "run-overview.html").read_text(encoding="utf-8")
        named = re.findall(r'(?:href|src)="/([\w.-]+\.(?:css|js))"', source)
        self.assertLessEqual({"theme.css", "run-overview.css", "run-progress.js", "run-sky.js", "run-overview.js", "execution.js"}, set(named))
        for name in named:
            self.assertIn((ASSETS / name).read_text(encoding="utf-8")[:300], html, name)
        for part in ('<body class="ov">', 'id="demo-bar"', 'id="sky"', 'id="detail-link"', 'id="bar"', "<title>" + demo.OVERVIEW_TITLE + "</title>"):
            self.assertIn(part, html)
        self.assertNotIn('id="flow"', html)  # the run page's own parts are not in it
        # The bar is the same one, and so are the frames; the page says which page it plays, for a refresh.
        bar = lambda text: text[text.index('<div class="demo-bar"'):text.index("</details>\n</div>\n")].replace(demo.OVERVIEW_TITLE, "A page of runs")
        self.assertEqual(bar(html), bar(run))
        held = json.loads(demo.DATA.search(html).group(1))
        self.assertEqual((held["page"], held["scenarios"], held["catalog"]), ("overview", self.scenarios, self.catalog))
        self.assertEqual(html.count("<script>"), html.count("</script>"))
        # It answers the page's fourth request, completes a graph by a carried plan, and says of a link to the
        # detailed page that the replay holds one page.
        for said in ('if (path === "/api/plan") return answer(200, worded(await plan()));', "whole(usable.graph, await carried)",
                     "This replay holds one page, the overview: the detailed page is not in it."):
            self.assertIn(said, html)
        self.assertNotIn("The selection page is another service's", html)  # the run page's frame is not the player's here
        self.assertEqual(demo.refresh(page, check=True)["changed"], False)
        page.write_text(html.replace("NanolizeRunSky", "NanolizeOldSky"), encoding="utf-8")
        self.assertEqual(demo.refresh(page)["changed"], True)
        self.assertEqual(page.read_text(encoding="utf-8"), html)


# What the test's driver gives the player in place of a browser: the page's elements as far as the player
# touches them, and what it would have shown in an alert. It prints what the player answers frame by frame.
DRIVER = r"""
const fs = require("fs");
const [file, scenario] = process.argv.slice(1);
const html = fs.readFileSync(file, "utf8");
const scripts = [...html.matchAll(/<script>\n([\s\S]*?)\n<\/script>/g)].map(found => found[1]);
const heard = {}, elements = {}, alerts = [];
const element = () => { const own = {}; return {value: "1", textContent: "", add() {}, append() {}, addEventListener(name, run) { own[name] = run; }, own}; };
const document = {documentElement: {lang: ""}, addEventListener(name, run) { heard[name] = run; }, createElement: element,
  getElementById: id => elements[id] || (elements[id] = element()), querySelectorAll: () => []};
const window = {alert: text => alerts.push(text)};
const location = {search: "?autoplay=0&scenario=" + scenario};
const run = code => new Function("window", "document", "location", "Option", code)(window, document, location, function Option() {});
run(scripts[0]); run(scripts[1]);
(async () => {
  await heard.DOMContentLoaded();
  const ask = async path => { const response = await window.fetch(path); return {status: response.status, value: await response.json()}; };
  const out = {frames: [], alerts};
  for (let frame = 1; frame <= Number(elements["demo-seek"].max); frame++) {
    elements["demo-seek"].own.input({target: {value: String(frame)}});
    out.frames.push({plan: await ask("/api/plan"), graph: await ask("/api/graph"), again: await ask("/api/plan"), other: await ask("/api/jobs")});
  }
  const link = href => ({target: {closest: () => ({getAttribute: () => href})}, preventDefault() {}});
  for (const href of ["/detail", "/report/", "https://example.test/"]) heard.click(link(href));
  process.stdout.write(JSON.stringify(out));
})();
"""


class OverviewTests(unittest.TestCase):
    """The runs of the run page's replays on the overview page, each with a plan (run_page_demo.overview)."""
    NODES = [{"id": "confkit", "label": "confkit", "parent": None, "required": True, "in_scope": True, "files": []},
             {"id": "core", "label": "Core", "parent": "confkit", "required": True, "in_scope": True, "files": [], "description": "The core."},
             {"id": "reader", "label": "Read values", "parent": "core", "required": True, "in_scope": True, "files": ["confkit/reader.py"]},
             {"id": "merge", "label": "Layered merge", "parent": "core", "in_scope": True, "files": ["a.py", "b.py"], "depends_on": ["reader", "gone"]},
             {"id": "export", "label": "Export", "parent": "confkit", "in_scope": False, "files": []}]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        view = lambda second, **more: {"at": float(second), "view": {"project": "confkit", "updated_at": "2026-11-14T10:00:%02d+00:00" % second,
                                                                     "review": None, "job": None, **more}}
        review, job = {"review_id": "b4" * 16, "status": "ready"}, {"job_id": "a1" * 16, "status": "running"}
        # A run by hand: before its review, while the review waits for its owner, and with a job; its graph comes with the job.
        frames = [view(0), view(1, review=review), view(2, review=review, job=job)]
        whole = {"frames": frames, "graphs": [{"frame": 3, "graph": {"available": True, "version": "v1", "nodes": self.NODES, "truncated": False}}]}
        (self.base / "cases.html").write_text(demo.render([{"id": "hand", "title": "by hand", "title_zh": "手写", "note": "Written by hand. ",
                                                            "note_zh": "手写的。", "data": demo.pack(whole)}], {"stages": []}), encoding="utf-8")
        # A run rebuilt from the trajectory: its graph lists three leaves under the project, and is a part.
        replay.build(self.base / "runs.html", [written(self.base)])
        self.plans = self.base / "plans"
        self.plans.mkdir()
        capability = lambda name, parent, **more: {"id": name, "label": name.title(), "parent": parent, "description": "", "required": False,
                                                   "surface": "external", "depends_on": [], "files": 1, "tokens": 10, "interface": ["f", "g"],
                                                   "interface_total": 2, **more}
        self.plan = {"schema_version": 1, "available": True, "phase": "job", "project": "confkit", "capabilities": [
            capability("root", None, interface=[], interface_total=0), capability("io", "root", interface=[], interface_total=0),
            capability("read-values", "io"), capability("merge", "io"), capability("schema", "root"), capability("extras", "root"),
            capability("plugins", "extras"), capability("themes", "extras")],
            "relations": [], "manifest_sha256": "1" * 64, "retain_percent": 50.0, "mode": "rewrite", "scope_policy": "explicit", "locked": [],
            "excluded": ["extras"], "operation_contract_digest": "2" * 64, "review_id": None, "submit_url": None, "truncated": False}
        (self.plans / "confkit.json").write_text(json.dumps(self.plan), encoding="utf-8")
        # Not the run's: another project's plan with the same names, a plan that lacks one of the run's leaves, and a file that is no plan.
        (self.plans / "a-other-project.json").write_text(json.dumps({**self.plan, "project": "other"}), encoding="utf-8")
        (self.plans / "b-part.json").write_text(json.dumps({**self.plan, "capabilities": self.plan["capabilities"][:4]}), encoding="utf-8")
        (self.plans / "c-notes.json").write_text(json.dumps({"available": False}), encoding="utf-8")
        self.page = self.base / "overview.html"
        self.built = demo.overview(self.page, [self.base / "runs.html", self.base / "cases.html"], self.plans)

    def played(self, scenario):
        if not shutil.which("node"):
            self.skipTest("node is not installed: the player is not run")
        done = subprocess.run(["node", "-e", DRIVER, str(self.page), scenario], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout)

    def test_the_page_holds_the_runs_of_the_given_pages_and_each_runs_own_plan_where_one_is_given(self):
        self.assertEqual((self.built["scenarios"], self.built["plans"]),
                         (["run-1", "hand"], {"run-1": "confkit.json", "hand": "made of the function graph"}))
        held = json.loads(demo.DATA.search(self.page.read_text(encoding="utf-8")).group(1))
        sources = [json.loads(demo.DATA.search((self.base / name).read_text(encoding="utf-8")).group(1)) for name in ("runs.html", "cases.html")]
        first, second = held["scenarios"]
        # The frames are the pages' own; the catalog is the first page's; nothing else of a page is taken.
        self.assertEqual(([first["data"], second["data"]], held["catalog"], held["page"]),
                         ([sources[0]["scenarios"][0]["data"], sources[1]["scenarios"][0]["data"]], sources[0]["catalog"], "overview"))
        self.assertNotIn("title", held)
        self.assertNotIn("about", held)
        self.assertEqual((demo.opened(first["plan"]), "plan" in second), (self.plan, False))
        # A run says where its plan comes from, in both languages, after what it said of itself.
        self.assertTrue(first["note"].startswith(sources[0]["scenarios"][0]["note"].rstrip()))
        self.assertIn("Its plan here is the run's own (confkit.json): 8 capabilities, 3 of them left out by the selection; the 3 capabilities "
                      "its function graph names are all among them.", first["note"])
        self.assertIn("（confkit.json）：8 个能力，其中 3 个在选择时没有保留；功能图里出现的 3 个能力都在其中。", first["note_zh"])
        self.assertEqual(second["note"], "Written by hand. It carries no plan: the plan here is made of its function graph (5 capabilities), "
                                         "and the number of small stars around a capability is not measured.")
        self.assertIn("由它的功能图推出（5 个能力）", second["note_zh"])
        # Runs of several pages stand in one list: a title that does not name its project is given it.
        self.assertEqual((first["title"], second["title"], second["title_zh"]),
                         (sources[0]["scenarios"][0]["title"], "confkit · by hand", "confkit · 手写"))
        # It is refreshed by the same command as every page of the player, and nothing of the machine is in it.
        self.assertFalse(demo.refresh(self.page, check=True)["changed"])
        self.assertNotIn(str(self.base), self.page.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "two of the pages hold a run called hand"):
            demo.overview(self.base / "twice.html", [self.base / "cases.html", self.base / "cases.html"], self.plans)
        # Without plans every run's plan is made of its graph.
        self.assertEqual(set(demo.overview(self.base / "none.html", [self.base / "runs.html"])["plans"].values()), {"made of the function graph"})

    def test_a_plan_made_of_the_function_graph_is_what_the_server_answers_at_each_moment(self):
        played = self.played("hand")
        before, waiting, working = played["frames"]
        # Before a review is linked there is no plan, and no graph.
        self.assertEqual((before["plan"], before["graph"]["status"]), ({"status": 200, "value": {"schema_version": 1, "available": False}}, 404))
        # While the review waits: its plan, everything kept, and the route a submission goes to.
        plan = waiting["plan"]["value"]
        self.assertEqual((plan["available"], plan["phase"], plan["submit_url"], plan["locked"], plan["excluded"], plan["review_id"], plan["project"]),
                         (True, "review", "/api/jobs", [], [], "b4" * 16, "confkit"))
        self.assertEqual((plan["mode"], plan["scope_policy"], plan["retain_percent"], plan["truncated"], plan["relations"]),
                         ("rewrite", "explicit", 50, False, []))
        for digest in (plan["manifest_sha256"], plan["operation_contract_digest"]):
            self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")
        # The graph's nodes are its capabilities, under their parents; a dependency the graph does not hold is left out.
        self.assertEqual([(item["id"], item["label"], item["parent"], item["required"], item["files"], item["tokens"]) for item in plan["capabilities"]],
                         [("confkit", "confkit", None, True, 0, None), ("core", "Core", "confkit", True, 0, None),
                          ("reader", "Read values", "core", True, 1, None), ("merge", "Layered merge", "core", False, 2, None),
                          ("export", "Export", "confkit", False, 0, None)])
        self.assertEqual(([item["depends_on"] for item in plan["capabilities"]][3], plan["capabilities"][1]["description"]), (["reader"], "The core."))
        # A capability with none under it has a number of interface names its id fixes; a group has none.
        names = {item["id"]: item["interface"] for item in plan["capabilities"]}
        self.assertEqual((names["confkit"], names["core"]), ([], []))
        for leaf in ("reader", "merge", "export"):
            self.assertTrue(3 <= len(names[leaf]) <= 12 and len(set(names[leaf])) == len(names[leaf]), names[leaf])
        self.assertTrue(all(item["interface_total"] == len(item["interface"]) for item in plan["capabilities"]))
        self.assertEqual(waiting["again"], waiting["plan"])  # asked again, the same answer: a selection in the making stands on it
        # With a job: the job's plan, with what the selection left out, and nowhere to submit.
        plan = working["plan"]["value"]
        self.assertEqual((plan["phase"], plan["submit_url"], plan["excluded"], plan["locked"], [item["id"] for item in plan["capabilities"]]),
                         ("job", None, ["export"], [], ["confkit", "core", "reader", "merge", "export"]))
        self.assertEqual(plan["manifest_sha256"], waiting["plan"]["value"]["manifest_sha256"])
        self.assertEqual((working["graph"]["status"], working["graph"]["value"]["nodes"]), (200, self.NODES))  # a whole graph is answered as it is
        # A request that would change something is told that nothing runs; so is a link to a route of the server,
        # and a link to the detailed page that this replay holds one page. A link to another site is left alone.
        nothing = "This page replays a run: nothing is running, so the action does nothing."
        self.assertEqual(working["other"], {"status": 400, "value": {"error": nothing}})
        self.assertEqual(played["alerts"], ["This replay holds one page, the overview: the detailed page is not in it.", nothing])

    def test_a_carried_plan_is_answered_with_the_runs_selection_and_completes_a_graph_that_is_a_part(self):
        played = self.played("run-1")
        first = next(frame for frame in played["frames"] if frame["plan"]["value"]["available"])
        earlier = played["frames"][:played["frames"].index(first)]
        self.assertTrue(earlier and all(frame["plan"]["value"] == {"schema_version": 1, "available": False} for frame in earlier))
        plan = first["plan"]["value"]
        self.assertEqual({**plan, "review_id": None}, self.plan)  # the job's plan as it was saved; the review is the frame's
        self.assertEqual(plan["review_id"], "b4" * 16)
        # The trajectory's graph: three leaves under a node that stands for the project. Answered here: every
        # capability of the plan under its parent, the listed ones as they are listed, the others in scope
        # unless the selection left them or a capability above them out.
        last = played["frames"][-1]["graph"]["value"]
        self.assertEqual([(node["id"], node["parent"], node["in_scope"]) for node in last["nodes"]], [
            ("root", None, True), ("io", "root", True), ("read-values", "io", True), ("merge", "io", True), ("schema", "root", True),
            ("extras", "root", False), ("plugins", "extras", False), ("themes", "extras", False)])
        self.assertEqual((last["truncated"], last["nodes"][2]["label"], last["nodes"][1]["label"]), (True, "read-values", "Io"))
        rebuilt = replay.frame(replay.load(written(self.base)), 10 ** 6)[1]
        self.assertEqual((last["checks"], last["rounds"], last["version"]), (rebuilt["checks"], rebuilt["rounds"], rebuilt["version"]))


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.run = replay.load(written(self.base))

    def at(self, clock):
        hours, minutes, seconds = map(int, clock.split(":"))
        start = self.run["start"]
        return hours * 3600 + minutes * 60 + seconds - (start.hour * 3600 + start.minute * 60 + start.second) + 1  # a second after it

    def test_a_trajectory_is_read_as_its_tables_say(self):
        run = self.run
        self.assertEqual((run["project"], run["parallel"], run["hosted"], run["retained"]), ("confkit", True, True, 4))
        # The run's origin: a little before what its first rows say (their minutes are rounded), in the document's zone.
        self.assertEqual(run["start"].isoformat(), "2026-11-22T09:59:53+08:00")
        self.assertEqual({label: (job["role"], job["id"], job["final"]) for label, job in run["jobs"].items()},
                         {"主": ("main", MAIN, "completed_with_gaps"), "草稿": ("draft", DRAFT, "draft_ready")})
        ops, rounds = run["courses"]["草稿"]
        self.assertEqual([(op["tool"], op["outcome"], op["caller"], op["ref"]) for op in ops], [
            ("create_workspace", "created", "strategy:fixed", None),
            ("run_parallel_agents", "done", "strategy:controller", {"round": 1, "index": 0}),
            ("save_candidate", "done", "strategy:controller", {"round": 1, "index": 1}),
            # What follows a round's calls is the mainline's step, delegated by that round.
            ("compare_behavior", "regressed", "strategy:controller", {"round": 1, "index": 2, "follow": 1})])
        self.assertEqual([(item["round"], item["tools"]) for item in rounds], [(1, ["run_parallel_agents", "save_candidate"])])
        group = ops[1]
        self.assertEqual([(entry["scope"], entry["candidate"], entry["changes"]) for entry in group["sessions"]],
                         [("scope-1", "candidate-1", {"added": 3, "modified": 0, "removed": 0}),
                          ("scope-2", "candidate-2", {"added": 2, "modified": 1, "removed": 0})])
        self.assertEqual((group["made"], ops[2]["made"]), ("candidate-3", "candidate-3"))
        design = next(op for op in run["courses"]["主"][0] if op["tool"] == "design_leaf_tests")
        # A designer's directory is its leaf's id with other characters, and a digest where that changed the id.
        self.assertEqual([(entry["leaf"], entry["round"]) for entry in design["sessions"]], [("read-values", 1), ("merge", 1), ("merge", 2)])
        repair = next(op for op in run["courses"]["主"][0] if op["tool"] == "run_agent")
        self.assertEqual((repair["params"], repair["writes"]), ({"role": "repair", "capabilities": ["read-values", "merge"]}, ["read-values", "merge"]))
        # The host agent's reports, also one the trajectory cut short: its stage and status are still read.
        self.assertEqual([(said["stage"], said["status"]) for _, said in run["reports"]],
                         [("discover", "active"), ("discover", "done"), ("scope", "active")])
        # A free text that holds the table's separator stays one cell.
        self.assertEqual(len(rounds), 1)

    def test_before_the_job_the_page_shows_the_host_agents_stages(self):
        view, shown = replay.frame(self.run, self.at("10:00:06"))
        self.assertIsNone(view["job"])
        self.assertIsNone(shown)
        self.assertEqual((view["stages"]["discover"]["status"], view["stages"]["discover"]["summary"],
                          view["stages"]["discover"]["steps"]), ("active", "Mapping", [{"status": "active", "id": "env"}]))
        self.assertEqual((view["flow"]["focus"]["actor"], view["model"]["current"]), ("host", 0))
        later, _ = replay.frame(self.run, self.at("10:01:31"))
        self.assertEqual((later["stages"]["discover"]["status"], later["stages"]["scope"]["status"]), ("done", "active"))

    def test_a_design_lists_its_designers_and_a_pairs_draft_job_writes_beside_it(self):
        view, shown = replay.frame(self.run, self.at("10:05:00"))
        self.assertEqual((view["job"]["job_id"], view["job"]["status"], view["job"]["pair"]),
                         (MAIN, "running", {"role": "main", "partner_job_id": DRAFT}))
        self.assertEqual(tools(view["flow"]["steps"], "active"), ["design_leaf_tests"])
        [design] = [step for step in view["flow"]["steps"] if step.get("tool") == "design_leaf_tests"]
        self.assertEqual(design["detail"]["designers"], [
            {"leaf": "merge", "round": 1, "batch": 1, "state": "running", "status": None},
            {"leaf": "read-values", "round": 1, "batch": 1, "state": "running", "status": None}])
        self.assertEqual(view["job"]["step_progress"], {"tool": "design_leaf_tests", "stage": "designers", "round": 1})
        draft = view["draft"]
        self.assertEqual((draft["job_id"], draft["status"], tools(draft["steps"], "active")), (DRAFT, "running", ["run_parallel_agents"]))
        [group] = [step for step in draft["steps"] if step.get("tool") == "run_parallel_agents"]
        self.assertEqual((group["by"], group["round"], [(author["scope"], author["state"]) for author in group["detail"]["authors"]]),
                         ("controller", 1, [("scope-1", "running"), ("scope-2", "running")]))
        # The function graph lists the leaves the trajectory names (in any of its tables), and says that it is a part
        # of the plan. Before the contract is sealed it lists no check: the job has not frozen any.
        self.assertEqual(([node["id"] for node in shown["nodes"]], shown["checks"], shown["rounds"], shown["truncated"]),
                         (["project", "merge", "read-values", "schema"], [], [], True))
        self.assertTrue(all("files" not in node for node in shown["nodes"]), "a capability's files are not in a trajectory")
        # While the reviewer works, the design says so; and its newest rounds are the ones listed.
        review, _ = replay.frame(self.run, self.at("10:13:00"))
        self.assertEqual(review["job"]["step_progress"], {"tool": "design_leaf_tests", "stage": "review", "round": 1})
        second, _ = replay.frame(self.run, self.at("10:15:00"))
        self.assertEqual([(row["leaf"], row["round"], row["state"]) for row in second["progress"]["freeze"]["design_sessions"]["sessions"]],
                         [("merge", 1, "ended"), ("read-values", 1, "ended"), ("merge", 2, "running")])

    def test_a_single_author_call_marks_what_it_writes_and_a_comparison_says_what_it_found(self):
        view, _ = replay.frame(self.run, self.at("10:22:00"))
        [repair] = [step for step in view["flow"]["steps"] if step.get("tool") == "run_agent"]
        self.assertEqual((repair["state"], repair["by"], repair["round"], repair["detail"]["writes"]),
                         ("active", "controller", 1, ["read-values", "merge"]))
        compared = [step for step in view["flow"]["steps"] if step.get("tool") == "compare_behavior"]
        self.assertEqual([(step["by"], step["outcome"], step["detail"].get("failed_checks_total")) for step in compared if step["state"] == "done"],
                         [("policy", "regressed", 1)])
        self.assertEqual(view["draft"]["status"], "draft_ready")
        # The graph lists the checks some comparison of the pair's jobs found failing, each under its leaves with the
        # test cases whose result changed, and a round for each full comparison of the run's own job that has ended.
        _, shown = replay.frame(self.run, self.at("10:22:00"))
        self.assertEqual([(check["name"], check["role"], check["capabilities"], check["tests"]) for check in shown["checks"]], [
            # (a case stands under "…": a trajectory names a test's function, not its file)
            ("tests-test-reader", "original", ["read-values", "schema"], ["…::test_keeps_zero", "…::test_reads_a_stored_key"]),
            ("scenario-merge-bbbbbb-2", "check", ["merge"], [])])
        self.assertEqual(shown["rounds"], [{"n": 1, "mode": "initial", "complete": True, "status": "regressed", "decision": None, "rejected": False,
                                            "checks": {"tests-test-reader": {"status": "failed", "failed_tests": ["…::test_keeps_zero", "…::test_reads_a_stored_key"]},
                                                       "scenario-merge-bbbbbb-2": {"status": "passed"}}}])
        ledger = view["progress"]["ledger"]
        self.assertEqual([(row["id"], row["made"]["by"], (row["verification"] or {}).get("status")) for row in ledger["candidates"]],
                         [("candidate-1", "draft", "regressed")])
        # Tokens are the trajectory's, of the sessions that had ended: the controller's round, no author yet.
        self.assertEqual((view["progress"]["strategy"]["tokens"], view["progress"]["counters"]["author_tokens"]), (2100, None))

    def test_the_run_ends_as_its_trajectory_says(self):
        view, _ = replay.frame(self.run, self.run["last"] + 2)
        job = view["job"]
        self.assertEqual((job["status"], view["flow"]["focus"]["state"], view["model"]["terminal"]), ("completed_with_gaps", "ended", True))
        self.assertEqual(job["result"], {
            "summary": "Delivered with gaps (original checks not verified); no full preservation claim is made.",
            "verification_status": "checks_passed", "obligations_complete": True, "installation": {"status": "passed"},
            "size": {"baseline_tokens": 1000, "total_tokens": 250, "retained_percent": 25.0},
            "original_checks": {"summary": {"unverified": 1}}})
        self.assertEqual(tools(view["flow"]["steps"]), ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract", "import_draft",
                                                        "compare_behavior", "run_agent", "save_candidate", "compare_behavior", "check_installation",
                                                        "deliver"])
        # The comparison that passed is the graph's second round: every listed check passed in it.
        _, shown = replay.frame(self.run, self.run["last"] + 2)
        self.assertEqual([(item["n"], item["mode"], item["status"], {entry["status"] for entry in item["checks"].values()}) for item in shown["rounds"]],
                         [(1, "initial", "regressed", {"failed", "passed"}), (2, "behavior_repair", "checks_passed", {"passed"})])
        designed = view["progress"]["freeze"]["designed_tests"]
        self.assertEqual((designed["accepted"], designed["pinned"], designed["rejected"], designed["leaves"]), (3, 1, 1, 2))
        self.assertEqual(view["progress"]["counters"]["author_tokens"], 12400)

    def test_every_moment_is_a_view_of_the_stages_that_ship_and_nothing_of_a_frame_is_a_path(self):
        made = replay.recording(self.run)
        self.assertGreater(len(made["frames"]), 20)
        for item in made["frames"]:
            self.assertEqual(tuple(stage["id"] for stage in item["view"]["model"]["stages"]), tuple(run_dashboard.STAGE_IDS))
            self.assertEqual(item["view"]["flow"]["schema_version"], run_flow.SCHEMA_VERSION)
        self.assertEqual([item["at"] for item in made["frames"][:3]], [0.0, 1.0, 2.0])
        self.assertTrue(made["graphs"])
        # A long run is thinned to what a page can hold; its first and its last moment stay.
        moments = replay.moments(self.run)
        self.assertLessEqual(len(moments), replay.MAX_MOMENTS)
        self.assertEqual((moments[0], moments[-1]), (1, self.run["last"] + 2))

    def test_a_trajectory_without_a_host_session_begins_with_its_job_and_one_that_names_calls_by_their_round_is_read_so(self):
        text = TRAJECTORY.replace("| 时间 | 第几分钟 | 类型 | 内容 |", "| 何时 | 第几分钟 | 类型 | 内容 |")
        text = text.replace("，由 strategy:controller 发起 |\n| 10:25:05", "，第 1 轮的第 1 个调用 |\n| 10:25:05")
        text = text.replace("由 strategy:fixed 发起", "").replace("，由 strategy:controller 发起", "")
        run = replay.load(written(self.base, text))
        self.assertEqual((run["hosted"], run["reports"]), (False, []))
        self.assertGreater(replay.moments(run)[0], 60)  # no moment before the job
        view, _ = replay.frame(run, replay.moments(run)[0])
        self.assertEqual((view["stages"]["discover"]["status"], view["stages"]["scope"]["status"]), ("done", "done"))
        ops, _ = run["courses"]["主"]
        chosen = [(op["tool"], op["caller"], op["ref"]) for op in ops if op["tool"] in ("run_agent", "save_candidate")]
        self.assertEqual(chosen, [("run_agent", "strategy:controller", {"round": 1, "index": 0}), ("save_candidate", "strategy:fixed", None)])

    def test_a_file_that_is_no_trajectory_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no table of its jobs' events"):
            replay.read(written(self.base, "# notes\n\n| 项目 | 内容 |\n| --- | --- |\n| a | b |\n"))


class RecordedTests(unittest.TestCase):
    """A run replayed from the views its live page showed (run_page_recorded)."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.run = replay.load(written(self.base))
        self.job = [job for job in self.run["jobs"].values() if job["role"] == "main"][-1]
        self.partner = next(job for job in self.run["jobs"].values() if job["role"] == "draft" and job["pair"] == self.job["pair"])
        # The job's whole journal, as its file holds it once the run has ended, and the job's settings.
        self.journal, _ = replay._journal(self.run, self.job, self.run["courses"][self.job["label"]], self.run["last"])
        self.config = {"strategy": {"name": "controller", "owner_attends": False,
                                    **({"parallel": {"enabled": True, "max_agents": 4, "speculation": 2, "widen": True}} if self.run["parallel"] else {})},
                       "pair": {"role": "main"}}

    def test_the_journal_of_a_moment_is_what_was_written_by_then(self):
        at = lambda second: "2026-11-24T00:00:%02d+00:00" % second
        journal = [{"kind": "session", "seq": 1, "session": 1, "time": at(0)},
                   {"kind": "start", "seq": 2, "process": {"pid": 7}, "op": {"tool": "create_workspace", "started_at": at(1)}},
                   {"kind": "op", "seq": 3, "id": "op-2", "tool": "create_workspace", "started_at": at(1), "duration_seconds": 2.0, "status": "ok"},
                   {"kind": "start", "seq": 4, "process": {"pid": 7}, "op": {"tool": "capture_baseline", "started_at": at(4)}},
                   {"kind": "decision", "seq": 5, "time": at(20), "result": {"round": 1}},
                   {"kind": "op", "seq": 6, "id": "op-4", "tool": "capture_baseline", "started_at": at(4), "duration_seconds": 30.0, "status": "ok"},
                   {"kind": "op", "seq": 7, "id": "r1-install", "tool": "check_installation", "started_at": at(40), "status": "not_triggered"},
                   {"kind": "op", "seq": 8, "id": "untimed", "tool": "deliver"}]
        lines = lambda second: recorded.journal_at(journal, recorded._seconds(at(second)))
        self.assertEqual([[entry["seq"] for entry in lines(second)] for second in (0, 2, 5, 25, 35, 45)],
                         [[1], [1, 2], [1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]])
        # A call that had begun ran at that moment: the process its start line names is gone now and is not asked.
        self.assertEqual([entry.get("process") for entry in lines(5) if entry["kind"] == "start"], [None, None])
        self.assertEqual(journal[1]["process"], {"pid": 7})  # the journal read is not changed

    def test_a_views_flow_made_again_from_the_journal_of_its_moment_is_the_flow_of_that_moment(self):
        """What a recorded run's replay rests on: the journal's lines up to a moment, read by today's model, give the
        flow the page had then. Held against the views of the same run made at those moments."""
        for clock in ("10:06:00", "10:20:00", "10:40:00", "10:58:00"):
            view, _ = replay.frame(self.run, TrajectoryTests.at(self, clock))
            saved = json.loads(json.dumps({**view, "flow": {"steps": []}}))  # as saved: whatever flow it held is made again
            again = recorded.rebuilt(saved, self.journal, self.config)
            self.assertEqual(json.loads(json.dumps(again["flow"])), json.loads(json.dumps(view["flow"])), clock)
            self.assertEqual(again["job"], json.loads(json.dumps(view["job"])))  # the job's own record is the saved one
        # What a view holds of the machine is taken out, and a run nobody attended says so.
        first, _ = replay.frame(self.run, TrajectoryTests.at(self, "10:20:00"))
        local = recorded.rebuilt({**first, "review": {**first["review"], "url": "http://127.0.0.1:43210"}}, self.journal, self.config, unattended=True)
        self.assertEqual((local["review"]["url"], local["review"]["unattended"]), ("http://127.0.0.1:0", True))
        self.assertEqual([(step["actor"], step.get("unattended")) for step in local["flow"]["steps"] if step.get("name") == "submit"], [("host", True)])
        self.assertNotIn("unattended", first["review"])  # the saved view is not changed

    def test_a_recorded_run_is_added_to_a_page_and_stays_when_the_page_is_built_again(self):
        moment = lambda clock: replay.frame(self.run, TrajectoryTests.at(self, clock))
        (early, graph), (later, other) = moment("10:20:00"), moment("10:58:00")
        newer = {**graph, "version": "after"} if graph else {"version": "after", "available": True, "nodes": [], "checks": [], "rounds": []}
        saved = [(early, graph), (early, newer), ({**early, "updated_at": later["updated_at"]}, None), (later, other)]
        data = recorded.recording(saved, self.journal, self.config)
        # A frame for each view that shows something new; the newest graph read under a view is that frame's.
        self.assertEqual(len(data["frames"]), 2)
        self.assertEqual([entry["frame"] for entry in data["graphs"]], [1, 2] if other else [1])
        self.assertEqual(data["graphs"][0]["graph"]["version"], "after")
        self.assertEqual(data["frames"][0]["at"], 0.0)
        self.assertGreater(data["frames"][1]["at"], 0.0)
        page = self.base / "runs.html"
        replay.build(page, [written(self.base)])
        item = recorded.scenario("live", "A run, recorded", "一次运行，录制", "Recorded: 2 views its live page received while it ran.", "录制", data)
        self.assertEqual(recorded.add(page, item)["scenarios"], ["run-1", "live"])
        held = json.loads(demo.DATA.search(page.read_text(encoding="utf-8")).group(1))
        self.assertEqual((held["title"], held["scenarios"][1]["recorded"]), ("nanolize run page · real runs", True))
        self.assertEqual(held["about"], [*replay.ABOUT, *recorded.ABOUT])
        # Added again it takes its own place, and the page built again from its trajectories keeps it.
        self.assertEqual(recorded.add(page, {**item, "title": "The same run"})["scenarios"], ["run-1", "live"])
        self.assertEqual(replay.build(page, [written(self.base)])["scenarios"], ["run-1", "live"])
        held = json.loads(demo.DATA.search(page.read_text(encoding="utf-8")).group(1))
        self.assertEqual(([entry["title"] for entry in held["scenarios"]][1], held["title"], held["about"]),
                         ("The same run", "nanolize run page · real runs", [*replay.ABOUT, *recorded.ABOUT]))
        self.assertFalse(demo.refresh(page, check=True)["changed"])
        self.assertNotIn(str(self.base), page.read_text(encoding="utf-8"))


class MarkdownTrajectoryTests(unittest.TestCase):
    """A trajectory written as Markdown, rebuilt into the document ``nanolize trajectory record`` writes."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = written(self.base)
        self.document = trajectory_markdown.document(self.source)

    def test_the_document_has_the_recorders_shape_and_says_that_it_is_rebuilt(self):
        document, run = self.document, replay.load(self.source)
        self.assertEqual((document["kind"], document["schema_version"], document["project"]), (trajectory.KIND, trajectory.SCHEMA_VERSION, "confkit"))
        self.assertEqual((document["recorder"]["rebuilt"], document["recorder"]["detail"], document["recorder"]["snapshots"]), ("markdown", "owner", 1))
        self.assertEqual(document["limitations"], [*trajectory.LIMITATIONS, trajectory_markdown.REBUILT])
        self.assertEqual(document["sources"]["trajectory written as Markdown"], Path(self.source).name)
        self.assertEqual(document["catalog"], json.loads(json.dumps(trajectory._catalog())))
        # The newest main job, and the draft job of its pair beside it.
        self.assertEqual((document["job"]["job_id"], document["job"]["pair"]["role"], document["draft"]["job"]["job_id"]), (MAIN, "main", DRAFT))
        main = next(job for job in run["jobs"].values() if job["id"] == MAIN)
        self.assertEqual(document["job"]["status"], main["final"])
        self.assertEqual(document["recorder"]["complete"], document["job"]["status"] in trajectory.ENDED)
        # Every operation of the document's tables is a call, in its order, with its time; every round a round.
        course, rounds = run["courses"][main["label"]]
        calls = [step for step in document["steps"] if step["kind"] == "call"]
        self.assertEqual([step["tool"] for step in calls], [op["tool"] for op in course])
        self.assertEqual([step["round"] for step in document["steps"] if step["kind"] == "round"], [item["round"] for item in rounds])
        self.assertTrue(all(step.get("started_at") for step in calls if step["status"] not in ("not_triggered", "pending")))
        self.assertEqual([visit["stage"] for visit in document["visits"]][:1], ["freeze"])
        self.assertEqual(document["totals"]["calls"]["recorded"], len(calls))
        # A call the document left running in a job that ended is ended by the job's end.
        if document["job"]["ended_at"]:
            self.assertEqual([step["id"] for step in calls if step["status"] == "running"], [])

    def test_sessions_candidates_comparisons_and_the_part_of_the_graph_the_document_names(self):
        document, run = self.document, replay.load(self.source)
        label = next(job for job in run["jobs"].values() if job["id"] == MAIN)["label"]
        mine = [row for row in run["sessions"] if row["job"] in (label, "–")]
        self.assertEqual(len(document["sessions"]), len(mine))
        self.assertEqual({item["role"] for item in document["sessions"]} - {"author", "controller", "test_designer", "test_reviewer", "runner_trial"}, set())
        self.assertEqual(sum(item["tokens"].get("total", 0) for item in document["sessions"]), sum(row["tokens"] or 0 for row in mine))
        steps = {step["id"] for step in document["steps"]}
        self.assertTrue(all(item["step"] in steps for item in document["sessions"] if item["step"]))
        designers = [item for item in document["sessions"] if item["role"] == "test_designer"]
        self.assertTrue(designers and all(item.get("capabilities") and item["round"] >= 1 for item in designers))  # a designer has its leaf
        compared = [row for row in run["compares"] if row["job"] == label]
        self.assertEqual([(row["id"], row["scope"], row["outcome"], row["candidate"]) for row in document["comparisons"]],
                         [(row["record"], row["scope"], row["result"], row["candidate"]) for row in compared])
        ids = [row["id"] for row in document["candidates"]]
        self.assertTrue(all(row["candidate"] in ids for row in document["comparisons"] if row["candidate"]))
        self.assertEqual(sum(len(row["comparisons"]) for row in document["candidates"]), sum(1 for row in compared if row["candidate"] in ids))
        graph = document["graph"]
        self.assertIs(graph["truncated"], True)  # a part of the plan: the leaves and the failing checks the document names
        # (the leaves of the document's table of designed tests, and any other its tables of failures name)
        self.assertLessEqual({leaf["id"] for leaf in run["leaves"]}, {node["id"] for node in graph["nodes"] if node.get("parent")})
        self.assertLessEqual(graph["planned_at"], graph["baselined_at"])
        self.assertTrue(all(item.get("at") for item in graph["rounds"]))
        self.assertNotIn("graph", document["draft"])  # the two jobs of a pair have one plan: the graph is the main job's

    def test_the_trajectory_page_takes_it_and_says_where_it_comes_from(self):
        output = self.base / "run.json"
        result = trajectory_markdown.build(self.source, output, "confkit, rebuilt")
        self.assertEqual((result["project"], result["draft"], result["steps"]), ("confkit", True, len(self.document["steps"])))
        loaded = trajectory.load(output)
        self.assertEqual(loaded["label"], "confkit, rebuilt")
        html = trajectory_site.render([loaded], language="zh-CN")
        self.assertEqual(trajectory_site.held(html)["trajectories"][0]["recorder"]["rebuilt"], "markdown")
        script = (ASSETS / "trajectory.js").read_text(encoding="utf-8")
        for said in (trajectory_markdown.REBUILT, "rebuilt from a Markdown trajectory"):
            self.assertIn(json.dumps(said, ensure_ascii=False) + ":", script, said)  # each has its Chinese on the page
        self.assertNotIn(str(self.base), html)
        self.assertIn("recorder.rebuilt", script)


class PageTests(unittest.TestCase):
    def test_the_page_plays_each_trajectory_and_says_that_it_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            built = replay.build(Path(tmp) / "runs.html", [written(tmp)])
            self.assertEqual(built["scenarios"], ["run-1"])
            page = (Path(tmp) / "runs.html").read_text(encoding="utf-8")
            held = json.loads(demo.DATA.search(page).group(1))
            [item] = held["scenarios"]
            self.assertEqual(item["title"], "confkit · 2026-11-22 · pair on · parallel on · performance off")
            self.assertEqual(item["title_zh"], "confkit · 2026-11-22 · pair 开 · parallel 开 · 性能验收 关")
            for note in (item["note"], item["note_zh"]):
                self.assertIn("confkit-trajectory.md", note)
            self.assertIn("Rebuilt from the run's trajectory", item["note"])
            self.assertIn("重建", item["note_zh"])
            self.assertEqual(held["catalog"], json.loads(json.dumps(run_flow.catalog())))
            self.assertEqual(held["about"], replay.ABOUT)
            self.assertTrue(all(len(pair) == 2 for pair in held["about"]))
            frames = json.loads(gzip.decompress(base64.b64decode(item["data"])))
            self.assertEqual(len(frames["frames"]), len(replay.moments(replay.load(written(tmp)))))
            # It is refreshed by the same command as every page of the player, and nothing of the machine is in it.
            self.assertFalse(demo.refresh(Path(tmp) / "runs.html", check=True)["changed"])
            self.assertNotIn(str(tmp), page)

    def test_the_committed_page_shows_the_run_page_that_ships(self):
        committed = ROOT / "docs" / "run-page-demo.html"
        self.assertFalse(demo.refresh(committed, check=True)["changed"],
                         "run python scripts/run_page_demo.py refresh after changing an asset of the run page")

    def test_the_committed_overview_replay_shows_the_overview_page_that_ships_and_the_run_pages_runs(self):
        committed = ROOT / "docs" / "run-overview-demo.html"
        again = "run python scripts/run_page_demo.py overview"
        self.assertFalse(demo.refresh(committed, check=True)["changed"],
                         "run python scripts/run_page_demo.py refresh docs/run-overview-demo.html after changing an asset of the overview page")
        held = json.loads(demo.DATA.search(committed.read_text(encoding="utf-8")).group(1))
        self.assertEqual(held["page"], "overview")
        # Its runs are those of the run page's two replays, frame for frame.
        runs = [item for name in ("run-page-demo.html", "run-page-cases.html")
                for item in json.loads(demo.DATA.search((ROOT / "docs" / name).read_text(encoding="utf-8")).group(1))["scenarios"]]
        self.assertEqual([(item["id"], item["data"]) for item in held["scenarios"]], [(item["id"], item["data"]) for item in runs],
                         "the run page's replays hold other runs: " + again)
        # A plan a run carries is one of docs/data, and it is that run's: it holds every capability the run's graphs name.
        plans = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "docs" / "data").glob("*.json"))}
        carrying = [item for item in held["scenarios"] if "plan" in item]
        self.assertEqual([item["id"] for item in carrying], ["run-1", "run-2"])
        for item in held["scenarios"]:
            name = demo.carried(demo.opened(item["data"]), plans)
            self.assertEqual(demo.opened(item["plan"]) if "plan" in item else None, plans.get(name), item["id"] + ": " + again)
            self.assertIn(name or "It carries no plan", item["note"])
        for item in carrying:
            plan, graphs = demo.opened(item["plan"]), demo.opened(item["data"])["graphs"]
            leaves = {node["id"] for node in graphs[-1]["graph"]["nodes"] if node.get("parent") is not None}
            below = {entry["parent"] for entry in plan["capabilities"]}
            kept = {entry["id"] for entry in plan["capabilities"] if entry["id"] not in plan["excluded"] and entry["id"] not in below}
            self.assertEqual(leaves, kept, item["id"] + ": the leaves of the run's graph are the leaves its plan's selection kept")
            self.assertEqual((plan["phase"], plan["project"], plan["truncated"]), ("job", "detectron2", False))

    def test_the_committed_pages_frames_are_of_the_stages_and_tools_that_ship(self):
        # A refresh takes the page's scripts as they are and keeps the frames: views made by the model of the day
        # they were built, named by that day's catalog.
        held = json.loads(demo.DATA.search((ROOT / "docs" / "run-page-demo.html").read_text(encoding="utf-8")).group(1))
        again = "build the page again from its trajectories (python scripts/run_page_trajectory.py build TRAJECTORY.md ...)"
        self.assertEqual(held["catalog"], json.loads(json.dumps(run_flow.catalog())),
                         "the page names stages, actors and tools as another version did: " + again)
        self.assertTrue(held["scenarios"])
        for item in held["scenarios"]:
            frames = json.loads(gzip.decompress(base64.b64decode(item["data"])))["frames"]
            listed = {tuple(stage["id"] for stage in frame["view"]["model"]["stages"]) for frame in frames}
            self.assertEqual(listed, {tuple(run_dashboard.STAGE_IDS)}, item["id"] + " was built with other stages: " + again)
            # Each run says where it comes from: a trajectory, and that it is rebuilt from it; or the views its live page showed.
            self.assertRegex(item["note"], r"Recorded: \d+ views its live page received" if item.get("recorded")
                             else r"Rebuilt from the run's trajectory \([\w.-]+\.md\)")
            self.assertTrue(any((frame["view"].get("job") or {}).get("job_id") for frame in frames), item["id"])


if __name__ == "__main__":
    unittest.main()
