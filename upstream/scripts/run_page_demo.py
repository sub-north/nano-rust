#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pages that play runs: a page of a run under a player bar, fed frames instead of a server.

    python scripts/run_page_demo.py refresh [--check] [docs/run-page-demo.html]
    python scripts/run_page_demo.py overview [--output docs/run-overview-demo.html] [--plans docs/data] [PAGE.html ...]

A page of this kind is one HTML file that needs no server: a page's own markup, styles and scripts, a
number of runs (each a list of frames: what /api/run would answer at a moment, with the function graph
of that moment) and a player bar that answers the page's requests from the frame shown. The player
plays two pages (PAGES): the run page, and the overview page a run's link opens.

Pages of the run page are made with ``render`` by scripts/run_page_trajectory.py (real runs, rebuilt
from their trajectories: docs/run-page-demo.html) and scripts/run_page_cases.py (four timelines written
by hand: docs/run-page-cases.html). ``overview`` makes the page of the overview page from those pages:
the same runs, frame for frame (docs/run-overview-demo.html). The overview page also asks for the run's
plan (/api/plan): a run carries the answer saved of its own job where the directory of plans holds it
(docs/data: found by the capabilities the run's function graphs name), and for a run without one the
player makes a plan of the run's function graph. Run it again after building a page of the run page again.
A scenario of a run whose owner chose on the page may carry the review's plan with what its owner submitted
(``choice``) and what the review's agent advised (``advice``): see OVERVIEW_PLAN. A scenario may also carry what its
run recorded in another language (``texts``: by language, the recorded text and its translation): a page of that
language is answered with them.

``refresh`` writes any of these pages again from the frames it holds and its page's assets as they are
now, so that the file keeps showing the page that ships. Run it after changing an asset of the page;
``--check`` only says whether that is needed (tests/test_run_page_demo.py runs it). A change of what
/api/run answers needs the frames made again, by the script that made them.

(Until 2026-11-24 this script also recorded seven runs of a small fixture project with offline
runners, and docs/run-page-demo.html played those. They are gone: the page plays real runs.)
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "nanolize" / "assets"


def pack(value):
    return base64.b64encode(gzip.compress(json.dumps(value, separators=(",", ":")).encode(), 9, mtime=0)).decode()


BAR = """<div class="demo-bar" id="demo-bar" role="region" aria-label="Replayed run">
  <div class="demo-row">
    <b class="demo-title">nanolize run page · replayed runs</b>
    <label class="demo-l" for="demo-scenario">Scenario</label>
    <select id="demo-scenario"></select>
    <button type="button" id="demo-first" title="First frame" aria-label="First frame">«</button>
    <button type="button" id="demo-prev" title="Previous frame" aria-label="Previous frame">‹</button>
    <button type="button" id="demo-play" class="demo-play">Play</button>
    <button type="button" id="demo-next" title="Next frame" aria-label="Next frame">›</button>
    <input type="range" id="demo-seek" min="1" max="1" value="1" aria-label="Frame">
    <span class="demo-frame" id="demo-frame"></span>
    <label class="demo-l" for="demo-speed">Speed</label>
    <select id="demo-speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>
    <button type="button" id="demo-lang"></button>
  </div>
  <p class="demo-note" id="demo-note"></p>
  <details class="demo-about"><summary id="demo-about-s">What this page shows</summary><ul id="demo-about"></ul></details>
</div>
"""
STYLE = """
.demo-bar { position: sticky; top: 0; z-index: 30; background: color-mix(in srgb, var(--gray-2) 92%, transparent); color: var(--ink-2);
  border-bottom: 1px solid var(--line); padding: 8px 24px; }
.demo-row { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; max-width: 1320px; margin: 0 auto; }
.demo-title { margin-right: 8px; color: var(--ink); }
.demo-l { font-size: 12px; opacity: .75; }
.demo-bar select, .demo-bar button { font: inherit; font-size: 13px; color: var(--ink); background: var(--panel-3); border: 1px solid var(--line); border-radius: 7px; padding: 3px 9px; cursor: pointer; }
.demo-bar button.demo-play { min-width: 64px; font-weight: 600; background: var(--gray-12); color: var(--gray-1); border-color: transparent; }
.demo-bar input[type=range] { flex: 1 1 160px; min-width: 120px; accent-color: var(--green); }
.demo-frame { font-size: 12.5px; font-variant-numeric: tabular-nums; min-width: 128px; }
.demo-note { max-width: 1320px; margin: 5px auto 0; font-size: 12.5px; opacity: .85; }
.demo-bar :focus-visible { outline: 2px solid var(--green); outline-offset: 2px; }
.demo-about { max-width: 1320px; margin: 4px auto 0; font-size: 12.5px; }
.demo-about summary { cursor: pointer; opacity: .85; }
.demo-about ul { margin: 6px 0 4px; padding-left: 18px; display: grid; gap: 3px; opacity: .92; }
"""
# The player. It is one script for every page it plays; the places written @@name@@ are a page's own (PAGES):
# words, what the page shows, the plan a page asks for, routes, what a link says, the page's parts, the first frame.
PLAYER = r"""
(() => {
  "use strict";
  const DEMO = window.NANOLIZE_DEMO, params = new URLSearchParams(location.search);
  const lang = params.get("lang") === "zh-CN" ? "zh-CN" : "en";
  document.documentElement.lang = lang;  // read by the page's scripts when they start
  const known = DEMO.scenarios.map(item => item.id);
  const chosen = known.includes(params.get("scenario")) ? params.get("scenario") : known[0];
  const scenario = DEMO.scenarios.find(item => item.id === chosen);
  const ZH = {"Play": "播放", "Pause": "暂停", "Scenario": "场景", "Speed": "速度", "frame {n} of {total} · {at} s": "第 {n} / {total} 帧 · {at} 秒",
    "This page replays a run: nothing is running, so the action does nothing.": "这是回放：没有任何东西在运行，这个操作不会生效。",
    "The capability selection page is embedded here in a live run.": "真实运行时，这里嵌入的是能力选择页面。"};
  // What a reader of the proposal should look at, part by part.
  const ABOUT = @@about@@;
  ZH["What this page shows"] = "这页展示什么";@@words@@
  const T = (text, values) => (lang === "zh-CN" && ZH[text] || text).replace(/\{(\w+)\}/g, (slot, key) => values && key in values ? String(values[key]) : slot);
  let frames = [], graphs = [], index = 0, playing = false, timer = null, choosing = 0;
  async function inflate(data) {
    const bytes = Uint8Array.from(atob(data), char => char.charCodeAt(0));
    return JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
  }
  const ready = inflate(scenario.data).then(value => { frames = value.frames; graphs = value.graphs; });
  /* What a run recorded is in the language the run was started in: the names of its capabilities and their
     descriptions, its host's steps, figures and notes. A scenario may carry those texts in another language
     (`texts`: by language, the recorded text and the same in that language): a page of that language is then
     answered with them, in every answer (the run, the plan, the function graph). A text the scenario does not
     carry stays as it was recorded. */
  const texts = (scenario.texts || {})[lang] || null, wordedOnce = new WeakMap();
  function worded(value) {
    if (!texts) return value;
    if (typeof value === "string") return Object.hasOwn(texts, value) ? texts[value] : value;
    if (value === null || typeof value !== "object") return value;
    if (!wordedOnce.has(value)) wordedOnce.set(value, Array.isArray(value) ? value.map(worded) : Object.fromEntries(Object.entries(value).map(([key, item]) => [key, worded(item)])));
    return wordedOnce.get(value);
  }@@plan@@
  const answer = (status, value) => ({ok: status < 400, status, json: async () => value, headers: {get: () => null}});
  // The page asks what it asks a live server; the answers are those of the frame shown.
  window.NANOLIZE_CLOCK = () => frames.length ? Date.parse(frames[index].view.updated_at) : Date.now();
  window.fetch = async (url, init) => {
    await ready;
    const path = String(url);
    if (path === "/api/run") return answer(200, worded(frames[index].view));
    if (path === "/api/catalog") return answer(200, DEMO.catalog);@@routes@@
    if (path === "/api/graph") {
      const usable = graphs.filter(item => item.frame <= index + 1).pop();
      return usable ? answer(200, worded(usable.graph)) : answer(404, {});
    }
    return answer(400, {error: T("This page replays a run: nothing is running, so the action does nothing.")});
  };
  // A link to a route of the page's own server (the delivery's report, a draft job's record) leads nowhere here:
  // a click on one says what a button's request is told.
  document.addEventListener("click", event => {
    const link = event.target && event.target.closest ? event.target.closest("a[href]") : null;
    if (!link || !/^\/(?!\/)/.test(link.getAttribute("href") || "")) return;
    event.preventDefault();
    window.alert(@@link@@);
  }, true);
  const $ = id => document.getElementById(id);
  function show(next) {
    choosing += 1;      // a choice the replay was making for the frame shown before is dropped
    index = Math.max(0, Math.min(frames.length - 1, next));
    $("demo-seek").value = String(index + 1);
    $("demo-frame").textContent = T("frame {n} of {total} · {at} s", {n: index + 1, total: frames.length, at: frames[index].at.toFixed(1)});
    if (window.NanolizeRunPage) window.NanolizeRunPage.refresh();
  }
  function play(on) {
    playing = on && index < frames.length - 1;
    clearTimeout(timer);
    $("demo-play").textContent = T(playing ? "Pause" : "Play");
    if (!playing) return;
    // A frame in which the run waits for its owner's Submit is held for eleven seconds: a real run stays there until
    // its owner acts, and the overview page first shows its map, then lays it flat as the tree to choose from, and
    // (where the page that is played has such a part: `demoSelect`) the replay makes the choice the recorded run
    // submitted, so that what the next frame keeps is seen to be chosen.
    const focus = (frames[index].view.flow || {}).focus || {}, asks = focus.state === "attention" && focus.what === "submit";
    const speed = Number($("demo-speed").value) || 1;
    const wait = (asks ? 11 : Math.max(0.08, Math.min(2.5, frames[index + 1].at - frames[index].at))) / speed;
    if (asks && typeof demoSelect === "function") { const mine = choosing; setTimeout(() => { if (mine === choosing && playing) demoSelect(() => mine === choosing && playing, speed); }, 5600 / speed); }
    timer = setTimeout(() => { show(index + 1); play(true); }, wait * 1000);
  }
  const reload = change => { const next = new URLSearchParams(location.search); for (const [key, value] of Object.entries(change)) next.set(key, value); location.search = next.toString(); };
  document.addEventListener("DOMContentLoaded", async () => {@@parts@@
    // A scenario may carry its title and its note in Chinese too (title_zh, note_zh): shown on the Chinese page.
    const said = (item, key) => lang === "zh-CN" && item[key + "_zh"] || item[key];
    for (const item of DEMO.scenarios) { const option = new Option(said(item, "title"), item.id); option.selected = item.id === chosen; $("demo-scenario").add(option); }
    $("demo-note").textContent = said(scenario, "note");
    $("demo-note").hidden = !said(scenario, "note");  // (a scenario that says nothing of itself has no line)
    $("demo-lang").textContent = lang === "zh-CN" ? "English" : "中文";
    for (const label of document.querySelectorAll(".demo-l")) label.textContent = T(label.textContent);
    $("demo-about-s").textContent = T("What this page shows");
    // A page says of itself what it shows (DEMO.about, in both languages); without that, what its parts are.
    for (const [english, chinese] of DEMO.about || ABOUT) { const item = document.createElement("li"); item.textContent = lang === "zh-CN" ? chinese : english; $("demo-about").append(item); }
    const part = $("demo-about").parentNode;  // (a page that is given nothing to say of itself has no such part)
    if (part) part.hidden = !(DEMO.about || ABOUT).length;
    await ready;
    $("demo-seek").max = String(frames.length);
    $("demo-scenario").addEventListener("change", event => reload({scenario: event.target.value}));
    $("demo-lang").addEventListener("click", () => reload({lang: lang === "zh-CN" ? "en" : "zh-CN", scenario: chosen}));
    $("demo-seek").addEventListener("input", event => { play(false); show(Number(event.target.value) - 1); });
    $("demo-first").addEventListener("click", () => { play(false); show(0); });
    $("demo-prev").addEventListener("click", () => { play(false); show(index - 1); });
    $("demo-next").addEventListener("click", () => { play(false); show(index + 1); });
    $("demo-play").addEventListener("click", () => { if (!playing && index >= frames.length - 1) show(0); play(!playing); });
    $("demo-speed").addEventListener("change", () => play(playing));@@first@@
  });
})();
"""

# ------------------------------------------------------------------ the run page's own places
RUN_STYLE = """/* In a live run the selection page fills this frame; here it holds one line. */
#select-frame { height: 96px !important; min-height: 0; }
"""
RUN_ABOUT = r"""[
    ["This is the run page itself, not a mock-up: its own scripts and styles, fed the frames this file holds. Choose a run and press Play, or drag the slider.",
     "这就是 run 页面本身，不是示意图：用的是它自己的脚本和样式，喂给它的是这个文件里保存的每一帧数据。选一次运行后点播放，或拖动滑块。"],
    ["Now: what the run is doing, who is doing it, who chose it and what comes next. A job that waits says what it needs from its owner (the question itself, or what stopped it); a run that delivered says what it delivered. Under it, the milestones reached.",
     "顶部一栏：运行现在在做什么、谁在做、谁选的、接下来是什么。job 在等 owner 时，这里写明它需要什么（问题原文，或是什么让它停下）；已交付的运行在这里写明交付了什么。下面是已达到的里程碑。"],
    ["Flow: the path the run actually took. One column a stage, one row a lap: a new row starts whenever the run goes back to an earlier stage. A step is called by what it does; its tooltip holds the tool's id. Rn marks the calls the controller chose in round n (R1–5: five rounds of one call each); dashed calls wait their turn; a call that had nothing to do because the job has that part switched off is only counted. Rn · mainline marks the steps of the mainline that round n delegated to it, and a crossed-out ring a call whose condition was not met.",
     "流程：运行实际走过的路径。一列是一个阶段，一行是一圈：每回到更早的阶段就另起一行。步骤按它做的事命名，悬停提示里有工具的 id。Rn 表示 controller 在第 n 轮选择的调用（R1–5 表示连续五轮、每轮一个调用）；虚线的调用还在排队；因为 job 没有配置那一项而无事可做的调用只计数。Rn · 主线 标出第 n 轮委托给主线走的步骤，划掉的圆圈是条件没有满足的调用。"],
    ["Agents: one line says who hands work to whom right now and what it is. \"Show all agents in their layers\" draws every actor in its layer, from the owner down to whoever a tool starts, with the line work passes down between two layers; the moving line is the hand-over in flight: blue for a call, amber while the run waits for its owner. Click an actor to open its last step. Progress: what the run used of its budgets.",
     "Agents：默认用一行说明此刻谁把工作交给谁、交的是什么。点“按层级显示全部角色”会按层级画出每个角色，从 owner 一直到被工具启动的 agent，两层之间的线表示工作如何向下交接；流动的线是此刻正在进行的交接：蓝色是一次调用，琥珀色表示运行在等 owner。点击某个角色可打开它的最后一步。进度：运行用掉了多少预算。"],
    ["Stage detail and Activity: each of the six stages has a panel of its own (click a stage or a step). Below them, Activity is one line until \"Show every step\" opens it: every step in order. \"Legend\" under the flow opens at a click and says what the dots mean.",
     "阶段详情与活动：六个阶段各有一个面板（点阶段或步骤即可打开）。再往下的“活动”默认只有一行，点“显示每一步”后按先后列出每一步。流程图下方的“图例”点开后说明各种圆点的含义。"],
    ["Function graph (in the detail of stages 02, 03, 04 and 05): click stage 02 to see the scope after the selection or before it; stages 04 and 05 show every round. Each test stands under its capability with its own result and a sentence that says what it pins. In these runs four tests fail in the first round and pass after the repair.",
     "功能图（在阶段 02、03、04、05 的详情里）：点阶段 02 可以切换筛选后和筛选前的范围；阶段 04、05 显示每一轮的结果。每个测试列在所属能力下面，带有自己的结果和一句说明它锁定了什么行为的话。这几段运行里，有四个测试在第一轮失败，修复后通过。"],
    ["Nothing is drawn in advance. Stages, actors, their layers and tools are named by /api/catalog and steps come from the job's journal, so a new tool, stage or agent appears without changing the page.",
     "页面不预先画任何流程。阶段、角色及其层级、工具的名字来自 /api/catalog，步骤来自 job 的 journal，所以新增工具、阶段或 agent 不需要改页面。"]]"""
RUN_PARTS = r"""
    // The selection page is another service's: in its place, a line that says so.
    const frame = $("select-frame"), set = frame.setAttribute.bind(frame), get = frame.getAttribute.bind(frame), remove = frame.removeAttribute.bind(frame);
    frame.setAttribute = (key, value) => key === "src" ? (set("data-src", value), frame.srcdoc = "<p style='font:14px system-ui;padding:24px;color:#666'>"
      + T("The capability selection page is embedded here in a live run.") + "</p>") : set(key, value);
    frame.getAttribute = key => get(key === "src" ? "data-src" : key);
    frame.removeAttribute = key => { if (key === "src") { remove("data-src"); frame.removeAttribute("srcdoc"); } else remove(key); };"""
RUN_FIRST = """
    show(0);
    play(params.get("autoplay") !== "0");"""

RUN_LINK = 'T("This page replays a run: nothing is running, so the action does nothing.")'

# ------------------------------------------------------------------ the overview page's own places
OVERVIEW_TITLE = "nanolize overview page · replayed runs"
OVERVIEW_STYLE = """/* The overview fills the window: the player bar is a row of its own above it, and the page's rows (its sky lies
   under all three) come after it. What is long in the bar scrolls inside it (what the page shows, once opened; a
   run's note on a narrow window), so that the sky keeps its room. */
body.ov { grid-template-rows: auto [top] auto [stage] minmax(0, 1fr) [foot] auto [end]; }
body.ov .demo-bar { grid-column: 1; grid-row: 1; max-height: 60vh; overflow: auto; }
body.ov .demo-bar select { min-width: 0; max-width: 100%; }
@media (max-width: 720px) {
  body.ov .demo-bar { padding: 6px 12px; }
  body.ov .demo-note { max-height: 3.1em; overflow: auto; }
}
"""
OVERVIEW_ABOUT = [
    ["This is the overview page itself, the page a run's link opens, not a mock-up: its own scripts and styles, fed the frames this "
     "file holds. Choose a run and press Play, or drag the slider.",
     "这就是概览页面本身（打开一次运行的链接时看到的那个页面），不是示意图：用的是它自己的脚本和样式，喂给它的是这个文件里保存的每一帧数据。"
     "选一次运行后点播放，或拖动滑块。"],
    ["The sky: each capability of the repository is a star, and the small stars around it are its public classes and callables. Before "
     "a scope is chosen every star is white. Once a job exists the capabilities the selection left out are gone, and each kept one is "
     "colored by how far it is: dim while it is only selected, then greener as its tests are ready, as it is written and as its tests "
     "pass; red where a test fails, and a yellow ring where it cannot be fully verified. Point at a star for its card; \"Capability "
     "list\" shows the same as a table.",
     "星空：仓库的每个能力是一颗星，周围的小星是它对外的类和函数。选定范围之前，所有的星都是白色。作业开始后，没有保留的能力会消失，"
     "保留下来的每个能力按进度上色：只是选中时较暗，测试就绪、代码写完、测试通过后一步步变绿变亮；有测试失败的是红色，无法完整验证的带一个黄圈。"
     "鼠标指向一颗星会显示它的卡片；“能力列表”用表格显示同样的内容。"],
    ["The bar at the bottom: one percentage for the whole run and the stage it is in, and under it how many of the kept capabilities "
     "have their tests ready, are written and pass.",
     "底部的进度条：整次运行的一个百分比和当前所在的阶段，下面是保留的能力里有多少个测试就绪、已写完、已通过。"],
    ["The runs are the ones the run page's replays hold, frame for frame (run-page-demo.html: real runs; run-page-cases.html: four "
     "timelines written by hand). The note above says where the chosen run comes from, and where its plan comes from.",
     "这里的运行就是 run 页面的两个回放页里的那些，逐帧相同（run-page-demo.html：真实运行；run-page-cases.html：四条手写的时间线）。"
     "上面的说明写了当前这次运行的来源，以及它的计划从哪里来。"],
    ["The plan (what the page asks /api/plan for). A run that carries its own job's plan shows the real capabilities, the real number "
     "of names in each interface and the selection the job was submitted with; its function graph, which a trajectory gives as the "
     "kept leaves under the project, is answered with every capability of that plan under its parent and with what the selection "
     "left out. A run that carries no plan gets one made of its function graph: the capabilities and their parents are the run's, "
     "and the number of small stars around each is fixed by its name, not measured.",
     "计划（页面向 /api/plan 要的内容）。带着自己作业的计划的运行，显示的是真实的能力、每个接口里真实的名字个数，以及作业提交时的选择；"
     "轨迹文档给出的功能图只有挂在项目下面的保留叶子，这里按那份计划补成完整的：每个能力挂在它的父节点下面，没有保留的标为范围之外。"
     "没有带计划的运行，计划由它的功能图推出：能力和父子关系是这次运行的，每个能力周围小星的个数按名字固定生成，不是实测的。"],
    ["Choosing the scope: the four timelines written by hand wait for their owner's choice in their second frame. The page first "
     "shows the map it has just made, every capability as a white star in space, and after a few seconds lays it "
     "flat as a tree with a tick box on every capability (step back to frame 1 and on to frame 2 to see it again; frame 3, after "
     "the Submit, is back in space with what was kept). While the replay plays by itself it then makes the choice the recorded run "
     "submitted (it presses the preset where that choice is one, and unticks what the run left out where it is not), before it goes on; the tick boxes, the groups that open and shut, \"Core features\" and "
     "\"All features\" work as on the live page. Submit starts nothing: opened as a file the page says that the execution service "
     "is not available, and served over http the request is told that this is a replay. One of the four (its note says which) has "
     "a review that holds Submit back and has notes, to show both.",
     "选择范围：四条手写的时间线在第 2 帧等 owner 选择范围。页面先显示刚分析出来的功能图（每个能力是空间里的一颗白色的星），几秒后把它平铺成一棵树，"
     "每个能力前有一个勾选框（退回第 1 帧再到第 2 帧可以再看一遍；第 3 帧是提交之后，回到空间里，只剩保留下来的部分）。自动播放时，回放随后会替你做出录下来的那次运行提交的选择"
     "（那次选择正好是某个预设时点那个预设，否则把没有保留的能力一个个取消勾选），然后才往下走；勾选框、分组的展开和收起、“核心功能”"
     "和“全部功能”和真实页面上一样可用。提交不会启动任何东西：直接打开文件时，页面会说执行服务不可用；通过 http 打开时，请求会被告知这是回放。"
     "四条里有一条（它的说明里写了是哪条）的审阅会拦下提交并带有说明，用来展示这两样。"],
    ["This replay holds one page: \"Detailed progress\" and the other links to the detailed page lead nowhere here, and say so. "
     "Nothing is running.",
     "这个回放只包含概览这一个页面：“详细进度”和其他通往详细页面的链接在这里打不开，点了会有提示。没有任何东西在运行。"],
]
OVERVIEW_WORDS = """
  ZH["This replay holds one page, the overview: the detailed page is not in it."] = "这个回放只包含概览这一个页面，没有详细页面。";"""
OVERVIEW_PLAN = r"""
  // The plan the page asks for (/api/plan). A scenario may carry the answer of its run's own job. Without one the
  // plan is made of the run's function graph: its nodes as capabilities under their parents, and around each that
  // has no child a number of interface names that its id fixes and nothing measured.
  const carried = scenario.plan ? inflate(scenario.plan) : Promise.resolve(null);
  const hash = text => { let value = 2166136261; for (const char of String(text)) { value ^= char.charCodeAt(0); value = Math.imul(value, 16777619); } return value >>> 0; };
  const digest = text => Array.from({length: 8}, (_, part) => hash(text + ":" + part).toString(16).padStart(8, "0")).join("");
  let made = null;
  function derived() {
    if (made) return made;
    const graph = graphs.length ? graphs[graphs.length - 1].graph : {}, nodes = (graph.nodes || []).filter(node => node && node.id != null);
    const known = new Set(nodes.map(node => node.id)), parents = new Set(nodes.map(node => node.parent));
    made = {capabilities: nodes.map(node => {
      const names = parents.has(node.id) ? 0 : 3 + hash(node.id) % 10;
      return {id: node.id, label: node.label || node.id, parent: known.has(node.parent) && node.parent !== node.id ? node.parent : null,
        description: node.description || "", required: node.required === true, surface: null,
        depends_on: (node.depends_on || []).filter(id => known.has(id) && id !== node.id), files: (node.files || []).length, tokens: null,
        interface: Array.from({length: names}, (_, place) => node.id + "." + (place + 1)), interface_total: names};
    }), relations: [], manifest_sha256: digest(scenario.id), retain_percent: 50, mode: "rewrite", scope_policy: "explicit", locked: [],
      excluded: nodes.filter(node => node.in_scope === false).map(node => node.id), operation_contract_digest: digest(scenario.id + " contract"),
      truncated: graph.truncated === true};
    return made;
  }
  /* The choice the recorded run submitted, made on the page's own controls while the replay plays by itself. Where
     that choice is one of the page's presets (by the page's own rules: its chooser over the plan the review would
     answer), the preset is pressed, as an owner would; any other choice is made box by box: the capabilities the
     job's plan leaves out are unticked, one after another (a group's box takes what stands under it along, and a
     capability that a kept one needs takes no click until that one is unticked, so the boxes are gone through again
     until a whole pass unticks nothing). `going`: whether the replay still shows this frame and plays. A viewer who
     steps through the frames is left to choose for themselves. */
  async function demoScope(going, speed) {
    const base = await carried || derived(), gone = ((submission && submission.excluded) || base.excluded || []).map(String);
    const chips = Array.from(document.querySelectorAll("#select .ov-presets .ov-chip"));      // "Core features", "All features"
    if (!gone.length) { if (chips[1] && going()) chips[1].click(); return; }
    const wanted = base.capabilities.map(item => String(item.id)).filter(id => !gone.includes(id)).sort().join("\n");
    let core = null;
    try {
      const probe = window.NanolizeRunOverview.chooser({schema_version: 1, available: true, ...base, phase: "review", locked: [], excluded: [], submit_url: "/api/jobs"}, null);
      probe.preset("core");
      core = [...probe.kept()].map(String).sort().join("\n");
    } catch (error) { core = null; }
    if (core === wanted && chips[0]) { if (going()) chips[0].click(); return; }
    const boxes = Array.from(document.querySelectorAll("#rows .ov-row")).filter(row => gone.includes(row.dataset.capability)).map(row => row.querySelector("input")).filter(Boolean);
    const pause = Math.max(30, Math.min(200, 1800 / Math.max(1, boxes.length))) / speed;
    for (let pass = 0; pass < 12; pass++) {
      let moved = false;
      for (const box of boxes) {
        if (!going()) return;
        if (!box.checked || box.disabled) continue;
        box.click(); moved = true;
        await new Promise(done => setTimeout(done, pause));
      }
      if (!moved) break;
    }
  }
  /* A scenario whose plan is its review's (a run whose owner chose on the page) carries what that owner submitted
     (`choice`: the capabilities left out, and those kept as the original's code). The replay then makes that choice
     on the page too: after the boxes, the marks of the rows that were kept as the original's are clicked one after
     another. And the plan of the job is answered as the server answers it: with that selection, and those
     capabilities kept as the original's by their owner's choice. */
  const submission = scenario.choice || null;
  async function demoSelect(going, speed) {
    // Where the owner took one of the agent's ways (its scope is the one that was submitted), the replay does as
    // the owner did: it opens the agent's panel, turns the switch on and clicks that way. (Unticked box by box,
    // capabilities that need each other can leave a box that takes no click.)
    const pause = time => new Promise(done => setTimeout(done, time / speed));
    const alike = (a, b) => [...(a || [])].map(String).sort().join("\n") === [...(b || [])].map(String).sort().join("\n");
    const told = submission && scenario.advice ? ((scenario.advice[lang] || scenario.advice.en || {}).options || []) : [];
    const taken = told.findIndex(option => alike((option.selection || {}).excluded, submission.excluded));
    let made = false;
    if (taken >= 0) {
      const chip = document.querySelector("#select .ov-agent-chip");
      if (chip && !chip.disabled && chip.getAttribute("aria-pressed") !== "true") { chip.click(); await pause(600); }
      const flip = document.querySelector("#agent-panel .ov-switch-box");
      if (flip && !flip.checked && going()) { flip.click(); await pause(1000); }
      const way = document.querySelectorAll("#agent-panel .ov-way")[taken];
      if (way && going()) { way.click(); made = true; await pause(800); }
    }
    if (!made) await demoScope(going, speed);
    for (const id of ((submission && submission.carried) || []).map(String)) {
      if (!going()) return;
      const row = Array.from(document.querySelectorAll("#rows .ov-row")).find(row => row.dataset.capability === id);
      const mark = row && row.querySelector(".ov-keep");
      if (!mark || mark.hidden || mark.disabled || mark.getAttribute("aria-pressed") === "true") continue;
      mark.click();
      await new Promise(done => setTimeout(done, 500 / speed));
    }
  }
  function submitted(base) {
    if (!submission) return base;
    const held = new Set((submission.carried || []).map(String));
    return {...base, excluded: submission.excluded || base.excluded || [],
      capabilities: base.capabilities.map(item => held.has(String(item.id)) ? {...item, kept: {state: "whole", reason: "owner_choice"}} : item)};
  }
  // What a review's answer carries of what the selection page reads of its plan to hold Submit back and to show
  // its notes (`review`). Here: a reviewed plan with a check and nothing to say, unless the scenario carries the
  // reads of its own review (one written by hand does, to show the notes and a Submit that is held back). A
  // job's plan is answered as it was saved.
  const REVIEWED = {understanding: {schema_version: 2, provider: "nanolize", review_status: "owner_reviewed"}, checks: 1, scope_check: null,
    notes: [], notes_total: 0, protected_files: 0, complete: true};
  // What the server answers at the frame shown: no plan before a review is linked; the review's plan, with the
  // route a submission goes to, until a job exists; then the job's plan with the selection it was submitted with.
  async function plan() {
    const view = frames[index].view, held = await carried || derived(), base = view.job ? submitted(held) : held;
    if (!view.review || !base.capabilities.length) return {schema_version: 1, available: false};
    return {schema_version: 1, available: true, ...base, phase: view.job ? "job" : "review", project: view.project || base.project || null,
      ...(view.job ? {} : {locked: [], excluded: [], review: scenario.review || REVIEWED}), review_id: view.review.review_id || null,
      submit_url: view.job ? null : "/api/jobs"};
  }
  // A function graph rebuilt from a trajectory lists the kept leaves under the project. Where the scenario carries
  // the run's plan, the page is answered what the server answers: every capability of the plan under its parent,
  // and out of scope those the selection left out.
  const completed = new WeakMap();
  function whole(graph, real) {
    if (!real || graph.truncated !== true) return graph;
    if (!completed.has(graph)) {
      const listed = new Map((graph.nodes || []).map(node => [node.id, node])), byId = new Map(real.capabilities.map(item => [item.id, item]));
      const gone = new Set(real.excluded);
      const out = id => { for (let item = byId.get(id), steps = 0; item && steps < 64; item = byId.get(item.parent), steps++) if (gone.has(item.id)) return true; return false; };
      completed.set(graph, {...graph, nodes: real.capabilities.map(item => ({...(listed.get(item.id) || {id: item.id, label: item.label, features: []}),
        parent: item.parent, in_scope: listed.has(item.id) ? listed.get(item.id).in_scope !== false : !out(item.id)}))});
    }
    return completed.get(graph);
  }
  /* The review's agent. A replay runs none: asked for its advice, the page is answered with ways made of the plan
     by rule (the core; everything; everything with the largest capability kept as the original's), so that the
     panel can be tried: a click on one fills the tree as a live agent's way does. A scenario of a run whose owner
     asked the agent carries what it advised (`advice`: by the page's language, the service's own answer), and
     that is answered instead. A message is told that no agent answers here. */
  function advice(base) {
    const recorded = (scenario.advice || {})[lang] || (scenario.advice || {}).en || null;
    if (recorded && Array.isArray(recorded.options)) return {status: "done", language: lang, ...recorded};
    const zh = lang === "zh-CN", caps = base.capabilities || [], ids = caps.map(item => String(item.id));
    const total = caps.reduce((sum, item) => sum + (item.tokens || 0), 0);
    const share = kept => total ? Math.round(100 * caps.filter(item => kept.has(String(item.id))).reduce((sum, item) => sum + (item.tokens || 0), 0) / total) : null;
    let core = {excluded: [], kept: new Set(ids)};
    try {
      const probe = window.NanolizeRunOverview.chooser({schema_version: 1, available: true, ...base, phase: "review", locked: [], excluded: [], submit_url: "/api/jobs"}, null);
      probe.preset("core");
      core = {excluded: probe.requested().excluded, kept: new Set([...probe.kept()].map(String))};
    } catch (error) { /* a plan the page's rules refuse has the one way that keeps everything */ }
    const largest = caps.filter(item => item.files > 0 && typeof item.tokens === "number" && !(item.kept && item.kept.state === "whole")).sort((a, b) => b.tokens - a.tokens)[0];
    const way = (title, when, summary, selection, kept, held) => ({title, when, summary, selection, kept: kept.size, of: ids.length, held: held.length,
      share: share(kept), held_share: share(new Set(held))});
    return {status: "done", language: lang, options: [
      ...(core.excluded.length ? [way(zh ? "只要核心" : "Core only", zh ? "只用到这个项目的主要功能时选它。" : "Take it when you use the project's main job and nothing else.",
        zh ? "保留核心功能和它们依赖的部分，其余不保留。没有需要原样保留的代码。" : "Keeps the core capabilities with what they need and leaves the rest out. Nothing is kept as the original's.",
        {locked: [], excluded: core.excluded, carried: []}, core.kept, [])] : []),
      way(zh ? "全部功能" : "Everything", zh ? "需要完整的功能，并且都愿意重写时选它。" : "Take it when you need every capability, and all of them may be rewritten.",
        zh ? "保留并重写全部功能。" : "Keeps and rewrites every capability.", {locked: [], excluded: [], carried: []}, new Set(ids), []),
      ...(largest ? [way(zh ? "全部功能，“" + largest.label + "”原样保留" : "Everything, “" + largest.label + "” as it is",
        zh ? "需要完整的功能，但最大的一块不想让它被改动时选它。" : "Take it when you need every capability and the largest one should not be touched.",
        zh ? "保留全部功能；“" + largest.label + "”保持原样、不会被重写，其余重写。" : "Keeps every capability; “" + largest.label + "” stays the original's code and the rest is rewritten.",
        {locked: [], excluded: [], carried: [String(largest.id)]}, new Set(ids), [String(largest.id)])] : [])]};
  }"""
OVERVIEW_ROUTES = """
    if (path === "/api/plan") return answer(200, worded(await plan()));
    if (path === "/api/advice") return answer(200, init && init.method === "POST" ? advice(worded(await plan())) : {status: "none"});
    if (path === "/api/chat") return answer(200, {selection: null, view: null, reply: lang === "zh-CN"
      ? "这是一段回放，这里没有 agent 在回答。真实运行时，agent 会阅读仓库、回答问题，并按你的要求改好选择。"
      : "This page replays a run: no agent answers here. In a live run the agent reads the repository, answers, and changes the selection as you ask."});
    if (path === "/api/graph") {
      const usable = graphs.filter(item => item.frame <= index + 1).pop();
      return usable ? answer(200, worded(whole(usable.graph, await carried))) : answer(404, {});
    }"""
OVERVIEW_LINK = r"""T(/^\/detail(?![\w-])/.test(link.getAttribute("href")) ? "This replay holds one page, the overview: the detailed page is not in it."
      : "This page replays a run: nothing is running, so the action does nothing.")"""
OVERVIEW_FIRST = """
    // ?frame=N in the address opens the Nth frame and stays on it (&autoplay=1: plays on from it).
    show((Number(params.get("frame")) || 1) - 1);
    play(params.get("autoplay") === "1" || (params.get("autoplay") !== "0" && !params.has("frame")));"""

TITLE = "nanolize run page · replayed runs"
# The pages the player plays. Of each: its markup among the assets (its stylesheets and scripts are the ones the
# markup names), what it calls itself, its own styles for the bar, and what stands at the player's places.
PAGES = {
    "run": {"html": "run-dashboard.html", "title": TITLE, "style": RUN_STYLE, "places": {
        "about": RUN_ABOUT, "words": "", "plan": "", "routes": "", "link": RUN_LINK, "parts": RUN_PARTS, "first": RUN_FIRST}},
    "overview": {"html": "run-overview.html", "title": OVERVIEW_TITLE, "style": OVERVIEW_STYLE, "places": {
        "about": json.dumps(OVERVIEW_ABOUT, ensure_ascii=False), "words": OVERVIEW_WORDS, "plan": OVERVIEW_PLAN, "routes": OVERVIEW_ROUTES,
        "link": OVERVIEW_LINK, "parts": "", "first": OVERVIEW_FIRST}},
}

DATA = re.compile(r"<script>\nwindow\.NANOLIZE_DEMO = (\{.*?\});\n</script>", re.S)


def render(scenarios, catalog, title=None, about=None, page=None):
    """The page: a page's markup with its assets inlined, the runs (each with its frames, packed) and the
    player. ``page``: which page plays them, the run page (None) or "overview". ``title`` and ``about``: what the
    page calls itself, and what it says under "What this page shows" ([[English, Chinese], ...]). All three are
    kept with the page's data, so that a refresh writes the same page again."""
    kind = PAGES[page or "run"]
    source = (ASSETS / kind["html"]).read_text(encoding="utf-8")
    opening, body = re.search(r"(<body[^>]*>\n)(.*?)<script src=", source, re.S).groups()
    styles = re.findall(r'<link rel="stylesheet" href="/([\w.-]+)">', source)
    scripts = re.findall(r'<script src="/([\w.-]+)"></script>', source)
    read = lambda name: (ASSETS / name).read_text(encoding="utf-8")
    script = lambda text: "<script>\n" + text.replace("</script", "<\\/script") + "\n</script>\n"
    held = {"scenarios": scenarios, "catalog": catalog, **({"title": title} if title else {}), **({"about": about} if about is not None else {}),
            **({"page": page} if page and page != "run" else {})}
    data = "window.NANOLIZE_DEMO = " + json.dumps(held, separators=(",", ":")).replace("</", "<\\/") + ";"
    import html
    named = lambda text: text.replace(TITLE, html.escape(title or kind["title"]))
    player = re.sub(r"@@(\w+)@@", lambda place: kind["places"][place.group(1)], PLAYER)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n" + named("<title>" + TITLE + "</title>\n")
            + "<style>\n" + "".join(map(read, styles)) + STYLE + kind["style"] + "</style>\n</head>\n" + opening + named(BAR) + body
            + script(data) + script(player) + "".join(script(read(name)) for name in scripts)
            + "</body>\n</html>\n")


def refresh(path, check=False):
    """Write the built page at ``path`` again with the assets as they are now and the frames it
    holds; with ``check``, only say whether it would change."""
    path = Path(path)
    current = path.read_text(encoding="utf-8")
    held = json.loads(DATA.search(current).group(1))
    html = render(held["scenarios"], held["catalog"], held.get("title"), held.get("about"), held.get("page"))
    if html != current and not check:
        path.write_text(html, encoding="utf-8")
    return {"output": str(path), "changed": html != current, "scenarios": [item["id"] for item in held["scenarios"]]}


def opened(data):
    """What ``pack`` packed."""
    return json.loads(gzip.decompress(base64.b64decode(data)))


def carried(run, plans):
    """The name of the plan among ``plans`` ({name: an /api/plan answer}) that is the plan of the run ``run``
    (its frames and function graphs), or None. It is one of the same project that holds every capability the
    run's function graphs name under a parent: a graph rebuilt from a trajectory hangs its leaves under a
    node that stands for the project, which no plan holds."""
    project = run["frames"][0]["view"].get("project") if run["frames"] else None
    named = {node["id"] for entry in run["graphs"] for node in entry["graph"].get("nodes") or [] if node.get("parent") is not None}
    for name, plan in plans.items():
        if named and plan.get("project") == project and named <= {item["id"] for item in plan["capabilities"]}:
            return name
    return None


# What a review's /api/plan answer says of its plan for the gate and the notes before Submit (run_dashboard
# ._review_reads), for the runs that show it: {run id: (the reads, what the run's note says of them in English
# and in Chinese)}. Every other run's review is a reviewed plan with nothing to say (the player's REVIEWED).
# "parallel", written by hand: its structure block is not marked as reviewed, so Submit is held back; its scope
# check found kept files that use left-out ones, and the plan has two notes and three unmapped source files.
REVIEWS = {"parallel": ({
    "understanding": {"schema_version": 2, "provider": "nanolize", "review_status": "draft"}, "checks": 1,
    "scope_check": {
        "schema_version": 1, "operation": "scope_check", "mode": "block", "status": "checked", "index": "read",
        "without_index": {"missing": [], "reduced": []},
        "classes": {"kept_uses_removed": {"pairs": 2, "sites": 5, "guarded_pairs": 1}, "init_imports_removed_module": {"imports": 0},
                    "init_reexports_removed": {"pairs": 0}, "runs_at_import": {"imports": 0, "calls": 0, "with_registrations": 0},
                    "undeclared_dependencies": {"pairs": 1}, "interface_gaps": {"symbols": 0, "capabilities": 0},
                    "hints": {"pairs": 3, "pairs_without_fact": 1}, "unreachable_resources": {"files": 0, "named": 0, "named_by_name": 0},
                    "readiness": {"status": "not_run"}, "bind_missing": {"holds": False}},
        "blocking": ["kept_uses_removed"]},
    "notes": ["Performance claim throughput: benchmarks/bench_load.py measures loads per second.",
              "Verification is bounded evidence: passing checks do not prove full equivalence."],
    "notes_total": 2, "protected_files": 3, "complete": True},
    " Its review here is written to show two things in the frame that waits for the scope: notes beside Submit (the scope "
    "check's findings, the plan's notes, unmapped source files), and a Submit held back because the plan's structure "
    "information is not marked as reviewed.",
    "这里的审阅是为了在等待选择范围的那一帧展示两样东西而写的：提交按钮旁边的说明（范围检查的发现、计划自带的说明、没有映射的源文件），"
    "以及因为计划的结构信息没有标记为已审阅而被拦下的提交。")}


def overview(output, pages, plans=None, reviews=None):
    """Write the page that plays, on the overview page, the runs that pages of the run page hold (``pages``:
    built pages of this player), frame for frame. The overview page also asks for the run's plan. ``plans``: a
    directory of /api/plan answers saved as JSON (of a job: with the selection it was submitted with). A run
    carries the one that is its own (carried), and its note says so; for a run without one the player makes a
    plan of the run's function graph, and its note says that. ``reviews``: what a run's review says of its plan
    before Submit (REVIEWS, by the run's id); a run named there carries it, and its note says so. A run whose
    title does not name its project is given it, since runs of several pages stand in one list."""
    reviews = REVIEWS if reviews is None else reviews
    known = {}
    for path in sorted(Path(plans).glob("*.json")) if plans else []:
        answer = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(answer, dict) and answer.get("available") is True and isinstance(answer.get("capabilities"), list):
            known[path.name] = answer
    scenarios, catalog, matched = [], None, {}
    for page in pages:
        held = json.loads(DATA.search(Path(page).read_text(encoding="utf-8")).group(1))
        catalog = catalog or held["catalog"]
        for item in held["scenarios"]:
            if item["id"] in matched:
                raise ValueError("two of the pages hold a run called " + item["id"])
            run = opened(item["data"])
            name = matched[item["id"]] = carried(run, known)
            project = run["frames"][0]["view"].get("project") if run["frames"] else None
            lead = project + " · " if project and project not in item["title"] else ""
            nodes = [entry["graph"].get("nodes") or [] for entry in run["graphs"]]
            if name:
                plan, listed = known[name], len({node["id"] for found in nodes for node in found if node.get("parent") is not None})
                # Left out: what the selection names, and what stands under it.
                above, gone = {entry["id"]: entry.get("parent") for entry in plan["capabilities"]}, set(plan.get("excluded") or [])
                for _ in above:
                    gone |= {key for key, parent in above.items() if parent in gone}
                counts = (name, len(plan["capabilities"]), len(gone & set(above)), listed)
                said = (" Its plan here is the run's own (%s): %d capabilities, %d of them left out by the selection; the %d "
                        "capabilities its function graph names are all among them." % counts,
                        "这里用的计划是这次运行自己的（%s）：%d 个能力，其中 %d 个在选择时没有保留；功能图里出现的 %d 个能力都在其中。" % counts)
            else:
                count = len(nodes[-1]) if nodes else 0
                said = (" It carries no plan: the plan here is made of its function graph (%d capabilities), and the number of small "
                        "stars around a capability is not measured." % count,
                        "这次运行没有带计划：这里的计划由它的功能图推出（%d 个能力），每个能力周围小星的个数不是实测的。" % count)
            reads = reviews.get(item["id"])
            if reads:
                said = (said[0] + reads[1], said[1] + reads[2])
            scenarios.append({**item, "title": lead + item["title"], "note": item["note"].rstrip() + said[0],
                              **({"title_zh": lead + item["title_zh"]} if item.get("title_zh") else {}),
                              **({"note_zh": item["note_zh"].rstrip() + said[1]} if item.get("note_zh") else {}),
                              **({"plan": pack(known[name])} if name else {}), **({"review": reads[0]} if reads else {})})
    html = render(scenarios, catalog, page="overview")
    Path(output).write_text(html, encoding="utf-8")
    return {"output": str(output), "bytes": len(html.encode()), "scenarios": [item["id"] for item in scenarios],
            "plans": {key: name or "made of the function graph" for key, name in matched.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    refresher = commands.add_parser("refresh", help="Write a built page again with the page's assets as they are now")
    refresher.add_argument("path", nargs="?", default=str(ROOT / "docs" / "run-page-demo.html"))
    refresher.add_argument("--check", action="store_true", help="Change nothing; exit 1 when the page is out of date")
    builder = commands.add_parser("overview", help="Write the page that plays the run pages' runs on the overview page")
    builder.add_argument("pages", nargs="*", default=[str(ROOT / "docs" / name) for name in ("run-page-demo.html", "run-page-cases.html")])
    builder.add_argument("--output", default=str(ROOT / "docs" / "run-overview-demo.html"))
    builder.add_argument("--plans", default=str(ROOT / "docs" / "data"), help="A directory of /api/plan answers saved as JSON")
    args = parser.parse_args(argv)
    if args.command == "overview":
        print(json.dumps(overview(args.output, args.pages, args.plans)))
        return 0
    result = refresh(args.path, args.check)
    print(json.dumps(result))
    return 1 if args.check and result["changed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
