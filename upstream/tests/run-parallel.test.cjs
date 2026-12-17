// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The run page of a job whose owner switched parallel mode on (plan P10): what run_flow.build and
   run_dashboard._ledger serve of a parallel group (one step; its facts; the call that wrote a request of
   it again; the layer of an implementation call), of the author's lane while a group runs, of the
   parallel budgets, of each group's requests, merge and versions and of the first implementation by
   layer (tested in test_parallel_run_page.py), drawn by run-flow.js and run-dashboard.js. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const ui = require("../src/nanolize/assets/run-flow.js");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const ACTORS = [["owner", "Owner", "human", "people"], ["controller", "Controller", "agent", "orchestration"],
  ["worker", "Job worker", "code", "tools"], ["author", "Author", "agent", "called"], ["verifier", "Verifier", "code", "called"]]
  .map(([id, title, kind, layer]) => ({id, title, kind, layer, does: ""}));
const TOOLS = {run_parallel_agents: ["rewrite", "author", "Run a parallel group"], run_agent: ["rewrite", "author", "Author call"],
  save_candidate: ["rewrite", "worker", "Save the candidate"], merge_candidate_parts: ["rewrite", "worker", "Merge candidate parts"],
  compare_behavior: ["verify", "verifier", "Compare with the original"],
  import_draft: ["rewrite", "worker", "Import the draft job's code"]};
const catalog = {schema_version: 1, stages: STAGES, actors: ACTORS, layers: [], host_steps: {},
  tools: Object.fromEntries(Object.entries(TOOLS).map(([id, [stage, actor, title]]) => [id, {stage, actor, title, moves: true, query: false, summary: ""}]))};
const call = (tool, extra = {}) => ({kind: "tool", tool, stage: TOOLS[tool][0], actor: TOOLS[tool][1], by: "controller", moves: true,
  status: "ok", state: "done", outcome: "done", tone: "good", round: 1, index: 0, detail: {}, ...extra});
const number = steps => steps.map((step, n) => ({...step, n}));
function inChinese(run) {
  ui.setLocale("zh-CN"); dashboard.setLocale("zh-CN");
  try { return run(); } finally { ui.setLocale("en"); dashboard.setLocale("en"); }
}
const name = ui.names(catalog);
const split = call("run_parallel_agents", {id: "op-12", outcome: "partial", tone: "warn", made: "candidate-3", detail: {group: "split",
  requests: 2, role: "implement", mode: "initial", candidate_id: "candidate-3", conflicts: 1, deleted: 1, rerun: [2],
  sessions: {started: 2, completed: 2, failed: {}}, layer: {numbers: [1], of: 2}}});
const versions = call("run_parallel_agents", {id: "op-20", round: 3, detail: {group: "speculate", requests: 2, role: "repair",
  base: "candidate-4", sessions: {started: 2, completed: 1, failed: {failed: 1}}, versions: ["candidate-6", "candidate-7"], counted: false}});
const redo = call("run_agent", {id: "op-14", round: 2, outcome: "completed", detail: {role: "implement", redoes: {group: "op-12", request: 2},
  layer: {numbers: [1], of: 2}}});

/* ------------------------------ run-flow.js ------------------------------ */
test("a parallel group is one step named by what it does with what its authors wrote, with its facts", () => {
  assert.equal(ui.stepLabel(split, name), "Run a parallel group · split · 2 authors");
  assert.equal(ui.stepLabel(versions, name), "Run a parallel group · speculate · 2 authors");
  assert.equal(ui.stepLabel({...split, detail: {}}, name), "Run a parallel group", "a group the page knows nothing of yet");
  assert.deepEqual(ui.factsText(split), ["2 sessions", "1 conflict", "rerun: request 2", "1 removed file kept", "layer 1 of 2"]);
  assert.deepEqual(ui.factsText(versions), ["2 sessions · not completed: failed 1", "from candidate-4", "versions: candidate-6, candidate-7",
    "given back: no session counted"]);
  // The call that wrote a request of the split again, which lost a path to an earlier one.
  assert.equal(ui.stepLabel(redo, name), "Author call · implement · redone");
  assert.deepEqual(ui.factsText(redo), ["redone after a conflict: request 2 of op-12", "layer 1 of 2"]);
  assert.equal(ui.layerText({numbers: [1, 2], of: 3}), "layers 1, 2 of 3");
  assert.equal(ui.layerText(null), "");
  // A merge's conflicts and the files it did not delete count the same way.
  assert.deepEqual(ui.factsText(call("merge_candidate_parts", {detail: {conflicts: 2, deleted: 1}})), ["2 conflicts", "1 removed file kept"]);
  // In the feed: what it made, its facts, who chose it; the tooltip names the same.
  const flow = {steps: number([split, redo]), focus: {}, lanes: []};
  const [line] = ui.feed(flow, catalog, "tools").filter(row => row.id === "run_parallel_agents");
  assert.deepEqual(line.notes, ["Round 1", "→ candidate-3", "2 sessions", "1 conflict", "rerun: request 2", "1 removed file kept", "layer 1 of 2"]);
  inChinese(() => {
    assert.equal(ui.stepLabel(split, name), "运行一个并行组 · 拆分 · 2 个 author");
    assert.equal(ui.stepLabel(redo, name), "调用 author · 实现 · 重做");
    assert.deepEqual(ui.factsText(redo), ["冲突后重做：op-12 的第 2 个请求", "第 1 层，共 2 层"]);
    assert.deepEqual(ui.factsText(versions).slice(1), ["基于 candidate-4", "版本：candidate-6, candidate-7", "已退还：没有会话计入"]);
  });
});

test("a lap that a parallel group opened is named by its authors' role", () => {
  const visit = steps => ui.lapReason(steps, {steps: steps.map((_, index) => index)});
  assert.equal(visit([split]), "parallel authors");
  assert.equal(visit([{...versions, detail: {...versions.detail, role: "repair"}}]), "repair");
  assert.equal(visit([{...versions, detail: {role: "optimize"}}]), "optimize");
});

test("while a group runs, the sentence and the author's lane say how many of its authors are at work at once", () => {
  const running = {...split, status: "running", state: "active", outcome: null, tone: "neutral", made: null, detail: {group: "split", requests: 5, role: "implement"}};
  const flow = sessions => ({steps: number([running]), focus: {state: "active", actor: "author", stage: "rewrite", what: "run_parallel_agents", step: 0, by: "controller"},
    lanes: [{actor: "author", state: "active", steps: 1, last: 0, ...(sessions ? {sessions} : {})}, {actor: "controller", state: "waiting", steps: 1, last: 0}]});
  const said = sessions => ui.sentence({job: {status: "running"}}, flow(sessions), catalog);
  assert.equal(said({active: 3, waiting: 1, ended: 1, total: 5}).text,
    "3 of 5 authors of a parallel group are writing at once, each in a workspace of its own; 1 not started yet");
  assert.equal(said({active: 2, waiting: 0, ended: 3, total: 5}).text, "2 of 5 authors of a parallel group are writing at once, each in a workspace of its own");
  assert.equal(said({active: 0, waiting: 0, ended: 5, total: 5}).text, "The parallel group's authors have ended: their drafts are saved and merged");
  assert.equal(ui.groupLine(flow({active: 0, waiting: 0, ended: 2, total: 2}), {group: "speculate"}), "The parallel group's authors have ended: their drafts are saved");
  // Before any author started (the group makes every workspace first), and before the page knows its sessions.
  assert.equal(said({active: 0, waiting: 5, ended: 0, total: 5}).text, "A parallel group of 5 authors is starting, each in a workspace of its own");
  assert.equal(said(null).text, "A parallel group of 5 authors is writing, each in a workspace of its own");
  assert.equal(said(null).sub, "chosen by the controller in round 1");
  const [author] = ui.lanes(flow({active: 3, waiting: 1, ended: 1, total: 5}), catalog);
  assert.deepEqual([author.stateLabel, author.now, author.sessions], ["3 of 5 working", "Run a parallel group · split · 5 authors",
    {active: 3, waiting: 1, ended: 1, total: 5}]);
  assert.equal(ui.lanes(flow({active: 0, waiting: 2, ended: 0, total: 2}), catalog)[0].stateLabel, "0 of 2 working");
  const [plain] = ui.lanes(flow(null), catalog);
  assert.deepEqual([plain.stateLabel, plain.now, plain.sessions], ["working", "Run a parallel group · split · 5 authors", null]);
  inChinese(() => {
    assert.equal(said({active: 3, waiting: 1, ended: 1, total: 5}).text, "并行组的 5 个 author 中有 3 个正在同时编写，各在自己的工作区里; 1 个还没开始");
    assert.equal(ui.lanes(flow({active: 3, waiting: 1, ended: 1, total: 5}), catalog)[0].stateLabel, "5 个中 3 个在工作");
  });
});

test("the budgets show the parallel mode's settings, the groups that ran and the job's concurrency", () => {
  const parallel = {max_agents: 4, speculation: 2, widen: true, groups: 3, speculate_groups: 1,
    concurrency: {runner_workers: 16, max_workers: 8, check_workers: 6}};
  const rows = budgets => Object.fromEntries(ui.budgets({budgets, focus: {}}, 0).map(row => [row.label, row.value]));
  assert.deepEqual(rows({parallel}), {"Parallel mode": "4 authors at once · speculate ≤ 2 · 3 groups (1 speculating)",
    "Concurrency": "8 knockouts · 6 checks · unset ones widened"},
    "the test agents' sessions are no setting the mode widens: a design gives every target its session");
  assert.deepEqual(rows({parallel: {...parallel, widen: false, groups: 1, speculate_groups: 0, concurrency: {check_workers: 2}}}),
    {"Parallel mode": "4 authors at once · speculate ≤ 2 · 1 group", "Concurrency": "2 checks"});
  assert.deepEqual(rows({parallel: {...parallel, groups: 0, speculate_groups: 0, concurrency: {}}}), {"Parallel mode": "4 authors at once · speculate ≤ 2 · 0 groups"});
  assert.deepEqual(rows({}), {}, "a job without the mode shows nothing of it");
  // The mode off: a controller job still writes a first implementation of several scopes layer by layer.
  assert.deepEqual(rows({layers: {max_agents: 4, groups: 2}}), {"First implementation by layers": "4 authors at once · 2 groups"});
  assert.deepEqual(rows({layers: {groups: 1}}), {"First implementation by layers": "1 group"});
  inChinese(() => assert.deepEqual(rows({parallel}), {"并行模式": "同时最多 4 个 author · 投机最多 2 个版本 · 3 个并行组 (其中 1 个投机)",
    "并发数": "8 路敲除 · 6 项检查 · 未设置的已加宽"}));
});

/* A minimal document: enough for mount() to render into, and to find what it rendered (as in run-flow.test.cjs). */
function flowPage() {
  const element = tag => {
    const node = {tag, dataset: {}, style: {setProperty(key, value) { node.style[key] = value; }}, attrs: {}, children: [], className: "",
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); }, getAttribute: key => node.attrs[key] ?? null, addEventListener() {}};
    Object.defineProperty(node, "firstChild", {get: () => node.children[0]});
    Object.defineProperty(node, "lastChild", {get: () => node.children[node.children.length - 1]});
    return node;
  };
  const nodes = {}, store = {};
  const document = {documentElement: {lang: "en"}, getElementById: id => nodes[id] ||= element("div"), createElement: element,
    createElementNS: (_, tag) => element(tag), createTextNode: text => ({text})};
  const win = {document, localStorage: {getItem: key => store[key] ?? null, setItem: (key, value) => { store[key] = value; }}};
  const all = node => [node, ...(node.children || []).flatMap(all)];
  return {win, nodes, store, all};
}

test("the author's lane draws a mark for each session of the group that runs, in both views of the agents", () => {
  const running = {...split, status: "running", state: "active", outcome: null, tone: "neutral", made: null};
  const flow = {schema_version: 1, steps: number([running]), visits: [{stage: "rewrite", lap: 0, steps: [0], state: "active"}], stages: [],
    focus: {state: "active", actor: "author", stage: "rewrite", what: "run_parallel_agents", step: 0, by: "controller"},
    lanes: [{actor: "author", state: "active", steps: 1, last: 0, sessions: {active: 2, waiting: 1, ended: 1, total: 4}}],
    path: {direction: "down", actors: ["controller", "worker", "author"]}, milestones: [], budgets: {}};
  for (const open of [false, true]) {
    const page = flowPage();
    if (open) page.store["nanolize.run.layers"] = "open";
    ui.mount(page.win).render({job: {status: "running"}, flow}, catalog);
    const marks = page.all(page.nodes.agents).filter(node => node.className === "agent-sessions");
    assert.equal(marks.length, 1, open ? "the layers" : "the chain");
    assert.deepEqual(marks[0].children.map(node => node.className), ["sess-active", "sess-active", "sess-waiting", "sess-ended"]);
    assert.equal(marks[0].attrs["aria-hidden"], "true");
    assert.ok(!page.all(page.nodes.agents).some(node => node.text === "null"), "nothing appended that is not a node");
  }
});

/* ------------------------------ run-dashboard.js ------------------------------ */
const verification = (passed, failed) => ({status: failed ? "regressed" : "checks_passed", scope: "full",
  checks: {passed, failed, unverified: 0, retired: 0, total: passed + failed}});
const row = (request, extra = {}) => ({request, scope: "scope-" + request, role: "implement", workspace_id: "workspace-00000000000" + request,
  state: "ended", status: "completed", exit_code: 0, changes: {added: 1, modified: 0, removed: 0}, candidate_id: "candidate-" + request,
  not_saved: false, start: 0.5, seconds: 40, ...extra});
const splitGroup = {id: "op-12", round: 2, follow: false, by: "controller", kind: "split", role: "implement", mode: "initial", base: null,
  status: "ok", outcome: "partial", counted: true, width: 2, at: "2026-11-17T06:00:00+00:00", seconds: 60, layer: {numbers: [1], of: 2},
  requests: [row(1), row(2, {start: 1, seconds: 59, changes: {added: 2, modified: 1, removed: 1}})],
  merge: {candidate_id: "candidate-3", conflicts: [{path: "pkg/util.py", kept: 1, dropped: [2]}], deleted: [{path: "old.py", requests: [2]}],
    rerun: [2], redone: [{request: 2, by: "op-14", tool: "run_agent", as: null, status: "ok", outcome: "completed"}]}};
const speculateGroup = {id: "op-20", round: 4, follow: true, by: "controller", kind: "speculate", role: "repair", mode: "behavior_repair",
  base: "candidate-4", status: "ok", outcome: "partial", counted: true, width: 2, seconds: 30,
  requests: [row(1, {role: "repair", candidate_id: "candidate-6", start: 0, seconds: 20}),
    row(2, {role: "repair", status: "failed", exit_code: 7, candidate_id: null, not_saved: true, changes: {added: 0, modified: 0, removed: 0}, start: 0, seconds: 10})],
  versions: [{candidate_id: "candidate-6", request: 1, compared: {...verification(5, 1), on: "candidate-8"}, kept: false},
    {candidate_id: "candidate-7", request: null, compared: null, kept: false}]};

test("a split group shows a row for each request and what its merge did to it", () => {
  const shown = dashboard.groupRows(splitGroup);
  assert.equal(shown.title, "Parallel group op-12 · split · Initial rewrite · round 2");
  assert.equal(shown.summary, "merged into candidate-3 · layer 1 of 2 · partly: a request failed, saved nothing or lost a path");
  assert.deepEqual([shown.status, shown.merged, shown.speculating, shown.notes], ["gap", true, false, []]);
  assert.deepEqual(shown.rows.map(item => [item.request, item.scope, item.role, item.status, item.tone, item.candidate, item.changes, item.what]), [
    [1, "scope-1", "implement", "completed", "done", "candidate-1", "1 added", "kept pkg/util.py"],
    [2, "scope-2", "implement", "completed", "done", "candidate-2", "2 added, 1 changed, 1 removed",
      "lost pkg/util.py to request 1 · removed old.py, which the merge kept · redone after a conflict by op-14 (completed)"]]);
  // Each session on the group's own time line: the two overlap, so they ran at the same time.
  assert.deepEqual(shown.rows.map(item => item.session), [{text: "0:01–0:41", left: 1, width: 67}, {text: "0:01–1:00", left: 2, width: 98}]);
  // A rerun not written again yet says so; a merge the tool refused says why; more paths than shown are counted.
  const waiting = dashboard.groupRows({...splitGroup, merge: {...splitGroup.merge, redone: [], conflicts_total: 3, deleted_total: 1}});
  assert.match(waiting.rows[1].what, /to be written again$/);
  assert.deepEqual(waiting.notes, ["2 more conflicts"]);
  const refused = dashboard.groupRows({...splitGroup, outcome: "no_candidate", merge: {candidate_id: null, conflicts: [], deleted: [], rerun: [], redone: [],
    blocked: "No request changed a file of candidate-1"}});
  assert.deepEqual([refused.summary, refused.status], ["no candidate: No request changed a file of candidate-1 · layer 1 of 2 · no candidate made", "failed"]);
  inChinese(() => {
    const zh = dashboard.groupRows(splitGroup);
    assert.equal(zh.title, "并行组 op-12 · 拆分 · 初次重写 · 第 2 轮");
    assert.equal(zh.rows[1].what, "pkg/util.py 让给了请求 1 · 删除了 old.py，合并时仍保留 · 冲突后由 op-14 重做（已完成）");
    assert.equal(zh.rows[1].changes, "新增 2 个, 修改 1 个, 删除 1 个");
  });
});

test("a speculating group shows its versions, how each compared and the one the job kept", () => {
  const shown = dashboard.groupRows(speculateGroup);
  assert.equal(shown.title, "Parallel group op-20 · speculate · Behavior repair · round 4 · mainline");
  assert.equal(shown.summary, "2 versions · none kept · from candidate-4 · partly: a request failed, saved nothing or lost a path");
  assert.deepEqual(shown.rows.map(item => [item.role, item.status, item.tone, item.candidate, item.changes, item.what]), [
    ["repair", "completed", "done", "candidate-6", "1 added", "compared on candidate-8: 5 passed · 1 failed"],
    ["repair", "failed · exit 7", "failed", "not saved", "no change", ""]]);
  const kept = dashboard.groupRows({...speculateGroup, versions: [{...speculateGroup.versions[0], kept: true}, speculateGroup.versions[1]]});
  assert.equal(kept.summary.split(" · ").slice(0, 2).join(" · "), "2 versions · kept candidate-6");
  assert.equal(kept.rows[0].what, "compared on candidate-8: 5 passed · 1 failed · kept");
  const fresh = dashboard.groupRows({...speculateGroup, versions: speculateGroup.versions.map(item => ({...item, compared: null}))});
  assert.match(fresh.summary, /^2 versions · not compared yet/);
  assert.equal(fresh.rows[0].what, "not compared yet");
  const given = dashboard.groupRows({...speculateGroup, counted: false, outcome: "done"});
  assert.match(given.summary, /given back: no session counted · every request done$/);
  inChinese(() => assert.equal(dashboard.groupRows({...speculateGroup, versions: [{...speculateGroup.versions[0], kept: true}]}).summary,
    "1 个版本 · 保留了 candidate-6 · 基于 candidate-4 · 部分完成：有请求失败、没有保存或丢了路径"));
});

test("a group that runs says how many authors run at a time, which write and which have not started", () => {
  const running = {...splitGroup, status: "running", outcome: "running", merge: undefined, requests: [
    row(1, {state: "ended"}), row(2, {state: "running", status: null, candidate_id: null, changes: null, start: undefined, seconds: undefined}),
    row(3, {state: "waiting", status: null, candidate_id: null, changes: null, start: undefined, seconds: undefined})]};
  const shown = dashboard.groupRows(running);
  assert.deepEqual([shown.status, shown.summary], ["active", "2 at a time · layer 1 of 2"]);
  assert.deepEqual(shown.rows.map(item => [item.status, item.tone, item.candidate, item.changes, item.session && item.session.text]), [
    ["completed", "done", "candidate-1", "1 added", "0:01–0:41"], ["writing", "active", "—", "—", null], ["not started yet", "pending", "—", "—", null]]);
  // A session that never returned in a group that stopped, a rejected request and one stopped at the time limit.
  const stopped = dashboard.groupRows({...splitGroup, status: "interrupted", outcome: "interrupted", merge: undefined, requests: [
    row(1, {state: "unknown", status: null}), row(2, {status: "rejected", reason: "workspace_inputs_changed"}),
    row(3, {status: "failed", exit_code: 124, time_limited: true})]});
  assert.equal(stopped.status, "failed");
  assert.deepEqual(stopped.rows.map(item => item.status), ["did not return", "rejected · workspace inputs changed",
    "failed · exit 124 · stopped at the time limit"]);
  // A session's times are whole seconds, which roll over into the next minute.
  const long = dashboard.groupRows({...splitGroup, requests: [row(1, {start: 59.6, seconds: 60})]});
  assert.equal(long.rows[0].session.text, "1:00–2:00");
});

const view = (progress = {}, current = 3) => {
  const value = {project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null,
    job: {job_id: "a".repeat(32), status: "running", phase: "controller", events: [{phase: "controller", message: "Round 4", time: "2026-11-17T06:00:00+00:00"}]},
    progress: {freeze: {}, limits: {}, attempts: [], counters: {}, ...progress}};
  value.model = {stages: STAGES, current, terminal: false, event_stages: value.job.events.map(() => null), calls: [], loops: {repair: 0, optimize: 0},
    states: Array.from({length: 6}, (_, i) => i < current ? "done" : i === current ? "active" : "pending")};
  return value;
};
const stage = (value, index) => dashboard.stageFlow(value, dashboard.model(value), index);
const head = {candidate: "candidate-3", delivered: false, selected: null, contract: "initial", requirements_contract: "initial",
  owner_revision: "initial", environment_revision: 0, original_environment_revision: 0};
const candidates = [
  {id: "candidate-1", current: false, selected: false, made: {by: "workspace", mode: "initial", parts: [], workspaces: [{id: "workspace-000000000001", files: 1}],
    group: {id: "op-12", kind: "split", request: 1}}, verification: null, delivery_checks: null, installation: null, accepted: null},
  {id: "candidate-3", current: true, selected: false, made: {by: "merge", mode: "initial", parts: [{id: "candidate-1", files: 1, since: "candidate-0"},
    {id: "candidate-2", files: 2, since: "candidate-0"}], workspaces: [], group: {id: "op-12", kind: "split"}},
    verification: verification(6, 0), delivery_checks: null, installation: null, accepted: true}];
const layers = [{number: 1, scopes: ["scope-1", "scope-2"], state: "done", calls: [{id: "op-12", tool: "run_parallel_agents", status: "ok", outcome: "partial"},
  {id: "op-14", tool: "run_agent", status: "ok", outcome: "completed"}]}, {number: 2, scopes: ["scope-3"], state: "pending", calls: []}];
const ledger = (extra = {}) => ({head, candidates, rounds: [], operations: [], questions: [], revisions: [], flagged_checks: [], held: [], ...extra});

test("a candidate a parallel group made names the group, its request or its merge of what the requests changed", () => {
  dashboard.useCatalog(catalog);
  try {
    const rows = dashboard.candidateRows(candidates);
    assert.deepEqual(rows.map(item => item.made), ["request 1 of parallel group op-12 (split) · Initial rewrite",
      "merge of parallel group op-12: candidate-1 (1 file), candidate-2 (2 files) · changed since candidate-0"]);
    // A merge of the controller's own whose parts name their files by changed_since says so too; one by paths reads as before.
    assert.equal(dashboard.candidateRows([{...candidates[1], made: {...candidates[1].made, group: undefined}}])[0].made,
      "merge of candidate-1 (1 file), candidate-2 (2 files) · changed since candidate-0");
    assert.equal(dashboard.candidateRows([{...candidates[1], made: {by: "merge", parts: [{id: "candidate-1", files: 1}]}}])[0].made,
      "merge of candidate-1 (1 file)");
    inChinese(() => assert.equal(dashboard.candidateRows(candidates)[0].made, "并行组 op-12（拆分）的第 1 个请求 · 初次重写"));
  } finally { dashboard.useCatalog(null); }
});

test("stage 04 shows the first implementation by layer and every parallel group; other stages and jobs do not", () => {
  dashboard.useCatalog(catalog);
  try {
    const out = stage(view({ledger: ledger({groups: [splitGroup, speculateGroup], layers})}), 3);
    const layered = out.items.find(entry => entry.label === "First implementation by layer");
    assert.deepEqual([layered.status, layered.value], ["gap", "2 layers · 3 scopes"]);
    assert.deepEqual(layered.criteria, [
      {status: "done", label: "Layer 1: scope-1, scope-2 · Run a parallel group op-12 (partly done), Author call op-14 (completed)"},
      {status: "pending", label: "Layer 2: scope-3 · not written yet"}]);
    assert.match(layered.rule, /build on none of each other/);
    assert.deepEqual(out.groups, [splitGroup, speculateGroup]);
    // A job in parallel mode that does not keep the layers writes its scopes at once, in one group or two (the
    // ledger's first_in_groups). Its rows are the same; the heading and the rule no longer say that it writes by
    // layer, which it did before this mode wrote in groups and which the page went on saying of every job.
    const grouped = stage(view({ledger: ledger({groups: [splitGroup], layers, first_in_groups: true})}), 3).items;
    const listed = grouped.find(entry => entry.label === "First implementation, its scopes in their layers");
    assert.ok(!grouped.some(entry => entry.label === "First implementation by layer"));
    assert.deepEqual([listed.status, listed.value, listed.criteria], [layered.status, layered.value, layered.criteria]);
    assert.match(listed.rule, /^The layers say which scopes build on which\. In parallel mode they are not written layer by layer: /);
    assert.doesNotMatch(listed.rule, /A scope comes after/);
    // Only that word of the record changes it: a job without it, or with anything else there, reads as before.
    for (const other of [{}, {first_in_groups: false}, {first_in_groups: "yes"}])
      assert.ok(stage(view({ledger: ledger({layers, ...other})}), 3).items.some(entry => entry.label === "First implementation by layer"));
    inChinese(() => {
      const item = stage(view({ledger: ledger({layers, first_in_groups: true})}), 3).items.find(entry => entry.label === "首次实现（各范围按所在的层列出）");
      assert.equal(item.criteria[1].label, "第 2 层：scope-3 · 还没有写");
      assert.equal(item.rule, "各层表示哪些范围依赖哪些范围。并行模式下并不按层编写：author 同时编写各个范围，controller 没有选择别的次序时分成一组或两组，"
        + "每个 author 都借到它的范围所依赖部分的原版源码");
    });
    const done = stage(view({ledger: ledger({layers: layers.map(item => ({...item, state: "done"}))})}), 3);
    assert.equal(done.items.find(entry => entry.label === "First implementation by layer").status, "done");
    // The main job of a pair that took its draft job's first implementation: the import is the call that wrote
    // every layer (run_dashboard._layers reads its line). Before, such layers stayed "not written yet".
    const imported = [{id: "op-5", tool: "import_draft", status: "ok", outcome: "imported"}];
    const took = stage(view({ledger: ledger({layers: layers.map(item => ({...item, state: "done", calls: imported}))})}), 3)
      .items.find(entry => entry.label === "First implementation by layer");
    assert.deepEqual([took.status, took.criteria.map(row => row.label)], ["done", [
      "Layer 1: scope-1, scope-2 · Import the draft job's code op-5 (imported)",
      "Layer 2: scope-3 · Import the draft job's code op-5 (imported)"]]);
    for (const index of [4, 5]) {
      const other = stage(view({ledger: ledger({groups: [splitGroup], layers})}, index), index);
      assert.equal(other.groups, undefined);
      assert.ok(!other.items.some(entry => entry.label === "First implementation by layer"));
    }
    const plain = stage(view({ledger: ledger()}), 3);
    assert.deepEqual([plain.groups, plain.items.some(entry => entry.label === "First implementation by layer")], [undefined, false]);
    assert.notEqual(out.now, undefined);
    assert.doesNotMatch(out.now, /Parallel group/, "no group runs: the stage says what it said");
    // While a group runs, the stage says what its authors are doing.
    const running = {...splitGroup, status: "running", outcome: "running", merge: undefined,
      requests: [row(1, {state: "ended"}), row(2, {state: "running"}), row(3, {state: "running"}), row(4, {state: "waiting"})]};
    assert.equal(stage(view({ledger: ledger({groups: [speculateGroup, running]})}), 3).now,
      "Parallel group op-12 (split) · 2 writing · 1 not started yet · 1 ended");
    assert.equal(stage(view({ledger: ledger({groups: [{...running, requests: [row(1, {state: "waiting"}), row(2, {state: "waiting"})]}]})}), 3).now,
      "Parallel group op-12 (split) · 0 writing · 2 not started yet");
    inChinese(() => {
      assert.deepEqual(stage(view({ledger: ledger({layers})}), 3).items.find(entry => entry.label === "按层的首次实现").criteria.map(line => line.label),
        ["第 1 层：scope-1, scope-2 · Run a parallel group op-12 (部分完成), Author call op-14 (已完成)", "第 2 层：scope-3 · 还没有写"]);
      assert.equal(stage(view({ledger: ledger({groups: [running]})}), 3).now, "并行组 op-12（拆分） · 2 个在编写 · 1 个还没开始 · 1 个已结束");
    });
  } finally { dashboard.useCatalog(null); }
});

/* A minimal document for the dashboard's browser part (as in run-flexible.test.cjs). */
function dashboardPage(value) {
  const element = () => {
    const node = {dataset: {}, style: {}, attrs: {}, children: [], classList: {toggle() {}}, parentElement: {classList: {toggle() {}}},
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, v) => { node.attrs[key] = String(v); }, getAttribute: key => Object.hasOwn(node.attrs, key) ? node.attrs[key] : null,
      removeAttribute: key => { delete node.attrs[key]; },
      addEventListener: (type, listener) => { node.listeners = {...node.listeners, [type]: listener}; }};
    return node;
  };
  const elements = {}, page = {elements, view: value};
  const document = {documentElement: {lang: "en"}, getElementById: id => elements[id] ||= element(), querySelectorAll: () => [],
    createElement: element, createElementNS: element, createTextNode: text => ({text})};
  page.win = {document, location: {hash: "", pathname: "/"}, history: {replaceState() {}}, setInterval() {}, clearInterval() {}, clearTimeout() {},
    addEventListener() {}, getComputedStyle: () => ({display: "none"}), setTimeout() {}, fetch: async () => ({ok: true, json: async () => page.view})};
  page.text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(page.text).join("");
  page.all = node => [node, ...(node.children || []).flatMap(page.all)];
  return page;
}

test("the rewrite stage renders each group, newest first, with a row for each request and its session on the group's time line", async () => {
  const page = dashboardPage(view({ledger: ledger({groups: [splitGroup, speculateGroup], layers})}));
  const handle = dashboard.start(page.win);
  await new Promise(resolve => setImmediate(resolve));
  handle.stop();
  const detail = page.elements["detail-main"], nodes = page.all(detail);
  const headings = nodes.filter(node => node.className === "group-h").map(page.text);
  assert.deepEqual(headings.map(text => text.split(" · ").slice(0, 2).join(" · ")), ["Parallel group op-20 · speculate", "Parallel group op-12 · split"]);
  const tables = nodes.filter(node => /^rounds\b/.test(node.className || ""));
  assert.deepEqual(tables.map(node => node.className), ["rounds requests", "rounds requests", "rounds"], "one table a group, and the candidates'");
  assert.match(page.text(tables[0]), /^RequestScopeRoleStatusCandidateChangesComparisonSession/);
  assert.match(page.text(tables[1]), /^RequestScopeRoleStatusCandidateChangesMergeSession#1scope-1implementcompletedcandidate-11 addedkept pkg\/util\.py/);
  const bars = nodes.filter(node => node.className === "sess-bar");
  assert.deepEqual(bars.map(bar => [bar.style.left, bar.style.width]), [["0%", "100%"], ["0%", "50%"], ["1%", "67%"], ["2%", "98%"]]);
  assert.ok(!nodes.some(node => node.text === "null" || node.text === "undefined"));
  assert.match(page.text(detail), /First implementation by layer/);
});

test("the tables of a stage's detail are closed as the page opens, and one the viewer opened stays open", async () => {
  /* Before, every table stood open under the stage's items: with several groups and candidates, what says where
     the stage is and the function graph were screens apart. */
  const page = dashboardPage(view({ledger: ledger({groups: [splitGroup, speculateGroup], layers})}));
  const handle = dashboard.start(page.win);
  await new Promise(resolve => setImmediate(resolve));
  const every = () => page.all(page.elements["detail-main"]).filter(node => node.className === "fold");
  const titles = () => every().map(node => page.text(node.children[0]));
  assert.deepEqual(every().map(node => node.open), [false, false, false, false]);
  // Above the tables, two more things are one line each until opened: the stage's items that are settled (done or
  // skipped: nothing to act on), and the records' own values. What is open, running or failed stands by itself.
  assert.match(titles()[0], /^\d+ done( · \d+ skipped)?$/);
  assert.match(titles()[1], /^Recorded values · \d+$/);
  const folds = () => every().slice(2);
  assert.equal(page.text(folds()[0].children[0]), "Parallel groups · 2");
  assert.match(page.text(folds()[1].children[0]), /^Candidates · \d+$/);
  // The page is drawn again with every answer: a table the viewer opened is open in the next drawing too, until closed.
  const toggle = (node, open) => { node.open = open; node.listeners.toggle(); };
  toggle(folds()[0], true);
  await handle.refresh();
  assert.deepEqual(folds().map(node => node.open), [true, false]);
  toggle(folds()[0], false);
  await handle.refresh();
  assert.deepEqual(folds().map(node => node.open), [false, false]);
  handle.stop();
});

/* A step that no agent chose is the mainline's in a controller job and the fixed order's in a fixed job. The flow
   said so (run-flow.js: policyWord), while the stage's detail called both "the fixed order's step": the page of a
   controller job had two words for one thing. The detail decides as the flow does, by the view's flow.strategy. */
test("the stage's detail names a step that no agent chose as the flow does: the mainline's in a controller job, the fixed order's in a fixed job", async () => {
  // What no round chose: a parallel group, an operation that started and has not ended, a delivery that was held back.
  const unchosen = {...splitGroup, round: null, follow: false, by: "policy"};
  const started = {id: "op-30", tool: "compare_behavior", status: "running", caller: "strategy:fixed", background: false};
  const heldBack = {id: "op-40", round: null, caller: "strategy:fixed", require: "succeeded", status: "completed_with_gaps", gaps: []};
  const job = (strategy, current) => ({...view({ledger: ledger({groups: [unchosen], operations: [started], held: [heldBack]})}, current),
    ...(strategy ? {flow: {strategy}} : {})});
  // The detail's three places, each by the part of its line that says who took the step.
  const detail = strategy => {
    const items = stage(job(strategy, 5), 5).items;
    return [dashboard.groupRows(unchosen, strategy).title.split(" · ").pop(),
      items.find(entry => entry.label.includes("op-30")).value.split(" · ").pop(),
      items.find(entry => (entry.value || "").includes("op-40")).value.split(" · ")[1]];
  };
  // What the flow says of such a step in the line under the run's sentence.
  const running = call("compare_behavior", {by: "policy", round: null, index: null, status: "running", state: "active", outcome: null, tone: "neutral"});
  const flowSays = strategy => ui.sentence({job: {status: "running"}}, {strategy, steps: number([running]),
    focus: {state: "active", actor: "verifier", stage: "verify", what: "compare_behavior", step: 0, by: "policy"}}, catalog).sub;
  const both = strategy => { const said = flowSays(strategy); assert.deepEqual(detail(strategy), [said, said, said], String(strategy)); return said; };
  dashboard.useCatalog(catalog);
  try {
    assert.deepEqual(["controller", "fixed", undefined].map(both), ["the mainline's step", "the fixed order's step", "the fixed order's step"]);
    inChinese(() => assert.deepEqual(["controller", "fixed", undefined].map(both), ["主线给出的步骤", "固定顺序给出的步骤", "固定顺序给出的步骤"]));
    // What a round chose or delegated, and what the owner called, reads as it did in either job.
    for (const strategy of ["controller", "fixed"]) {
      assert.match(dashboard.groupRows(splitGroup, strategy).title, / · round 2$/);
      assert.match(dashboard.groupRows(speculateGroup, strategy).title, / · round 4 · mainline$/);
      assert.match(dashboard.groupRows({...unchosen, by: "owner"}, strategy).title, / · called by the owner$/);
    }
    // The page draws the group's heading with the strategy of the view it draws.
    const headings = async (strategy, lang = "en") => {
      const page = dashboardPage(job(strategy, 3));
      page.win.document.documentElement.lang = lang;
      const handle = dashboard.start(page.win);
      await new Promise(resolve => setImmediate(resolve));
      handle.stop();
      return page.all(page.elements["detail-main"]).filter(node => node.className === "group-h").map(node => page.text(node.children[1].children[0]));
    };
    try {
      assert.deepEqual(await headings("controller"), ["Parallel group op-12 · split · Initial rewrite · the mainline's step"]);
      assert.deepEqual(await headings("fixed"), ["Parallel group op-12 · split · Initial rewrite · the fixed order's step"]);
      assert.deepEqual(await headings("controller", "zh-CN"), ["并行组 op-12 · 拆分 · 初次重写 · 主线给出的步骤"]);
    } finally { dashboard.setLocale("en"); }
  } finally { dashboard.useCatalog(null); }
});
