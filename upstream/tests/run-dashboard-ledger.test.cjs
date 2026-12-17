// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The run page's view of a controller job's run ledger (run_dashboard._ledger, tested in
   test_run_dashboard_ledger.py): candidates replace the attempt rounds, the controller's rounds list
   every call, the state head joins stages 03 and 05, and where the job is, unfinished operations and
   what waits for the owner are listed. A fixed job has no ledger and keeps its page. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const phases = ["queued", "preparing", "baseline", "refactoring", "verifying"];
const job = (status = "running") => ({job_id: "a".repeat(32), status, phase: phases[phases.length - 1], branch: "codex/nanolize-x",
  events: phases.map((phase, i) => ({phase, message: phase, time: "2026-11-10T05:00:1" + i + "+00:00"}))});
const verification = (passed, failed, scope = "full") => ({status: failed ? "regressed" : "checks_passed", scope,
  checks: {passed, failed, unverified: 0, retired: 0, total: passed + failed}});
const candidates = [
  {id: "candidate-1", current: false, selected: false, made: {by: "author", mode: "initial", restored_from: null, parts: [], workspaces: []},
    verification: verification(1, 1), delivery_checks: "passed", installation: "not_configured", accepted: false},
  {id: "candidate-2", current: false, selected: false, made: {by: "workspace", mode: "behavior_repair", restored_from: null, parts: [],
    workspaces: [{id: "workspace-0123456789ab", files: 2}]}, verification: null, delivery_checks: null, installation: null, accepted: null},
  {id: "candidate-3", current: false, selected: false, made: {by: "merge", mode: "merge", restored_from: null, workspaces: [],
    parts: [{id: "candidate-1", files: 1}, {id: "candidate-2", files: 2}]}, verification: verification(2, 0, "targeted"),
    delivery_checks: "partial", installation: null, accepted: false},
  {id: "candidate-4", current: true, selected: true, made: {by: "restore", mode: "restore", restored_from: "candidate-1", parts: [], workspaces: []},
    verification: verification(2, 0), delivery_checks: "passed", installation: "passed", accepted: true}];
const rounds = [
  {round: 1, outcome: "applied", calls: [{tool: "run_agent", status: "ok"}, {tool: "save_candidate", status: "blocked"},
    {tool: "compare_behavior", status: "skipped"}], advice: "behavior_repair", followed: true},
  {round: 2, outcome: "invalid", calls: [{tool: null, status: "invalid"}], advice: "verify", followed: null},
  {round: 3, outcome: "applied", calls: [{tool: "select_candidate", status: "ok"}, {tool: "deliver", status: "running"},
    {tool: "measure_code", status: "pending"}], advice: "deliver", followed: false}];
const head = {candidate: "candidate-4", delivered: false, selected: {id: "candidate-4", reason: "Every check passed on it"},
  contract: "contract-7", requirements_contract: "contract-5", owner_revision: "authorization-5",
  environment_revision: 2, original_environment_revision: 1};
const ledger = (extra = {}) => ({head, candidates, rounds, operations: [], questions: [], revisions: [], ...extra});
const attempts = [{n: 1, mode: "initial", exit_code: 0, duration: 30, verification: verification(1, 1)}];
const view = (progressExtra = {}, current = 4, status = "running") => {
  const value = {project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null, job: job(status),
    progress: {freeze: {}, limits: {}, attempts, counters: {}, ...progressExtra}};
  value.model = {stages: STAGES, current, terminal: false, event_stages: value.job.events.map(() => null), calls: ["initial"],
    loops: {repair: 0, optimize: 0},
    states: Array.from({length: 6}, (_, i) => i < current ? "done" : i === current ? (status === "paused" ? "paused" : "active") : "pending")};
  return value;
};
const flow = (value, index) => dashboard.stageFlow(value, dashboard.model(value), index);
const byLabel = (result, label) => result.items.find(entry => entry.label.startsWith(label));
function inChinese(run) {
  dashboard.setLocale("zh-CN");
  try { return run(); } finally { dashboard.setLocale("en"); }
}

test("a controller job's candidates replace the attempt rounds; a fixed job keeps its rounds", () => {
  for (const index of [3, 4]) {
    const result = flow(view({ledger: ledger()}), index);
    assert.equal(result.rounds, null);
    assert.deepEqual(result.candidates.map(c => c.id), ["candidate-1", "candidate-2", "candidate-3", "candidate-4"]);
    assert.deepEqual(result.chips.find(([label]) => label === "Selected candidate"), ["Selected candidate", "candidate-4 · Every check passed on it"]);
  }
  const fixed = flow(view(), 3);
  assert.deepEqual([fixed.rounds, fixed.candidates], [attempts, undefined]);
  // Before its first candidate a controller job still shows its attempt rounds (a job saved before candidates had records too).
  assert.deepEqual(flow(view({ledger: ledger({candidates: []})}), 3).rounds, attempts);
});

test("each candidate row says how it was made, what was observed on it and which one is selected", () => {
  const rows = dashboard.candidateRows(candidates);
  assert.deepEqual(rows.map(row => [row.id, row.made]), [
    ["candidate-1", "author · Initial rewrite"],
    ["candidate-2", "workspace workspace-0123456789ab (2 files) · Behavior repair"],
    ["candidate-3", "merge of candidate-1 (1 file), candidate-2 (2 files)"],
    ["candidate-4 · current · selected", "restore of candidate-1"]]);
  assert.deepEqual(rows.map(row => [row.suite, row.delivery, row.install, row.behavior, row.behaviorStatus]), [
    ["1 passed · 1 failed", "passed", "not configured", "1 failed check", "failed"],
    ["—", "—", "—", "—", "pending"],
    ["screen: 2 passed", "partial", "—", "not accepted", "failed"],
    ["2 passed", "passed", "passed", "accepted", "done"]]);
  inChinese(() => assert.deepEqual(dashboard.candidateRows([candidates[2], candidates[3]]).map(row => [row.id, row.made, row.delivery, row.behavior]), [
    ["candidate-3", "合并 candidate-1 (1 个文件), candidate-2 (2 个文件)", "未全部运行", "未通过验收"],
    ["candidate-4 · 当前 · 已选定", "恢复自 candidate-1", "通过", "已验收"]]));
});

test("a candidate whose comparison's record was too large to read says that, with no count and no verdict", () => {
  // run_dashboard._candidates: the comparison that counts for the candidate was made and not read.
  const unreadable = {reason: "too_large", bytes: 301234567};
  const row = {...candidates[3], verification: {status: null, scope: "full", checks: {}, unreadable, accepted: null}, accepted: null,
    screen: {status: null, scope: "targeted", checks: {}, unreadable: {reason: "too_large", bytes: 2048}}};
  const [shown] = dashboard.candidateRows([row]);
  assert.deepEqual([shown.suite, shown.suiteStatus, shown.behavior, shown.behaviorStatus],
    ["record too large (301,234,567 bytes) · its own screen after it: record too large (2,048 bytes)", "gap", "—", "pending"]);
  // One whose other evidence says "not accepted" names no failed check it did not read.
  assert.equal(dashboard.candidateRows([{...row, accepted: false}])[0].behavior, "not accepted");
  inChinese(() => assert.equal(dashboard.candidateRows([{...row, screen: undefined}])[0].suite, "记录过大（301,234,567 字节）"));
});

test("each controller round lists its calls with their receipts, the advice it saw and whether it took it", () => {
  assert.deepEqual(dashboard.controllerRows(rounds).map(row => [row.n, row.answer, row.calls, row.advice]), [
    [1, "answered", "run_agent, save_candidate (blocked), compare_behavior (skipped)", "Behavior repair · followed"],
    [2, "invalid answer", "? (invalid)", "Verify"],
    [3, "answered", "select_candidate, deliver (running), measure_code (pending)", "Deliver · not followed"]]);
  const unadvised = rounds.map(({advice, followed, ...rest}) => rest);  // a record that names no advice shows none
  assert.deepEqual(dashboard.controllerRows(unadvised).map(row => row.advice), [null, null, null]);
  // A stop or a pause is the policy's own advice, never an author mode.
  assert.deepEqual(dashboard.controllerRows([{...rounds[1], advice: "fail"}, {...rounds[1], advice: "pause"}])
    .map(row => row.advice), ["Stop", "Pause"]);
  inChinese(() => assert.deepEqual(dashboard.controllerRows([{...rounds[1], advice: "pause"}]).map(row => row.advice), ["暂停"]));
  inChinese(() => assert.deepEqual(dashboard.controllerRows([rounds[0], rounds[2]]).map(row => [row.answer, row.calls, row.advice]), [
    ["已回答", "run_agent, save_candidate (被阻止), compare_behavior (已跳过)", "行为修复 · 已采纳"],
    ["已回答", "select_candidate, deliver (运行中), measure_code (等待)", "交付 · 未采纳"]]));
  const verify = flow(view({ledger: ledger()}), 4);
  assert.equal(verify.controller, rounds);
  assert.equal(flow(view({ledger: ledger()}), 3).controller, undefined, "the rounds are the verify stage's");
});

test("the contract, the owner revision and both environment revisions join stages 03 and 05", () => {
  const chips = index => Object.fromEntries((flow(view({ledger: ledger()}), index).chips || []).filter(([label]) =>
    ["Contract", "Owner revision", "Environment revisions"].includes(label)));
  const expected = {"Contract": "contract-7 · requirements contract-5", "Owner revision": "authorization-5",
    "Environment revisions": "candidate 2 · original 1"};
  assert.deepEqual(chips(2), expected);
  assert.deepEqual(chips(4), expected);
  assert.deepEqual(chips(3), {});
  const initial = {...head, contract: "initial", requirements_contract: "initial", owner_revision: "initial", environment_revision: 0,
    original_environment_revision: 0};
  const result = flow(view({ledger: ledger({head: initial})}), 2);
  assert.deepEqual(result.chips.map(([label, value]) => value), ["initial", "initial", "candidate 0 · original 0"]);
  inChinese(() => assert.deepEqual(flow(view({ledger: ledger()}), 2).chips,
    [["契约", "contract-7 · 要求 contract-5"], ["owner 版本", "authorization-5"], ["环境版本", "候选 2 · 原版 1"]]));
});

test("where the job is, operations that did not end and what waits for the owner are listed", () => {
  const waits = ledger({
    operations: [{id: "op-12", tool: "run_workspace_agents", status: "running", caller: "strategy:controller", background: true},
      {id: "fix-1", tool: "compare_behavior", status: "interrupted", caller: "owner", background: false}],
    questions: [{id: "clarification-1", question: "Is a missing key an error?", waiting: true}],
    revisions: [{id: "revision_request-9", reason: "Observe the helper too", waiting: false}]});
  const here = flow(view({ledger: waits}), 4);
  assert.deepEqual(here.items.slice(-4).map(entry => [entry.label, entry.status, entry.value]), [
    ["Operation op-12: run_workspace_agents", "active", "running · background · chosen by the controller"],
    ["Operation fix-1: compare_behavior", "gap", "interrupted · called by the owner"],
    ["Question clarification-1", "paused", "Is a missing key an error?"],
    ["Revision request revision_request-9", "pending", "Observe the helper too"]]);
  assert.match(byLabel(here, "Revision request").rule, /only the owner authorizes it, with nanolize job-authorize/);
  assert.equal(byLabel(flow(view({ledger: waits}), 3), "Operation"), undefined, "only where the job is");
  const paused = flow(view({ledger: waits}, 4, "paused"), 4);
  assert.match(paused.now, /^Paused/);
  assert.equal(byLabel(paused, "Question").status, "paused");
  inChinese(() => assert.deepEqual(flow(view({ledger: waits}), 4).items.slice(-4).map(entry => [entry.label, entry.value]), [
    ["操作 op-12：run_workspace_agents", "运行中 · 后台 · 由 controller 选择"], ["操作 fix-1：compare_behavior", "已中断 · 由 owner 调用"],
    ["问题 clarification-1", "Is a missing key an error?"], ["修订请求 revision_request-9", "Observe the helper too"]]));
});

/* A minimal document for the browser part (as in run-dashboard.test.cjs). */
function fakePage(value) {
  const element = () => {
    const node = {dataset: {}, style: {}, attrs: {}, children: [], classList: {toggle() {}}, parentElement: {classList: {toggle() {}}},
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, v) => { node.attrs[key] = String(v); }, getAttribute: key => Object.hasOwn(node.attrs, key) ? node.attrs[key] : null,
      removeAttribute: key => { delete node.attrs[key]; }, addEventListener() {}};
    return node;
  };
  const elements = {}, page = {elements, view: value};
  const document = {documentElement: {lang: "en"}, getElementById: id => elements[id] ||= element(), querySelectorAll: () => [],
    createElement: element, createElementNS: element, createTextNode: text => ({text})};
  page.win = {document, location: {hash: "", pathname: "/"}, history: {replaceState() {}}, setInterval() {}, clearInterval() {}, clearTimeout() {},
    addEventListener() {}, getComputedStyle: () => ({display: "none"}), setTimeout() {}, fetch: async () => ({ok: true, json: async () => page.view})};
  page.text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(page.text).join("");
  const rows = (node, found = []) => { if (node.className === "rounds") found.push(node); (node.children || []).forEach(child => rows(child, found)); return found; };
  page.tables = () => rows(elements["detail-main"]).map(table => table.children.map(part => part.children.map(row => row.children.map(page.text))));
  return page;
}
const settle = () => new Promise(resolve => setImmediate(resolve));
const shown = async page => { const handle = dashboard.start(page.win); await settle(); handle.stop(); return page; };

test("the page renders the candidates newest first and the controller's rounds with the advice they saw", async () => {
  const page = fakePage(view({ledger: ledger()}));
  await shown(page);
  const [candidateTable, controllerTable] = page.tables();
  assert.deepEqual(candidateTable[0], [["Candidate", "Made by", "Retained checks", "Delivery checks", "Install", "Behavior"]]);
  assert.deepEqual(candidateTable[1].map(row => row[0]), ["candidate-4 · current · selected", "candidate-3", "candidate-2", "candidate-1"]);
  assert.deepEqual(controllerTable[0], [["Round", "Answer", "Calls", "Advice"]]);
  assert.deepEqual(controllerTable[1].map(row => [row[0], row[3]]), [["#3", "Deliver · not followed"], ["#2", "Verify"], ["#1", "Behavior repair · followed"]]);
  const unadvised = fakePage(view({ledger: ledger({rounds: rounds.map(({advice, followed, ...rest}) => rest)})}));
  await shown(unadvised);
  assert.deepEqual(unadvised.tables()[1][0], [["Round", "Answer", "Calls"]]);
  const fixed = fakePage(view());
  await shown(fixed);
  assert.deepEqual(fixed.tables().map(table => table[0][0]), [["Round", "Mode", "Author", "Retained checks", "Install", "Decision"]]);
  assert.doesNotMatch(fixed.text(fixed.elements["detail-main"]), /Candidates|Controller rounds|Contract/);
});

test("the controller's rounds show a tokens column once a round was metered", async () => {
  const metered = fakePage(view({ledger: ledger({rounds: [{...rounds[0], tokens: 72806, cached_input_tokens: 33920},
    {...rounds[1], tokens: null, cached_input_tokens: null}]})}));
  await shown(metered);
  const table = metered.tables()[1];
  assert.deepEqual(table[0], [["Round", "Answer", "Calls", "Tokens", "Advice"]]);
  assert.deepEqual(table[1].map(row => [row[0], row[3]]), [["#2", "—"], ["#1", "72,806 tokens · 33,920 cached input"]]);
});

test("a controller job's verification gates read the current candidate, never the fixed pipeline's decision", () => {
  // candidate-4 is the current one: accepted, with passing delivery checks and installation.
  const accepted = flow(view({ledger: ledger()}), 4);
  assert.deepEqual([byLabel(accepted, "Behavior acceptance").status, byLabel(accepted, "Behavior acceptance").value], ["done", "accepted"]);
  assert.deepEqual([byLabel(accepted, "Owner candidate checks").status, byLabel(accepted, "Fresh installation").status], ["done", "done"]);
  assert.equal(byLabel(accepted, "Next action"), undefined, "the Controller item says what was chosen");
  const failing = flow(view({ledger: ledger({candidates: [{...candidates[0], current: true}]})}), 4);
  assert.deepEqual([byLabel(failing, "Behavior acceptance").status, byLabel(failing, "Behavior acceptance").value], ["failed", "1 failed check"]);
  assert.deepEqual([byLabel(failing, "Fresh installation").status, byLabel(failing, "Fresh installation").value], ["gap", "not configured"]);
  // Nothing observed yet and nothing configured to observe: skipped, not "Waiting" for good.
  const bare = flow(view({ledger: ledger({candidates: [{...candidates[1], current: true}]}),
    limits: {candidate_checks_configured: false, installation_configured: false}}), 4);
  assert.deepEqual(["Owner candidate checks", "Fresh installation", "Behavior acceptance"].map(label => byLabel(bare, label).status),
    ["skipped", "skipped", "pending"]);
  const configured = flow(view({ledger: ledger({candidates: [{...candidates[1], current: true}]}),
    limits: {candidate_checks_configured: true, installation_configured: true}}), 4);
  assert.notEqual(byLabel(configured, "Owner candidate checks").status, "skipped", "configured and not run yet");
  // A screen of the current candidate while the job still verifies decides nothing yet.
  const screened = flow(view({ledger: ledger({candidates: [{...candidates[2], current: true}]})}), 4);
  assert.equal(byLabel(screened, "Behavior acceptance").status, "pending");
  // A repair round that was compared in full without a screen first has no screen still to come.
  const repaired = view({ledger: ledger(), attempts: [{n: 2, mode: "behavior_repair", exit_code: 0, duration: 30, verification: verification(2, 0)}]});
  assert.deepEqual([byLabel(flow(repaired, 4), "Targeted screen").status, byLabel(flow(repaired, 4), "Targeted screen").value],
    ["skipped", "the full suite ran directly"]);
  // A fixed job keeps no ledger and keeps the pipeline's gates.
  assert.ok(byLabel(flow(view(), 4), "Next action"));
});

test("a selection made on the advice words its reason code; the controller's own words stay", () => {
  const chip = result => result.chips.find(entry => entry[0] === "Selected candidate")[1];
  assert.equal(chip(flow(view({ledger: ledger()}), 4)), "candidate-4 · Every check passed on it");
  const advised = ledger({head: {...head, selected: {id: "candidate-4", reason: "no_executed_failures"}}});
  assert.equal(chip(flow(view({ledger: advised}), 4)), "candidate-4 · no executed failures");
});

test("a delivery that still runs says so in stage 06", () => {
  const delivering = view({ledger: ledger({operations: [{id: "op-41", tool: "deliver", status: "running", caller: "strategy:controller", background: false}]})}, 5);
  assert.equal(flow(delivering, 5).now, "Delivering the selected candidate.");
  const earlier = view({ledger: ledger()}, 4);
  earlier.model.states[5] = "pending";
  assert.equal(dashboard.stageFlow(earlier, {...dashboard.model(earlier), reached: Array(6).fill(true)}, 5).now, "Runs when the job finishes.");
});

/* Performance acceptance, an owner switch (limits.performance): the tables get a column for each
   candidate's comparison with the original, and a controller job's gate reads the current candidate's. */
const timed = {performance: {tolerance_percent: 20, max_repairs: 2}};
const slower = {status: "failed", criteria: 7, passed: 5, slower: 2, error: 0, timed_out: 0, inconclusive: 0, widened: 0,
  largest_slower_percent: 43, place: "slurm", by_processor_time: 0};
const slowerText = "5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · on a compute node";

test("a job with performance acceptance has a performance column in its rounds and in its candidates", async () => {
  const fixed = fakePage(view({limits: timed, attempts: [{...attempts[0], performance: slower}, {n: 2, mode: "performance_repair", exit_code: 0, duration: 30}]}));
  await shown(fixed);
  const [roundTable] = fixed.tables();
  assert.deepEqual(roundTable[0], [["Round", "Mode", "Author", "Retained checks", "Install", "Performance", "Decision"]]);
  assert.deepEqual(roundTable[1].map(row => [row[0], row[1], row[5]]), [["#2", "Performance repair", "—"], ["#1", "Initial rewrite", slowerText]]);
  const measured = candidates.map(candidate => candidate.id === "candidate-4" ? {...candidate, performance: slower} : candidate);
  const controlled = fakePage(view({limits: timed, ledger: ledger({candidates: measured})}));
  await shown(controlled);
  const [candidateTable] = controlled.tables();
  assert.deepEqual(candidateTable[0], [["Candidate", "Made by", "Retained checks", "Delivery checks", "Install", "Behavior", "Performance"]]);
  assert.deepEqual(candidateTable[1].map(row => row[6]), [slowerText, "—", "—", "—"]);
  assert.deepEqual(dashboard.candidateRows(measured).map(row => row.performanceStatus), [undefined, undefined, undefined, "gap"]);
});

test("a controller job's performance gate reads the current candidate's comparison", () => {
  const gate = result => byLabel(result, "Performance against the original");
  const measured = candidates.map(candidate => candidate.current ? {...candidate, performance: {...slower, status: "passed", passed: 7, slower: 0,
    largest_slower_percent: null}} : candidate);
  const passed = gate(flow(view({limits: timed, ledger: ledger({candidates: measured})}), 4));
  assert.deepEqual([passed.status, passed.value], ["done", "7 of 7 benchmarks within the allowed difference · on a compute node"]);
  // A current candidate without a comparison of its own keeps the gate waiting.
  assert.deepEqual([gate(flow(view({limits: timed, ledger: ledger()}), 4)).status, gate(flow(view({limits: timed, ledger: ledger()}), 4)).value], ["pending", ""]);
});

test("a controller job's gate says when the processor time decided, and a cell of its candidates table does not", async () => {
  const measured = candidates.map(candidate => candidate.current ? {...candidate, performance: {...slower, by_processor_time: 1}} : candidate);
  const value = byLabel(flow(view({limits: timed, ledger: ledger({candidates: measured})}), 4), "Performance against the original").value;
  assert.equal(value, slowerText + " · 1 judged by processor time: on that machine the seconds of equal code varied more than the tolerance, "
    + "and for those a candidate is not held to the time it waits (a sleep, a lock, the network, a child process)");
  const page = fakePage(view({limits: timed, ledger: ledger({candidates: measured})}));
  await shown(page);
  assert.deepEqual(page.tables()[0][1].map(row => row[6]), [slowerText, "—", "—", "—"]);
});

test("a job whose project declares no performance has no performance column, and its gate says the one sentence", async () => {
  // The option is on and the project declares nothing (limits.performance.not_declared): no candidate is ever
  // measured, so the tables are those of a job without the option. The gate of stage 05 says why, and waits for nothing.
  const undeclared = {performance: {...timed.performance, not_declared: true}};
  for (const progress of [{}, {ledger: ledger()}]) {
    const page = fakePage(view({...progress, limits: undeclared})), plain = fakePage(view(progress));
    await shown(page);
    await shown(plain);
    assert.deepEqual(page.tables().map(table => table[0]), plain.tables().map(table => table[0]));
    assert.doesNotMatch(JSON.stringify(page.tables()), /Performance/);
    const gate = byLabel(flow(view({...progress, limits: undeclared}), 4), "Performance against the original");
    assert.deepEqual([gate.status, gate.value], ["skipped", "the project declares no performance, so none was held"]);
    assert.equal("performance" in flow(view({...progress, limits: undeclared}), 4), false);
  }
});

test("a job without performance acceptance keeps the columns and gates it always had", async () => {
  for (const progress of [{}, {ledger: ledger()}]) {
    const page = fakePage(view(progress));
    await shown(page);
    assert.doesNotMatch(JSON.stringify(page.tables()), /Performance/);
    assert.doesNotMatch(page.text(page.elements["detail-main"]), /[Pp]erformance|benchmark/);
    assert.equal(byLabel(flow(view(progress), 4), "Performance against the original"), undefined);
  }
  assert.equal(candidates.some(candidate => "performance" in dashboard.candidateRows([candidate])[0]), false);
});
