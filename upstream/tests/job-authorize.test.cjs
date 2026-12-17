// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* A controller job paused until its owner authorizes a revision request (execution.py, _pause reason
   "awaiting_authorization"): both pages say what it waits for and how the owner grants it. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path");
const execution = require("../src/nanolize/assets/execution.js");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const WAITING = {reason: "awaiting_authorization", awaiting: ["revision_request-7"]};
const SENTENCE = "Paused: the controller waits for the owner to authorize revision_request-7 (nanolize job-authorize). "
  + "Resume the job after authorizing.";
const job = {job_id: "a".repeat(32), status: "paused", phase: "paused", events: [], pause: WAITING,
  resume_available: false, actions: ["cancel"]};

test("the selection page says which revision request a paused job waits to have authorized", () => {
  const lines = execution.progressLines(job);
  assert.deepEqual(lines.find(line => line.className === "execution-paused"), {className: "execution-paused", text: SENTENCE});
  assert.deepEqual(Object.keys(execution.pauseReasons).sort(), ["awaiting_authorization", "awaiting_clarification", "budget_exhausted",
    "check_executor_unavailable", "checks_unrunnable", "controller_unavailable", "original_changed", "owner_hold",
    "runner_trial_failed", "scope_failures", "token_budget_exhausted"]);
});

test("a job that waits for its owner's word on its scope baseline says what holds and what a resume does, on both pages", () => {
  // Before: "Paused: the job waits for its owner." on both pages (the reason came with the scope baseline).
  const paused = {...job, pause: {reason: "scope_failures", awaiting: []}, resume_available: true, actions: ["cancel", "resume"]};
  const sentence = execution.progressLines(paused).find(line => line.className === "execution-paused").text;
  assert.match(sentence, /^Paused in its freeze: one run of the scope baseline found more than a job goes on with by itself\. /);
  // What a finding is, as the freeze counts it since a check must fail in the tree twice and pass on the unchanged
  // original (job_tools.freeze._scope_run_in): a check in either kind of tree, never a kept file.
  assert.match(sentence, /\. Each finding is a check of a kept capability that the run newly shows failing on the original once what the selection removes is taken out, twice and the same way, and passing on the original unchanged; such a check is a finding also where the baseline's tree attributes no check\. /);
  assert.doesNotMatch(sentence, /a kept file that still imports removed code/);
  assert.match(sentence, /Either cancel it and start a job with a corrected selection .*, or resume it: it goes on with what it found\. /);
  assert.match(sentence, /is never sent to an author, and a delivery carries it as a gap; .* no check is attributed to the scope and each stays its author's to make pass\. /);
  assert.match(sentence, /The job's events say how many findings and for which capabilities; its scope-baseline\.json names the checks with what each misses, the places in kept code that use a removed name, and the kept files that cannot be imported\.$/);
  assert.equal(dashboard.pauseText(paused), sentence, "the run page says the same sentence");
  dashboard.setLocale("zh-CN");
  try {
    const zh = dashboard.pauseText(paused);
    assert.match(zh, /^已在冻结阶段暂停：范围基线的一次运行发现的问题，超过了作业自己继续往下跑的上限。/);
    assert.match(zh, /。每一项问题是保留能力的一项检查：这次运行新发现它在去掉被排除部分的原版上失败，跑了两次、两次失败的方式相同，而在未改动的原版上通过；基线的树无法把检查归因时，这样的检查同样算作问题。此后作业没有调用过作者。/);
    assert.doesNotMatch(zh, /仍然导入被排除代码的保留文件/);
    assert.match(zh, /也可以续跑：作业带着已经发现的问题继续。.*这项检查不会交给作者去修，交付时记为缺口/);
    assert.match(zh, /见作业的事件；作业的 scope-baseline\.json 里记着这些检查和各自缺的东西、保留代码里用到被排除名字的位置，以及无法导入的保留文件。$/);
  } finally { dashboard.setLocale("en"); }
});

test("a job that waits at a stop only its controller may override says both ways it got there, on both pages", () => {
  // The job also pauses with this reason when the stop came where no controller round is held (before its first
  // full comparison, or in a draft job). Before: both pages said only that the controller's agent did not answer
  // and that the agent is asked again.
  const paused = {...job, pause: {reason: "controller_unavailable", awaiting: []}};
  const sentence = execution.progressLines(paused).find(line => line.className === "execution-paused").text;
  assert.match(sentence, /^Paused at a stop that only the job's controller may override /);
  assert.match(sentence, /Either its agent did not answer, or the stop came where no controller round is held: before the job's first full comparison, or in a draft job\./);
  assert.match(sentence, /the agent is asked again, or the step is taken again\. What the job has made so far is kept; its last event says which of the two it was\.$/);
  assert.equal(dashboard.pauseText(paused), sentence, "the run page says the same sentence");
  dashboard.setLocale("zh-CN");
  try {
    const zh = dashboard.pauseText(paused);
    assert.match(zh, /要么是 controller 的 agent 没有作答，要么是这个停止点出现在不开 controller 回合的地方/);
    assert.match(zh, /会再次询问 agent，或者重做这一步/);
  } finally { dashboard.setLocale("en"); }
});

test("the run page says the same in English and Chinese", () => {
  const view = {job, model: {stages: [{id: "verify", title: "Verify & repair", role: "verifier"}], states: ["paused"],
    current: 0, terminal: false, paused: true, event_stages: [], calls: [], loops: {repair: 0, optimize: 0}},
    progress: {attempts: [], counters: {}, limits: {}}, stages: {}, events: [], review: null, project: "demo"};
  assert.equal(dashboard.stageFlow(view, dashboard.model(view), 0).now, SENTENCE);
  dashboard.setLocale("zh-CN");
  try {
    assert.equal(dashboard.stageFlow(view, dashboard.model(view), 0).now,
      "已暂停：controller 在等 owner 授权 revision_request-7（nanolize job-authorize）。授权后再续跑。");
  } finally { dashboard.setLocale("en"); }
});

test("a job whose original changed under its first baseline capture says so on both pages, in both languages", () => {
  const waiting = {...job, pause: {reason: "original_changed", awaiting: []}, resume_available: true};
  const said = execution.progressLines(waiting).find(line => line.className === "execution-paused").text;
  assert.match(said, /first baseline was captured.*Resume the job once the cause is gone/);  // before: "the job waits for its owner"
  const view = {job: waiting, model: {stages: [{id: "freeze", title: "Freeze", role: "verifier"}], states: ["paused"],
    current: 0, terminal: false, paused: true, event_stages: [], calls: [], loops: {repair: 0, optimize: 0}},
    progress: {attempts: [], counters: {}, limits: {}}, stages: {}, events: [], review: null, project: "demo"};
  assert.equal(dashboard.stageFlow(view, dashboard.model(view), 0).now, said);
  dashboard.setLocale("zh-CN");
  try {
    assert.match(dashboard.stageFlow(view, dashboard.model(view), 0).now, /^已暂停：采集原版的第一条基线时.*基线会重新采集/);
  } finally { dashboard.setLocale("en"); }
});

test("every pause reason the service records has a sentence on both pages", () => {
  const service = fs.readFileSync(path.join(__dirname, "../src/nanolize/execution.py"), "utf8");
  const pause = /def _pause\(directory\):[\s\S]*?\n\n\n/.exec(service)[0];
  // What a job waits for besides its owner's word (a budget, its compute node, checks it cannot run, an original that
  // changed under its first baseline capture, a runner that failed the trial of the job's first step, a controller
  // agent that did not answer at a stop it may override, a scope baseline that found more than a job goes on with by
  // itself): the record's waits_for.
  const waits = /\nWAITS = \(([^)]*)\)/.exec(service)[1];
  const reasons = [...pause.matchAll(/"(owner_hold|awaiting_[a-z]+)"/g)].map(match => match[1])
    .concat([...waits.matchAll(/"([a-z_]+)"/g)].map(match => match[1]));
  assert.equal(reasons.length, 11);
  assert.deepEqual([...new Set(reasons)].sort(), Object.keys(execution.pauseReasons).sort());
  const page = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-dashboard.js"), "utf8");
  for (const reason of reasons) assert.ok(page.includes('pause.reason === "' + reason + '"'), reason);
});
