// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The paused status on the pages: a controller job that waits for its owner (execution.py, _pause).
   The service's record says why it waits (`pause`) and which controls it offers (`actions`); the
   selection page (execution.js) and the run page (run-dashboard.js, run-graph.js) show both. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path");
const crypto = require("node:crypto").webcrypto;
const execution = require("../src/nanolize/assets/execution.js");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const CONTRACT = "c".repeat(64), MANIFEST = "a".repeat(64);
const selection = () => ({schema_version: 3, manifest_sha256: MANIFEST, retain_percent: 50, locked: [], excluded: []});
const HOLD = {reason: "owner_hold", awaiting: []}, ASKED = {reason: "awaiting_clarification", awaiting: ["clarification-1", "clarification-2"]};
const paused = (pause, extra = {}) => ({job_id: "existing-job", status: "paused", phase: "paused", events: [], pause,
  resume_available: !pause.awaiting.length, actions: pause.awaiting.length ? ["cancel"] : ["cancel", "resume"], ...extra});
const response = (status, value) => ({status, ok: status >= 200 && status < 300, json: async () => value});
const tick = () => new Promise(resolve => setImmediate(resolve));
function savedJob() {
  const values = new Map([["nanolize:execution::/api/jobs:" + MANIFEST, JSON.stringify({request_key: "original-request",
    selection: selection(), operation_contract_digest: CONTRACT, job_id: "existing-job", status_url: "/api/jobs/existing-job"})]]);
  return {getItem: key => values.get(key) || null, setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};
}
const texts = job => execution.progressLines(job).map(line => line.text || line.link || (line.list || []).join(" | "));

test("the selection page says that a job is paused and what it waits for", () => {
  assert.equal(execution.statusLabels.paused, "Paused");
  const held = texts(paused(HOLD));
  assert.equal(held[0], "Status: Paused · Phase: paused");
  assert.ok(held.includes("Paused for the owner between two steps. Resume the job to continue."), held.join("\n"));
  const asked = execution.progressLines(paused(ASKED));
  assert.deepEqual(asked.find(line => line.className === "execution-paused"), {className: "execution-paused",
    text: "Paused: the controller waits for the owner's answer to clarification-1, clarification-2 (nanolize job-answer). Resume the job after answering."});
  // A reason this page does not know yet (a later kind of wait) is still shown as a pause, never as an error or a result.
  const later = texts(paused({reason: "awaiting_review", awaiting: ["review-1"]}));
  assert.ok(later.includes("Paused: the job waits for its owner."));
  for (const lines of [held, later]) assert.ok(!lines.includes("Review the verification report for coverage and limitations."));
});

test("a paused job keeps being polled, blocks a new submission and offers the controls its record lists", async () => {
  const calls = [], scheduled = [];
  let record = paused(ASKED);
  const client = execution.createClient({config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT},
    manifestHash: MANIFEST, crypto, storage: savedJob(), schedule: (run, delay) => scheduled.push(delay), cancel() {},
    fetch: async (url, init) => { calls.push(init.method + " " + url);
      return response(init.method === "GET" ? 200 : 202, url.endsWith("/cancel") ? {...record, status: "cancelled", actions: []} : record); }});
  await client.resume(); await tick();
  assert.equal(client.getState().job.status, "paused");
  assert.equal(scheduled.length, 1, "an answer or a resume elsewhere must show without a reload");
  assert.equal(await client.submit(selection()), false, "the job is not over: no second run from this page");
  assert.equal(await client.control("resume"), false, "no resume while the owner owes an answer");
  record = paused(HOLD);
  await client.resume(); await tick();
  assert.equal(execution.canControl(client.getState().job, "resume"), true);
  assert.equal(await client.control("cancel"), true);
  assert.equal(client.getState().job.status, "cancelled");
  assert.deepEqual(calls.filter(call => call.startsWith("POST")), ["POST /api/jobs/existing-job/cancel"]);
  client.destroy();
});

test("the selection page's button names a paused run and stays disabled while it waits", async () => {
  const element = () => ({hidden: false, disabled: false, textContent: "", children: [], className: "",
    append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; }, addEventListener() {}});
  const doc = {createElement: element};
  const button = {...element(), ownerDocument: doc}, panel = element();
  const page = execution.mount({config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT}, button, panel,
    location: {protocol: "http:"}, storage: savedJob(), crypto, getSelection: selection, pollInterval: 1,
    fetch: async () => response(200, paused(HOLD))});
  try {
    await tick(); await tick();
    assert.equal(button.textContent, "Run paused");
    assert.equal(button.disabled, true);
    const shown = panel.children.map(node => node.textContent).concat(panel.children.flatMap(node => node.children.map(child => child.textContent)));
    assert.ok(shown.includes("Paused for the owner between two steps. Resume the job to continue."), shown.join("\n"));
    assert.ok(shown.includes("Cancel run") && shown.includes("Resume checkpoint"), shown.join("\n"));
  } finally { page.destroy(); }  // its polling timer would keep a failed test from ending
});

/* A /api/run view as run_dashboard.stage_model computes it for a paused job (tested in test_job_paused.py). */
const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
function runView(pause) {
  const phases = ["queued", "preparing", "baseline", "refactoring", "paused"];
  const job = paused(pause, {job_id: "a".repeat(32), branch: "codex/nanolize-x", operation_contract_digest: "f".repeat(64),
    events: phases.map((phase, index) => ({phase, message: phase + " message", time: "2026-11-10T05:00:1" + index + "+00:00"}))});
  return {project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null, job,
    progress: {attempts: [], counters: {}, limits: {}},
    model: {stages: STAGES, states: ["done", "done", "done", "paused", "pending", "pending"], current: 3,
      terminal: false, paused: true, event_stages: [1, 2, 2, 3, null], calls: ["initial"], loops: {repair: 0, optimize: 0}}};
}

test("the run page shows a paused job, why it waits and the controls its record offers", () => {
  const view = runView(ASKED), m = dashboard.model(view);
  assert.deepEqual(dashboard.overall(view, m), {label: "Paused", cls: "paused"});
  assert.equal(dashboard.LABEL.paused, "Paused");
  assert.equal(m.reached[3], true, "the stage it stopped in can be opened");
  // The job's review serves (its record offers the cancel): the page takes the answer itself, and says so first.
  assert.equal(dashboard.stageFlow(view, m, 3).now,
    "Paused: the controller waits for the owner's answer to clarification-1, clarification-2. Answer below (or with nanolize job-answer), then resume the job.");
  // A job whose review no longer serves offers no control, and its answer is the command's.
  assert.equal(dashboard.pauseText({...view.job, actions: []}),
    "Paused: the controller waits for the owner's answer to clarification-1, clarification-2 (nanolize job-answer). Resume the job after answering.");
  assert.equal(dashboard.stageFlow(view, m, 2).now, "Original behavior and the contract are frozen.", "other stages keep their own line");
  assert.deepEqual(dashboard.jobActions(view.job).map(action => action.label), ["Cancel run"]);
  const held = runView(HOLD);
  assert.equal(dashboard.stageFlow(held, dashboard.model(held), 3).now, "Paused for the owner between two steps. Resume the job to continue.");
  assert.deepEqual(dashboard.jobActions(held.job).map(action => action.path.split("/").pop()), ["cancel", "resume"]);
  const later = runView({reason: "awaiting_review", awaiting: ["review-1"]});
  assert.equal(dashboard.stageFlow(later, dashboard.model(later), 3).now, "Paused: the job waits for its owner.");
  dashboard.setLocale("zh-CN");
  try {
    assert.deepEqual(dashboard.overall(view, m), {label: "已暂停", cls: "paused"});
    assert.match(dashboard.stageFlow(view, m, 3).now, /clarification-1, clarification-2。在下面回答（或用 nanolize job-answer）/);
    assert.match(dashboard.jobActions(view.job)[0].confirm, /合同封存之后取消的运行可以从最近的检查点恢复；冻结阶段取消的不能恢复/);
  } finally { dashboard.setLocale("en"); }
  // The question before a cancel promised a resume "from its last checkpoint" to every run: one cancelled in
  // its freeze has no checkpoint, and nothing resumes it.
  assert.match(dashboard.jobActions(view.job)[0].confirm, /after its contract was sealed can be resumed later from its last checkpoint; one cancelled during its freeze cannot/);
});

test("a job whose worker was stopped in its freeze says on the run page that nothing resumes it", () => {
  // execution.FREEZE_INTERRUPTED, which the job's record carries as its error with ``interrupted``: "freeze"
  // (test_job_paused.py). The page says it in its own words, so a page in Chinese says it in Chinese.
  const SAID = "Interrupted during the freeze: the job's worker stopped before the contract was sealed. An interrupted freeze cannot be resumed (the job has no checkpoint yet); start a new job.";
  const phases = ["queued", "preparing", "baseline", "failed"];
  const job = {job_id: "a".repeat(32), status: "failed", phase: "failed", error: SAID, interrupted: "freeze", resume_available: false, actions: [],
    branch: "codex/nanolize-x", operation_contract_digest: "f".repeat(64),
    events: phases.map((phase, index) => ({phase, message: phase + " message", time: "2026-11-10T05:00:1" + index + "+00:00"}))};
  const view = {project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null, job,
    progress: {attempts: [], counters: {}, limits: {}},
    model: {stages: STAGES, states: ["done", "done", "failed", "pending", "pending", "pending"], current: 2,
      terminal: true, paused: false, event_stages: [1, 2, 2, 2], calls: [], loops: {repair: 0, optimize: 0}}};
  const m = dashboard.model(view);
  assert.equal(dashboard.endedText(job), SAID);
  assert.equal(dashboard.stageFlow(view, m, 2).now, SAID, "the stage it stopped in says so, not the last event's words");
  assert.deepEqual(dashboard.jobActions(job), [], "and no Resume is offered");
  // Any other end without a result is said in the job's own words, as before.
  assert.equal(dashboard.endedText({...job, interrupted: undefined, error: "Execution worker is no longer running."}), "Execution worker is no longer running.");
  assert.equal(dashboard.endedText({status: "failed"}), "");
  assert.equal(dashboard.stageFlow({...view, job: {...job, interrupted: undefined}}, dashboard.model({...view, job: {...job, interrupted: undefined}}), 2).now, "failed message");
  dashboard.setLocale("zh-CN");
  try {
    assert.equal(dashboard.endedText(job), "冻结阶段被中断：作业的工作进程在合同封存之前停了。中断的冻结不能恢复（作业还没有检查点）；请重新开一个作业。");
    assert.equal(dashboard.stageFlow(view, m, 2).now, dashboard.endedText(job));
  } finally { dashboard.setLocale("en"); }
});

test("the run page styles the paused state it renders", () => {
  const css = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-dashboard.css"), "utf8");
  for (const selector of [".pill.paused", ".c-paused", ".chip.paused", '.detail[data-state="paused"] .now']) assert.ok(css.includes(selector), selector);
});

test("the pages' status sets are the service's, and the graph panel takes only what the run page exports", () => {
  const service = fs.readFileSync(path.join(__dirname, "../src/nanolize/execution.py"), "utf8");
  const terminal = /^TERMINAL = \{([^}]*)\}/m.exec(service)[1].split(",").map(word => word.trim().replaceAll('"', "")).sort();
  assert.ok(terminal.includes("paused"));
  assert.deepEqual([...dashboard.TERMINAL].sort(), terminal, "no worker runs a job in these statuses");
  for (const status of terminal) {
    assert.ok(Object.hasOwn(dashboard.JOB_STATUS, status), status);
    assert.ok(Object.hasOwn(execution.statusLabels, status), status);
  }
  // Before: run-graph.js took TERMINAL from the run page, which no longer exported it, so the panel
  // failed on the first graph it received.
  const graph = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-graph.js"), "utf8");
  const taken = /const \{([^}]*)\} = dashboard;/.exec(graph)[1].split(",").map(name => name.trim());
  assert.ok(taken.includes("TERMINAL"));
  for (const name of taken) assert.notEqual(dashboard[name], undefined, name);
});

test("a job that waits for a budget, its compute node or a decision on checks it cannot run says so on both pages", () => {
  // Changes 5.3, 5.6, 4.5 and 4.7: each of these waits has its own sentence (before: none of them was a pause).
  const said = {
    // Each names the way on that always works; what else a job can do depends on the job, and its last event says it.
    budget_exhausted: /^Paused: the job's run time is spent and no accepted candidate can be delivered\. Add run time to continue \(nanolize job-resume --add-seconds N\); the job's last event says what else it can do\.$/,
    token_budget_exhausted: /^Paused: the owner's token limit is spent .* Add tokens to continue \(nanolize job-resume --add-tokens N\);/,
    check_executor_unavailable: /^Paused: this job's checks cannot be run where they are to run \(a compute node that cannot be used, or a machine without the GPUs they ask for\)\. The job's last event says what its owner can do\.$/,
    checks_unrunnable: /^Paused: some of this job's checks need a GPU and none can be used here\. Exclude them \(nanolize job-resume --exclude-unrunnable\)/,
    // A runner that failed the trial a launch begins with (the first step's trial call, or the proof of the Codex
    // sessions' sandbox, which every launch makes): the job waits for its repair, with nothing lost.
    runner_trial_failed: /^Paused: a runner of this job did not pass the trial that a launch begins with, before anything else was run in that launch\. Repair the runner or its settings, then resume the job: the trial is made again\. .* reports no usage, .*nanolize review --no-runner-trial, or runner_trial=false\)/};
  for (const [reason, sentence] of Object.entries(said)) {
    const shown = execution.progressLines(paused({reason, awaiting: []})).find(line => line.className === "execution-paused").text;
    assert.match(shown, sentence, reason);
    const view = runView({reason, awaiting: []});
    assert.equal(dashboard.stageFlow(view, dashboard.model(view), 3).now, shown, reason);  // one sentence, on both pages
    assert.deepEqual(dashboard.jobActions(view.job).map(action => action.path.split("/").pop()), ["cancel", "resume"]);
  }
  dashboard.setLocale("zh-CN");
  try {
    const view = runView({reason: "budget_exhausted", awaiting: []});
    assert.match(dashboard.stageFlow(view, dashboard.model(view), 3).now, /^已暂停：作业的运行时间已用完.*--add-seconds N/);
    const gpu = runView({reason: "checks_unrunnable", awaiting: []});
    assert.match(dashboard.stageFlow(gpu, dashboard.model(gpu), 3).now, /--exclude-unrunnable/);
    const trial = runView({reason: "runner_trial_failed", awaiting: []});
    assert.match(dashboard.stageFlow(trial, dashboard.model(trial), 3).now, /^已暂停：这个作业有 runner 没有通过一次启动开头的试调.*会重新试调.*--no-runner-trial.*runner_trial=false/);
  } finally { dashboard.setLocale("en"); }
});
