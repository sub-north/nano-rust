// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict"), {test} = require("node:test");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

/* A /api/run view with the stage model the server computes for it (run_dashboard.stage_model, whose
   states are tested in test_run_dashboard.py). `model` overrides the model's defaults; `states`
   there maps stage indexes to the states a test needs. STAGES is the server's run_dashboard.STAGES. */
const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const ENDED = new Set(["succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled"]);
const base = (extra = {}, model = {}) => {
  const view = {project: "demo", stages: {discover: {status: "pending"}, scope: {status: "pending"}}, events: [], review: null, job: null, ...extra};
  const {states = {}, ...rest} = model;
  view.model = {stages: STAGES, current: 0, terminal: Boolean(view.job && ENDED.has(view.job.status)),
    event_stages: view.job ? view.job.events.map(() => null) : [], calls: [], loops: {repair: 0, optimize: 0}, ...rest,
    states: Object.assign(Array(6).fill("pending"), states)};
  return view;
};
const job = (status, phases, extra = {}) => ({job_id: "a".repeat(32), status, phase: phases[phases.length - 1], branch: "codex/nanolize-x",
  events: phases.map((phase, i) => ({phase, message: phase + " message", time: "2026-11-08T05:00:" + String(10 + i) + "+00:00"})), ...extra});
const flow = (view, index) => dashboard.stageFlow(view, dashboard.model(view), index);
const byLabel = (result, label) => result.items.find(entry => entry.label.startsWith(label));
const verification = (passed, failed, extra = {}) => ({status: failed ? "regressed" : "checks_passed", scope: "full",
  checks: {passed, failed, unverified: 0, retired: 1, total: passed + failed + 1}, budget_status: "unmet",
  size: {total_tokens: 1200, baseline_tokens: 2000, target_percent: 50, retained_percent: 60, complete: true}, ...extra});
const frozen = {worktree: true, prepare: {passed: true, count: 0},
  readiness: {status: "ready", issues: 0, selected_source_leaves: 3, covered_source_leaves: 3, uncovered_source_leaves: 0,
    output_contract_checks: 1, usable_checks: 4, mixed_checks: 0, retired_checks: 1},
  baseline: {status: "ready", checks: {passed: 4, failed: 0, not_run: 1}, total: 5},
  authoring: {original_source_lent_read_only: true, original_tests_copied_to_authoring: false,
    original_history_copied_to_authoring: false, fresh_agent_context_required: true, protected_files: 6},
  bundle: "exported", checkpoint: {phase: "frozen", attempt: 0}};
const limits = {max_attempts: null, max_optimization_attempts: 3, runner_timeout: 3600, job_timeout: 7200,
  installation_configured: true, prepare_configured: false, candidate_checks_configured: false};
const done = n => Object.fromEntries(Array.from({length: n}, (_, i) => [i, "done"]));

test("the stage a job is in says that its worker runs on another machine, and names none", () => {
  // The status answer's executor.worker (a worker this machine cannot see is judged by its heartbeat). Before, the
  // page showed such a job like any other. The page's job has the heartbeat's age alone: the server's view takes
  // the machine's name and the sentence out (run_dashboard._job_view; tests/test_run_dashboard.py holds that
  // view to the same shape as the jobs here). A note that read the name was never drawn on a served page.
  const running = extra => base({job: job("running", ["queued", "preparing", "baseline"], extra), progress: {freeze: {}, limits}},
    {states: {...done(2), 2: "active"}, current: 2});
  const note = view => flow(view, 2).items.find(entry => entry.label === dashboard.T("Worker on another machine"));
  assert.equal(note(running({executor: {kind: "local", state: "running"}})), undefined);
  assert.equal(note(running({})), undefined);
  const elsewhere = running({executor: {kind: "local", state: "running", worker: {heartbeat_age_seconds: 12.4}}});
  assert.deepEqual([note(elsewhere).kind, note(elsewhere).status, note(elsewhere).value], ["note", "active", "heartbeat 12 s ago"]);
  assert.ok(note(elsewhere).rule.includes("heartbeat"));
  assert.equal(flow(elsewhere, 1).items.some(entry => entry.label === "Worker on another machine"), false);  // only the stage it is in
  const unknown = running({executor: {kind: "local", worker: {heartbeat_age_seconds: null}}});
  assert.equal(note(unknown).value, "heartbeat age not known");
  // A name that reached the page all the same (a view of another version) is not shown.
  const named = running({executor: {kind: "local", worker: {host: "node-17", heartbeat_age_seconds: 3, message: "on node-17"}}});
  assert.equal(JSON.stringify(note(named)).includes("node-17"), false);
  dashboard.setLocale("zh-CN");
  try {
    assert.deepEqual([note(elsewhere).label, note(elsewhere).value, note(unknown).value],
      ["工作进程在另一台机器上", "心跳在 12 秒前", "心跳时间未知"]);
  } finally { dashboard.setLocale("en"); }
});

test("only reached stages can be opened; the server picks the stage shown by default", () => {
  const view = base({stages: {discover: {status: "done"}, scope: {status: "active"}},
    review: {review_id: "b".repeat(32), status: "ready", url: "http://127.0.0.1:9"}}, {states: {0: "done", 1: "active"}, current: 1});
  const m = dashboard.model(view);
  assert.deepEqual(m.reached, [true, true, false, false, false, false]);
  assert.equal(m.current, 1);
  assert.equal(dashboard.overall(view, m).label, "Waiting for Submit");
  // A run nobody attends waits for nobody's Submit: its host agent submits.
  const alone = {...view, review: {...view.review, unattended: true}};
  assert.equal(dashboard.overall(alone, dashboard.model(alone)).label, "Submitting the scope");
});

test("stage 02 embeds the selection page until a job exists, then summarizes the submission", () => {
  const waiting = base({stages: {discover: {status: "done"}, scope: {status: "active", summary: "Needs an output check"}},
    review: {review_id: "b".repeat(32), status: "ready", url: "http://127.0.0.1:9"}}, {states: {0: "done", 1: "active"}, current: 1});
  const open = flow(waiting, 1);
  assert.equal(open.embed, true);
  assert.equal(open.now, "Needs an output check");
  assert.equal(byLabel(open, "Choose capabilities").status, "active");
  assert.equal(byLabel(open, "Submit checks").kind, "gate");
  const submitted = base({review: {status: "ready"}, selection: {total: 4, excluded: [{id: "x", label: "Extra"}], retain_percent: 50},
    job: job("running", ["queued", "preparing"])}, {states: {...done(2), 2: "active"}, current: 2});
  const result = flow(submitted, 1);
  assert.equal(result.embed, false);
  assert.equal(byLabel(result, "Choose capabilities").value, "3 of 4 kept");
  assert.deepEqual(result.chips.find(chip => chip[0] === "Excluded"), ["Excluded", "Extra"]);
  const blocked = base({stages: {discover: {status: "failed"}, scope: {status: "active"}}, review: {status: "ready"}}, {states: {0: "failed", 1: "active"}});
  assert.equal(dashboard.overall(blocked, dashboard.model(blocked)).label, "Needs attention");
});

test("discovery shows canonical steps by id and never marks unreported ones as done", () => {
  const view = base({stages: {discover: {status: "done", summary: "Mapped", steps: [
    {id: "env", label: "Test environment", status: "done"}, {id: "manifest", label: "Capability map", status: "done"},
    {label: "Extra agent note", status: "done"}]}, scope: {status: "pending"}}}, {states: {0: "done"}, current: 1});
  const result = flow(view, 0);
  assert.equal(byLabel(result, "Test environment").status, "done");
  // The structure index and the bind to it are optional: a run without them skipped them, and no step is
  // named after the tool that builds the index.
  assert.equal(byLabel(result, "Structure index").status, "skipped");
  assert.equal(byLabel(result, "Bind to the index").status, "skipped");
  assert.equal(result.items.some(item => /graphify|codegraph/i.test(item.label + " " + (item.rule || ""))), false);
  assert.deepEqual(dashboard.DISCOVER_STEPS.map(step => step.id),
    ["env", "evidence", "graph", "manifest", "knowledge", "bind", "plan", "audit", "doctor"]);
  // The rule beside the index step is true of the index: built on a copy, current by content.
  assert.equal(byLabel(result, "Structure index").rule, "Built by nanolize on a copy of the commit; judged current by file content, never by commit id");
  assert.equal(byLabel(result, "Bind to the index").rule, "On the final manifest, before the plan: references between capabilities, counted by kind; a refused bind leaves the run unbound and says so");
  assert.equal(byLabel(result, "Readiness audit").status, "unknown");
  assert.equal(byLabel(result, "Capability map").kind, "gate");
  assert.equal(byLabel(result, "Extra agent note").status, "done");
});

test("stage 03 follows each freeze gate from the job's own records", () => {
  const running = base({job: job("running", ["queued", "preparing", "baseline"]), progress: {freeze: {worktree: true, prepare: {passed: true, count: 0},
    readiness: frozen.readiness}, limits}}, {states: {...done(2), 2: "active"}, current: 2});
  const live = flow(running, 2);
  assert.equal(byLabel(live, "Execution readiness").status, "done");
  assert.equal(byLabel(live, "Execution readiness").value, "3/3 selected leaves covered · 1 output comparison");
  assert.equal(byLabel(live, "Original baseline").status, "active");
  assert.equal(byLabel(live, "Frozen seals").status, "pending");
  const complete = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: frozen, limits}},
    {states: {...done(3), 3: "active"}, current: 3}), 2);
  assert.ok(complete.items.every(entry => entry.status === "done"), JSON.stringify(complete.items.map(e => [e.label, e.status])));
  assert.equal(byLabel(complete, "Every leaf"), undefined);  // shown only with leaf test validity
  // The job stopped at the coverage gate: only it failed; the workspace after it never ran.
  const leaves = flow(base({job: job("failed", ["queued", "preparing", "baseline", "failed"]), progress: {freeze: {...frozen,
    authoring: null, bundle: null, checkpoint: null,
    leaf_tests: {status: "blocked", valid: 2, missing: 1, exempted: 0, missing_ids: ["extra"]}}, limits}},
    {states: {...done(2), 2: "failed"}, current: 2}), 2);
  assert.equal(byLabel(leaves, "Every leaf covered by a valid test").status, "failed");
  assert.equal(byLabel(leaves, "Every leaf covered by a valid test").value, "2/3 leaves with a valid test · 1 without one (extra)");
  assert.equal(byLabel(leaves, "Authoring workspace").status, "notrun");
  const failed = flow(base({job: job("failed", ["queued", "preparing", "baseline", "failed"]),
    progress: {freeze: {...frozen, baseline: {status: "baseline_failed", checks: {passed: 3, failed: 1, not_run: 1}, total: 5}, authoring: null, bundle: null, checkpoint: null}, limits}},
    {states: {...done(2), 2: "failed", 5: "failed"}, current: 5}), 2);
  assert.equal(byLabel(failed, "Original baseline").status, "failed");
  // Only the step that stopped the job failed; the ones after it never ran.
  assert.deepEqual(["Authoring workspace", "Verification bundle", "Frozen seals"].map(label => byLabel(failed, label).status),
    ["notrun", "notrun", "notrun"]);
});

test("stage 03 says what the test design kept and which of its attempts gave nothing to review", () => {
  const moved = ["queued", "preparing", "baseline", "refactoring"];
  const design = (designed_tests, phases = moved, state = "done", label = "Test design") => byLabel(flow(base({job: job("running", phases),
    progress: {freeze: {...frozen, designed_tests}, limits}}, {states: {...done(2), 2: state}, current: 2}), 2), label);
  const recorded = {recorded: true, accepted: 0, leaves: 0, pinned: 0, rejected: 0, finished: 0, lost: {}};
  assert.equal(design(null), undefined);  // a job that designs nothing says nothing of it
  assert.equal(design(undefined), undefined);  // nor does a view from before the record was read
  // Every designer session ended without an answer: not a design that had nothing to do.
  const refused = design({...recorded, lost: {failed: 30, timeout: 2}});
  assert.deepEqual([refused.kind, refused.status, refused.value],
    ["step", "gap", "no test accepted · design attempts with nothing to review: 32 (failed: 30, timeout: 2)"]);
  const kept = design({...recorded, accepted: 3, leaves: 2, rejected: 1, pinned: 1, finished: 2});
  assert.deepEqual([kept.status, kept.value], ["done", "3 tests accepted for 2 leaves · 1 rejected · "
    + "1 pinned: passing also with the leaf knocked out · 2 unanswered sessions finished from their files"]);
  assert.equal(design({...recorded, accepted: 1, leaves: 1}).value, "1 test accepted for 1 leaf");
  // The refused files that no designer was asked to correct, and what was taken out of accepted scenario
  // files: "rejected" alone does not say that what those files checked is checked by nothing.
  const dropped = design({...recorded, accepted: 36, leaves: 14, rejected: 21, unrevised: 14, unrevised_cases: 204, cut: 5});
  assert.deepEqual([dropped.status, dropped.value], ["done", "36 tests accepted for 14 leaves · 21 rejected · "
    + "14 refused files not given back to a designer (204 tests and scenario functions) · 5 scenario functions taken out before the run"]);
  assert.equal(design({...recorded, accepted: 1, leaves: 1, unrevised: 0, unrevised_cases: 0, cut: 0}).value, "1 test accepted for 1 leaf");
  // Tests were accepted, and some leaves' attempts still gave nothing: the step has a gap.
  assert.equal(design({...recorded, accepted: 1, leaves: 1, lost: {design_deadline: 1}}).status, "gap");
  // No record yet: running while the stage is, and a design that stopped without one once the job moved on.
  const running = design({recorded: false}, ["queued", "preparing", "baseline"], "active");
  assert.deepEqual([running.status, running.value], ["active", ""]);
  const stopped = design({recorded: false});
  assert.deepEqual([stopped.status, stopped.value], ["gap", "ended without a record"]);
  // A job paused while its designers ran has not moved on: the design waits with the stage.
  const paused = byLabel(flow(base({job: job("paused", ["queued", "preparing", "baseline"]),
    progress: {freeze: {...frozen, authoring: null, bundle: null, checkpoint: null, designed_tests: {recorded: false}}, limits}},
    {states: {...done(2), 2: "paused"}, current: 2}), 2), "Test design");
  assert.deepEqual([paused.status, paused.value], ["pending", ""]);
  // The job ended while its designers ran: the design is where it stopped, what follows never ran.
  const died = flow(base({job: job("failed", ["queued", "preparing", "baseline", "failed"]),
    progress: {freeze: {...frozen, authoring: null, bundle: null, checkpoint: null, designed_tests: {recorded: false}}, limits}},
    {states: {...done(2), 2: "failed"}, current: 2}), 2);
  assert.deepEqual(["Original baseline", "Test design", "Authoring workspace"].map(label => byLabel(died, label).status),
    ["done", "failed", "notrun"]);
  inChinese(() => assert.equal(design({...recorded, accepted: 3, leaves: 2, lost: {timeout: 1, design_deadline: 2}}, moved, "done", "测试设计").value,
    "为 2 个叶节点接受了 3 个测试 · 没有产出可审查内容的设计尝试：3 次（超时: 1, 设计时间已到: 2）"));
});

test("stage 03 gates follow what the job itself checked and recorded", () => {
  // execution-readiness.json already exists at submit: before the baseline phase it proves nothing.
  const submitted = {worktree: true, prepare: {passed: true, count: 0}, readiness: frozen.readiness};
  const preparing = flow(base({job: job("running", ["queued", "preparing"]), progress: {freeze: submitted, limits}},
    {states: {...done(2), 2: "active"}, current: 2}), 2);
  assert.equal(byLabel(preparing, "Plan unchanged").status, "active");
  assert.equal(byLabel(preparing, "Execution readiness").status, "active");
  // A plan mismatch stops the job: that gate failed, the rest never ran.
  const stopped = flow(base({job: job("failed", ["queued", "preparing", "failed"]), progress: {freeze: submitted, limits}},
    {states: {...done(2), 2: "failed", 5: "failed"}, current: 5}), 2);
  assert.deepEqual(["Owner prepare checks", "Plan unchanged", "Execution readiness", "Original baseline", "Frozen seals"]
    .map(label => byLabel(stopped, label).status), ["done", "failed", "notrun", "notrun", "notrun"]);
  // Unstable output or a flaky check makes the baseline "unverified" without stopping the job: a gap.
  const flaky = {...frozen, baseline: {status: "unverified", checks: {passed: 3, failed: 1, not_run: 1}, total: 5}};
  const gap = byLabel(flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: flaky, limits}},
    {states: {...done(3), 3: "active"}, current: 3}), 2), "Original baseline");
  assert.deepEqual([gap.status, gap.value], ["gap", "3 passed · 1 retired or not run · 5 groups · 1 failed"]);
});

const repairing = ["queued", "preparing", "baseline", "refactoring", "verifying", "repairing", "refactoring"];
const roundOne = {n: 1, mode: "initial", exit_code: 0, duration: 30, generated: 4, preserved: 6, head: "abc123",
  verification: verification(3, 1), installation: {status: "passed", passed: 2, total: 2},
  decision: {next_action: "behavior_repair", reason: "retrying_failed_checks", behavior_accepted: false, failed_capabilities: ["core"], failed_checks: 1, unverified_checks: 0}};
const rewriting = () => base({job: job("running", repairing),
  progress: {freeze: frozen, limits, attempts: [roundOne, {n: 2, mode: null, exit_code: null}], counters: {author_attempts: 1, repair_attempts: 0, optimization_attempts: 0}}},
  {states: {...done(3), 3: "active", 4: "looped"}, current: 3, calls: ["initial", "behavior_repair"]});

test("the main job of a pair shows its draft job in the author stage, with a link to its record", () => {
  // A single job has no such row and no such link.
  const single = flow(rewriting(), 3);
  assert.equal(byLabel(single, "Draft job"), undefined);
  assert.deepEqual(single.notes, []);
  const drafted = status => {
    const view = rewriting();
    view.draft = {job_id: "d".repeat(32), status, phase: "refactoring", message: "writing"};
    return flow(view, 3);
  };
  const row = status => {
    const found = byLabel(drafted(status), "Draft job");
    return [found.kind, found.status, found.value];
  };
  assert.deepEqual(row("running"), ["step", "active", "job dddddddd · writing the first implementation"]);
  assert.deepEqual(row("queued"), ["step", "active", "job dddddddd · writing the first implementation"]);
  assert.deepEqual(row("draft_ready"), ["step", "done", "job dddddddd · first implementation ready"]);
  assert.deepEqual(row("failed"), ["step", "failed", "job dddddddd · Failed"]);
  assert.deepEqual(row("cancelled"), ["step", "stopped", "job dddddddd · Cancelled"]);
  assert.deepEqual(row("paused"), ["step", "paused", "job dddddddd · Paused"]);
  assert.deepEqual(row("cancelling"), ["step", "stopped", "job dddddddd · Cancelled"]);
  for (const unknown of ["unavailable", undefined, "something-new"])
    assert.deepEqual(row(unknown), ["step", "unknown", "job dddddddd · Not reported"]);
  assert.match(byLabel(drafted("running"), "Draft job").rule, /imports it after its seal and verifies it itself$/);
  // The link goes to the draft job's public record, which the page's own service relays.
  assert.deepEqual(drafted("running").notes, [{href: "/api/jobs/" + "d".repeat(32), label: "Open the draft job's record"}]);
  assert.equal(drafted("running").items.length, single.items.length + 1);
  inChinese(() => assert.equal(byLabel(drafted("draft_ready"), "草稿作业").value, "job dddddddd · 第一版已写完"));
  // In parallel mode a draft job goes on after its first implementation: one that has compared says that it
  // compares and repairs. Before, it read "writing the first implementation" until it ended.
  const repairing = (state = "done", label = "Draft job") => {
    const view = rewriting();
    view.draft = {job_id: "d".repeat(32), status: "running", phase: "controller", message: "", steps: [{kind: "tool", tool: "compare_behavior", state}]};
    return byLabel(flow(view, 3), label);
  };
  assert.equal(repairing().value, "job dddddddd · comparing and repairing the first implementation");
  assert.match(repairing().rule, /verifies it itself In parallel mode the draft job compares and repairs what it wrote until this job seals; nothing it compared is evidence$/);
  assert.equal(repairing("queued").value, "job dddddddd · writing the first implementation");  // a comparison that has not run is none
  inChinese(() => assert.equal(repairing("done", "草稿作业").value, "job dddddddd · 正在对比并修复第一版"));
});

test("the author stage says what the authors and the controller used, and the size row what the code alone is", () => {
  // Change 5.6. Before: the page showed a controller's usage only, in another stage, and no author's.
  // No new element: the usage is in the chip that counts the calls, the limit in the Budgets row.
  const calling = rewriting();
  const plain = flow(calling, 3);
  assert.deepEqual(plain.chips, [["Completed author calls", "1"], ["Repairs", "0"], ["Optimizations", "0/3"]]);  // nothing reported: as it was
  const budgets = byLabel(plain, "Budgets").value;
  calling.progress.counters = {...calling.progress.counters, author_tokens: 1234567};
  calling.progress.limits = {...limits, max_total_tokens: 5000000};
  const used = flow(calling, 3);
  assert.deepEqual(used.chips, [["Completed author calls", "1 · 1,234,567 tokens"], ["Repairs", "0"], ["Optimizations", "0/3"]]);
  assert.equal(byLabel(used, "Budgets").value, budgets + " · ≤ 5,000,000 tokens");
  assert.equal(used.items.length, plain.items.length);
  inChinese(() => assert.deepEqual(flow(calling, 3).chips[0], ["已完成的作者调用", "1 · 1,234,567 token"]));
  // The author call's rule names what every call reads: the original's source of its capabilities among it.
  const rule = result => result.items.find(entry => /^Author call/.test(entry.label)).rule;
  assert.equal(rule(used), "A fresh runner reads the frozen contract, knowledge and bounded feedback, and the original's source of the capabilities it works on, lent read-only for the call");
  calling.progress.freeze = {...frozen, authoring: {...frozen.authoring, source_reference: {capabilities: 1, author_calls: 1, files: 2}}};
  assert.equal(rule(flow(calling, 3)), rule(used));
  calling.progress.freeze = frozen;
  // Change 2.4: beside the total, the size without Python comments and docstrings and the documented share.
  const attempts = [{n: 1, mode: "initial", exit_code: 0, generated: 2, preserved: 3, candidate_checks: {passed: true, count: 0},
    verification: verification(4, 0), installation: {status: "not_configured", passed: 0, total: 0},
    decision: {next_action: null, reason: "no_executed_failures", behavior_accepted: true, failed_capabilities: [], failed_checks: 0, unverified_checks: 0}}];
  const delivered = quality => base({job: job("completed_with_gaps", ["queued", "refactoring", "verifying", "completed"], {result: {verification_status: "checks_passed"}}),
    progress: {freeze: frozen, limits, attempts, ...(quality ? {quality} : {})}}, {states: {...done(5), 5: "gap"}, current: 5});
  const before = byLabel(flow(delivered(null), 4), "Token target").value;
  assert.doesNotMatch(before, /code only/);
  const after = byLabel(flow(delivered({code_tokens: 61234, code_retained_percent: 71.26, documented_percent: 48.4}), 4), "Token target").value;
  assert.equal(after, before + " · code only 61,234 tokens (71.3% of original) · 48% of public definitions documented");
  inChinese(() => assert.match(byLabel(flow(delivered({code_tokens: 61234, code_retained_percent: 71.26, documented_percent: 48.4}), 4), "token 目标").value,
    / · 只计代码 61,234 token（原版的 71\.3%）· 公开定义的文档覆盖率 48%$/));
});

test("the authoring workspace says that original source is lent to the author calls, and how much was", () => {
  // Before: the page said "source-free" and "no original source" unless a repair had read some after a failed check.
  const lent = {...frozen, authoring: {...frozen.authoring, source_reference: {capabilities: 3, author_calls: 4, files: 17}}};
  const withIt = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: lent, limits}},
    {states: {...done(3), 3: "active"}, current: 3}), 2);
  const workspace = byLabel(withIt, "Authoring workspace");
  assert.equal(workspace.status, "done");
  assert.equal(workspace.value, "contract + knowledge · 6 verifier-owned files · original source lent in 4 author calls (17 files)");
  assert.equal(workspace.rule, "New repository with the contract and knowledge; no original tests or history. Each author call is lent, read-only, "
    + "the original's source of the capabilities it works on, and the files are taken back when the call ends");
  const one = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]),
    progress: {freeze: {...frozen, authoring: {...frozen.authoring, source_reference: {capabilities: 1, author_calls: 1, files: 1}}}, limits}},
    {states: {...done(3), 3: "active"}, current: 3}), 2);
  assert.match(byLabel(one, "Authoring workspace").value, / · original source lent in 1 author call \(1 file\)$/);
  // Before any author call: the same item and rule, and nothing lent yet.
  const without = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: frozen, limits}},
    {states: {...done(3), 3: "active"}, current: 3}), 2);
  const plain = byLabel(without, "Authoring workspace");
  assert.equal(plain.value, "contract + knowledge · 6 verifier-owned files");
  assert.equal(plain.rule, workspace.rule);
  // Original source in the workspace's record is no leak any more; the original's tests or history there are.
  const flagged = authoring => byLabel(flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]),
    progress: {freeze: {...frozen, authoring: {...frozen.authoring, ...authoring}}, limits}}, {states: {...done(3), 3: "active"}, current: 3}), 2),
    "Authoring workspace").status;
  assert.deepEqual([flagged({original_source_lent_read_only: true}), flagged({original_tests_copied_to_authoring: true}),
    flagged({original_history_copied_to_authoring: true})], ["done", "failed", "failed"]);
  for (const result of [withIt, without]) assert.doesNotMatch(JSON.stringify(result), /source-free|Source-free|no original source/);
  // The running call's line is the same for every job.
  const calling = rewriting();
  assert.equal(flow(calling, 3).now, "Author call 2: Behavior repair in the authoring workspace.");
  calling.progress.freeze = lent;
  assert.equal(flow(calling, 3).now, "Author call 2: Behavior repair in the authoring workspace.");
  inChinese(() => {
    const zh = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: lent, limits}},
      {states: {...done(3), 3: "active"}, current: 3}), 2);
    assert.equal(byLabel(zh, "编写工作区").value, "契约 + 知识 · 6 个验证方所有的文件 · 4 次作者调用借阅了原版源码（17 个文件）");
  });
});

test("stage 04 numbers a running author call by its own round and lists every round", () => {
  const result = flow(rewriting(), 3);
  assert.equal(byLabel(result, "Author call").label, "Author call 2");
  assert.equal(byLabel(result, "Author call").status, "active");
  assert.equal(result.now, "Author call 2: Behavior repair in the authoring workspace.");
  assert.equal(byLabel(result, "Budgets").value, "failure-driven (no call cap) · ≤ 3 optimization rounds · runner ≤ 60 min · job ≤ 120 min");
  const rows = dashboard.roundRows(result.rounds);
  assert.deepEqual(rows.map(row => [row.n, row.mode, row.author, row.decision]),
    [[1, "Initial rewrite", "exit 0 · 30 s", "Repair failed behavior"], [2, "—", "running", "—"]]);
  assert.equal(rows[0].suiteStatus, "failed");
});

test("stage 05 shows each verification gate, the advisory size and the next action", () => {
  const attempts = [{n: 1, mode: "behavior_repair", exit_code: 0, generated: 2, preserved: 3, candidate_checks: {passed: true, count: 0},
    verification: verification(4, 0, {budget_status: "unmet"}), installation: {status: "not_configured", passed: 0, total: 0},
    decision: {next_action: null, reason: "no_executed_failures", behavior_accepted: true, failed_capabilities: [], failed_checks: 0, unverified_checks: 0}}];
  const view = base({job: job("completed_with_gaps", ["queued", "refactoring", "verifying", "completed"], {result: {verification_status: "checks_passed"}}),
    progress: {freeze: frozen, limits, attempts}}, {states: {...done(5), 5: "gap"}, current: 5});
  const result = flow(view, 4);
  assert.equal(byLabel(result, "Targeted screen").status, "skipped");
  assert.equal(byLabel(result, "Full retained suite").value, "4 passed · 1 retired");
  assert.equal(byLabel(result, "Fresh installation").status, "gap");
  assert.equal(byLabel(result, "Behavior acceptance").status, "done");
  assert.equal(byLabel(result, "Token target").status, "gap");
  assert.match(byLabel(result, "Next action").value, /^Finish this job · no executed failures$/);
  assert.equal(byLabel(result, "Next action").kind, "decision");
});

test("a comparison whose record was too large to read says so in its gate and its round, and counts nothing", () => {
  // run_dashboard._unread_summary: no status, no counts, the record's size. It is the round's comparison all the same.
  const unreadable = {reason: "too_large", bytes: 301234567};
  const unread = scope => ({status: null, scope, checks: {}, budget_status: null, size: {complete: false}, ledger: {complete: false}, unreadable});
  const attempts = [{n: 1, mode: "behavior_repair", exit_code: 0, duration: 30, candidate_checks: {passed: true, count: 0},
    screen: unread("targeted"), verification: unread("full"), installation: {status: "passed", passed: 1, total: 1}, decision: null}];
  const view = base({job: job("running", ["queued", "refactoring", "verifying"]), progress: {freeze: frozen, limits, attempts}},
    {states: {...done(4), 4: "active"}, current: 4});
  const result = flow(view, 4);
  assert.deepEqual([byLabel(result, "Full retained suite").value, byLabel(result, "Full retained suite").status],
    ["record too large (301,234,567 bytes)", "gap"]);
  assert.deepEqual([byLabel(result, "Targeted screen").value, byLabel(result, "Targeted screen").status],
    ["record too large (301,234,567 bytes)", "gap"]);
  assert.equal(byLabel(result, "Token target").value, "", "no size was read");
  assert.deepEqual(dashboard.roundRows(attempts).map(row => [row.suite, row.suiteStatus]), [["record too large (301,234,567 bytes)", "gap"]]);
  inChinese(() => assert.equal(dashboard.roundRows(attempts)[0].suite, "记录过大（301,234,567 字节）"));
});

const delivered = (result, progress) => base({job: job("completed_with_gaps", ["queued", "refactoring", "verifying", "completed"], {result}),
  progress: {freeze: frozen, limits, ...progress}}, {states: {...done(5), 5: "gap"}, current: 5});
const gapsResult = {summary: "Candidate artifacts are available with verification gaps.", verification_status: "checks_passed",
  obligations_complete: true, report_site: {status: "generated"}, installation: {status: "not_configured"}, publication_status: "not_requested"};

test("stage 06 lists every success criterion and keeps publication separate", () => {
  const result = flow(delivered(gapsResult), 5);
  const outcome = result.items[0];
  assert.equal(outcome.status, "gap");
  assert.deepEqual(outcome.criteria.map(c => [c.label, c.status]), [["Behavior checks passed", "done"], ["Original baseline ready", "done"],
    ["Obligation ledger complete", "done"], ["Installation check — not configured", "skipped"]]);
  assert.equal(byLabel(result, "Source branch publication").status, "skipped");
  // An installation that ran and did not pass is a gap as every criterion that does not hold.
  const ran = flow(delivered({...gapsResult, installation: {status: "failed"}}), 5).items[0];
  assert.deepEqual(ran.criteria.map(c => [c.label, c.status])[3], ["Installation passed", "gap"]);
});

const stalled = (result, unresolved) => base({job: job("delivered_with_failures", ["queued", "refactoring", "verifying", "completed"], {result}),
  progress: {freeze: frozen, limits, unresolved}},
  {states: {...done(4), 4: "failed", 5: "gap"}, current: 5});

test("stage 06 shows what a delivery holds of the left-out original tests, the replay and what else is counted", () => {
  // Every criterion the page lists holds and original tests stay unverified: the page said "completed with gaps"
  // beside four fulfilled criteria and a rule that named no other. The left-out tests are a criterion now.
  const full = {...gapsResult, installation: {status: "passed"},
    original_checks: {summary: {checks: 1, tests: 9, public: 8, kept: 6, migrated: 1, excluded: 1, unverified: 1, public_unverified: 1}},
    original_replay: {status: "completed", summary: {public: {tests: 2, original_passed: 2, candidate_passed: 1, regressed: 1},
      coupled: {tests: 3, original_passed: 3, candidate_passed: 0, regressed: 3}, kept: {tests: 6, original_passed: 6, candidate_passed: 6, regressed: 0}}},
    assertion_values: {author_calls: 2, cases: 5, checks: 1}};
  const result = flow(delivered(full), 5);
  assert.deepEqual(result.items[0].criteria.map(c => [c.label, c.status]).slice(-2),
    [["Installation passed", "done"], ["Left-out original tests verified", "gap"]]);
  const left = byLabel(result, "Original tests left out at conversion");
  assert.equal(left.status, "gap");
  assert.equal(left.value, "9 tests · 6 criteria again · 1 migrated · 1 excluded · 1 unverified");
  const replay = byLabel(result, "Replay of the left-out tests");
  assert.equal(replay.status, "gap");
  assert.equal(replay.value, "1 of 2 public tests that pass on the original pass on the delivered code · 3 tests of private structure not judged");
  assert.equal(byLabel(result, "Assertion values given to repairs").value, "5 failing cases in 2 author calls");
  assert.equal(byLabel(flow(delivered({...full, assertion_values: {author_calls: 2, cases: 5, output_differences: 1, checks: 2}}), 5),
    "Assertion values given to repairs").value, "5 failing cases in 2 author calls · first differing output line of 1 checks");
  // Every left-out test settled: the criterion holds; a replay that was not made is said as that, and is no gap.
  const settled = flow(delivered({...full, original_checks: {summary: {...full.original_checks.summary, kept: 7, unverified: 0}},
    original_replay: {status: "skipped", reason: "disabled"}}), 5);
  assert.equal(settled.items[0].criteria.at(-1).status, "done");
  assert.equal(byLabel(settled, "Original tests left out at conversion").status, "done");
  assert.equal(byLabel(settled, "Replay of the left-out tests").status, "notrun");
  // Recovery took every public test back into acceptance: nothing public is left to replay, and the page says so.
  const recovered = flow(delivered({...full, original_replay: {status: "completed", summary: {...full.original_replay.summary,
    public: {tests: 0, original_passed: 0, candidate_passed: 0, regressed: 0}}}}), 5);
  assert.equal(byLabel(recovered, "Replay of the left-out tests").value, "No public test left acceptance · 3 tests of private structure replayed, not judged");
  assert.equal(byLabel(recovered, "Replay of the left-out tests").status, "done");
  // A replay that started no file measured nothing: said, and no "0 of 0" shown as done.
  const empty = {tests: 0, original_passed: 0, candidate_passed: 0, regressed: 0};
  const nothing = flow(delivered({...full, original_replay: {status: "completed", summary: {public: empty, coupled: empty, kept: empty, files: 0}}}), 5);
  assert.deepEqual([byLabel(nothing, "Replay of the left-out tests").status, byLabel(nothing, "Replay of the left-out tests").value], ["notrun", "No test was replayed"]);
  // Every candidate is held to the docstring examples a check runs: a result that still names such a gap (an
  // earlier job's) adds neither a criterion nor a line.
  const lost = flow(delivered({...full, docstring_examples_unverified: {checks: 1, cases: 4}}), 5);
  assert.deepEqual(lost.items[0].criteria.map(c => c.label), flow(delivered(full), 5).items[0].criteria.map(c => c.label));
  assert.equal(lost.items.some(item => /Docstring examples/.test(item.label)), false);
  // A job without left-out checks shows none of these.
  const plain = flow(delivered(gapsResult), 5);
  for (const label of ["Original tests left out at conversion", "Replay of the left-out tests", "Assertion values given to repairs"]) assert.equal(plain.items.some(item => item.label === label), false, label);
  inChinese(() => assert.equal(byLabel(flow(delivered(full), 5), "转换时被剔除的原版测试").value,
    "9 个测试 · 6 个重新成为验收标准 · 1 个已迁移 · 1 个已排除 · 1 个未验证"));
});

test("stage 06 lists the questions nobody settled and the reviewers' reports of a delivery", () => {
  // Before: the page showed a delivery's gaps and counts and nothing of what the job's own agents had said, so a
  // job whose controller had recorded that it could not settle a question read as any other delivery.
  const full = {...gapsResult, installation: {status: "passed"}};
  const unknowns = [{id: "unknown-1", status: "blocked", capabilities: ["core"], question: "Is a stored 0 kept?",
      blocker: "No frozen check observes it", evidence: ["review-2"]},
    {id: "unknown-3", status: "open", capabilities: [], question: "Is the order of keys part of the contract?", blocker: null, evidence: []}];
  const reviews = [{artifact: "review-1", findings: 2, candidate: "candidate-1", delivered_code: false},
    {artifact: "review-2", findings: 1, candidate: "candidate-2", delivered_code: true},
    {artifact: "review-3", findings: 0, candidate: "candidate-2", delivered_code: true},
    {artifact: "review-4", findings: 3, candidate: null, delivered_code: null},
    {artifact: "review-5", findings: 1, candidate: null, delivered_code: false}];
  const result = flow(delivered({...full, unknowns, reviews}), 5);
  // Every other criterion holds: the blocked question is the one that keeps the delivery from succeeded.
  assert.deepEqual(result.items[0].criteria.map(c => [c.label, c.status]).slice(-2),
    [["Installation passed", "done"], ["No question left blocked", "gap"]]);
  const questions = byLabel(result, "Questions nobody settled");
  assert.deepEqual([questions.status, questions.value], ["gap", "1 blocked · 1 open"]);
  assert.deepEqual(questions.criteria, [
    {label: "unknown-1 · blocked — Is a stored 0 kept? — blocked by: No frozen check observes it — capabilities core — evidence review-2", status: "gap"},
    {label: "unknown-3 · open — Is the order of keys part of the contract?", status: "skipped"}]);
  const reports = byLabel(result, "Reviewers' reports");
  assert.deepEqual([reports.status, reports.value], ["gap", "7 findings in 5 reports · 1 of them about the delivered code"]);
  assert.deepEqual(reports.criteria, [
    {label: "review-1 — 2 findings — about the drafts of candidate-1, not the delivered code", status: "skipped"},
    {label: "review-2 — 1 finding — about the delivered code (candidate-2)", status: "gap"},
    {label: "review-3 — 0 findings — about the delivered code (candidate-2)", status: "done"},
    {label: "review-4 — 3 findings — which drafts it read cannot be told", status: "gap"},
    {label: "review-5 — 1 finding — about drafts no candidate was saved from", status: "skipped"}]);
  // Open questions alone are notes: the criterion holds and nothing is marked as a gap. Reports without a finding
  // about the delivered code are a record, no more.
  const notes = flow(delivered({...full, unknowns: unknowns.slice(1), reviews: reviews.slice(0, 1)}), 5);
  assert.deepEqual(notes.items[0].criteria.at(-1), {label: "No question left blocked", status: "done"});
  assert.deepEqual([byLabel(notes, "Questions nobody settled").status, byLabel(notes, "Questions nobody settled").value], ["skipped", "1 open"]);
  assert.equal(byLabel(notes, "Reviewers' reports").status, "done");
  // A delivery that lists neither shows neither, and no criterion for them.
  const plain = flow(delivered(full), 5);
  assert.equal(plain.items.some(item => ["Questions nobody settled", "Reviewers' reports"].includes(item.label)), false);
  assert.equal(plain.items[0].criteria.some(c => c.label === "No question left blocked"), false);
  inChinese(() => {
    const shown = flow(delivered({...full, unknowns, reviews}), 5);
    assert.equal(shown.items[0].criteria.at(-1).label, "没有标为 blocked 而未了结的问题");
    assert.equal(byLabel(shown, "没有了结的问题").value, "1 条 blocked · 1 条 open");
    assert.equal(byLabel(shown, "审查报告").value, "5 份报告共 7 条结论 · 其中 1 条针对交付的代码");
    assert.equal(byLabel(shown, "审查报告").criteria[1].label, "review-2 — 1 条结论 — 针对交付的代码（candidate-2）");
  });
});

test("a stalled repair is delivered with every failing test and its reason listed", () => {
  const failures = [
    {check: "terminal-without-auto", capabilities: ["core"], count: 2, problem: null, tests: [
      {id: "tests/tests_tqdm.py::test_si_format", problem: "AssertionError: assert '1.0Y' in out"},
      {id: "tests/tests_tqdm.py::test_unknown_total", problem: null}]},
    {check: "terminal-output-contract", capabilities: ["core"], count: 1, tests: [], problem: "output differs from the original"}];
  const view = stalled({summary: "Repair stopped after 3 rounds without progress; 3 tests in 2 checks still fail.", verification_status: "regressed",
    stop_reason: "repair_stalled", stalled_rounds: 3, best_attempt: 4, unresolved_total: 3, unresolved_checks: 2,
    installation: {status: "passed"}, publication_status: "blocked_unresolved_failures"},
    {total: 3, tests: 2, checks: 1, checks_without_tests: 1, candidate_defects: 0, failures});
  const m = dashboard.model(view);
  assert.deepEqual(dashboard.overall(view, m), {label: "Delivered with failures", cls: "gap"});
  const result = flow(view, 5);
  assert.equal(result.items[0].status, "gap");
  const row = byLabel(result, "Unresolved failures");
  assert.equal(row.status, "failed");
  assert.equal(row.value, "2 tests in 1 check · 1 check without test names");
  assert.match(row.rule, /3 rounds without progress/);
  assert.deepEqual(row.criteria.map(c => c.label), ["tests/tests_tqdm.py::test_si_format — AssertionError: assert '1.0Y' in out",
    "tests/tests_tqdm.py::test_unknown_total", "terminal-output-contract — output differs from the original"]);
  assert.equal(byLabel(result, "Source branch publication").status, "skipped");
  inChinese(() => assert.equal(dashboard.overall(view, m).label, "已交付（有未通过测试）"));
});

test("every repair stop names its reason on the delivered failures", () => {
  // Before: only a stall was named; an attempt-limit, time or inconclusive stop read as a plain failure list.
  const failures = [{check: "suite", tests: [], problem: "timed out after 30 s (the original took 20 s)", count: 4}];
  for (const [reason, rule] of [["attempt_limit_reached", /author-attempt limit/], ["time_exhausted", /too little time left/],
    ["inconclusive_checks", /left inconclusive/], ["repair_stalled", /after 3 rounds without progress/],
    ["repair_limit_reached", /limit on behavior repairs/]]) {
    const view = stalled({stop_reason: reason, stalled_rounds: 3, unresolved_total: 4},
      {total: 4, tests: 0, checks: 0, checks_without_tests: 1, candidate_defects: 0, failures});
    assert.match(byLabel(flow(view, 5), "Unresolved failures").rule, rule, reason);
    assert.ok(Object.hasOwn(dashboard.REASONS, reason), reason);
  }
  const view = stalled({stop_reason: "time_exhausted", unresolved_total: 4}, {total: 4, failures});
  inChinese(() => assert.match(byLabel(flow(view, 5), "未解决的失败").rule, /剩余时间不足/));
  const limited = stalled({stop_reason: "repair_limit_reached", unresolved_total: 4}, {total: 4, failures});
  inChinese(() => assert.match(byLabel(flow(limited, 5), "未解决的失败").rule, /行为修复次数上限/));
});

test("a long failure list is capped on the page and points to the job result", () => {
  const tests = Array.from({length: 75}, (_, i) => ({id: "tests/t.py::test_" + i, problem: "x"}));
  const view = stalled({stop_reason: "repair_stalled", unresolved_total: 75}, {total: 75, failures: [{check: "suite", tests, count: 75}]});
  const row = byLabel(flow(view, 5), "Unresolved failures");
  assert.equal(row.criteria.length, 61);
  assert.equal(row.criteria[60].label, "… and 15 more in the job's unresolved-failures.json");
});

test("the delivered copy is shown with an upload button until it is on GitHub", () => {
  const view = copy => base({job: job("succeeded", ["queued", "refactoring", "verifying", "completed"], {result: {}}),
    progress: {freeze: frozen, limits, export: copy}}, {states: done(6), current: 5});
  const saved = flow(view({name: "tqdm-nanolized-20261109-031500", status: "saved"}), 5);
  // The page is told the folder's name and never a path of the machine: it says where the folder lies.
  assert.equal(byLabel(saved, "Local copy").value, "tqdm-nanolized-20261109-031500 · a folder next to the project's own");
  assert.deepEqual(saved.actions.map(a => [a.label, a.path]), [["Upload to GitHub", "/api/export/upload"]]);
  assert.match(saved.actions[0].confirm, /private GitHub repository named tqdm-nanolized-20261109-031500/);
  const uploaded = flow(view({status: "uploaded", name: "x", url: "https://github.com/owner/x"}), 5);
  assert.deepEqual(uploaded.actions, []);
  assert.ok(uploaded.notes.some(n => n.href === "https://github.com/owner/x" && n.label === "Open on GitHub"));
  const failed = flow(view({status: "failed", error: "disk full"}), 5);
  assert.equal(byLabel(failed, "Local copy").status, "failed");
  assert.equal(flow(view(null), 5).actions.length, 0);
});

test("the report site shows the job's own status and opens its published URL only over http(s)", () => {
  // Before: the panel linked report_site.url, which is never set, and read the status from the private record.
  const site = (status, publication) => flow(base({job: job("succeeded", ["completed"], {result: {report_site: {status, publication_status:
    publication.status, publication}}})}, {states: done(6), current: 5}), 5);
  assert.deepEqual(site("generated", {status: "published", url: "javascript:alert(1)"}).notes, []);
  const published = site("generated", {status: "published", url: "https://example.test/report/"});
  assert.deepEqual(published.notes.map(note => note.href), ["https://example.test/report/"]);
  assert.deepEqual([byLabel(published, "Report site").status, byLabel(published, "Report site").value], ["done", "generated · published"]);
  assert.deepEqual(site("generated", {status: "failed", expected_url: "https://example.test/report/"}).notes, [], "a failed build is not published");
  assert.equal(byLabel(site("failed", {status: "not_attempted"}), "Report site").status, "gap");
});

test("a restored candidate's advisory size target is the one measured on the code it restored", () => {
  /* A real run delivered a restored candidate: its last round has no comparison of its own, and stage 05 showed the
     size target as failed, with no number. */
  const size = {total_tokens: 31775, baseline_tokens: 54935, target_percent: 50, retained_percent: 57.84, complete: true};
  const attempts = [{n: 1, mode: "initial", exit_code: 0, duration: 30, verification: {status: "regressed", scope: "full", budget_status: "unmet", size, checks: []}},
    {n: 2, mode: "restore", runner_invoked: false, exit_code: 0, verification: null}];
  const ledger = {candidates: [{id: "candidate-2", current: true, reused_evidence: {verification: {artifact: "verification-3", candidate: "candidate-1"}}}],
    operations: [], rounds: [], caps: [], questions: [], flagged_checks: [], revisions: [], writes: {}};
  const ended = extra => base({job: job("delivered_with_failures", ["queued", "refactoring", "verifying", "restoring", "completed"], extra),
    progress: {freeze: frozen, limits, attempts, ...(extra ? {} : {ledger})}}, {states: {...done(4), 4: "failed", 5: "gap"}, current: 5, calls: ["initial", "restore"]});
  const target = view => flow(view, 4).items.find(entry => entry.label === "Token target (advisory)");
  assert.deepEqual([target(ended()).status, target(ended()).value], ["gap", "31,775 tokens · 57.8% of original · target 50%"]);
  // Where no record says which candidate it restored, the job's own result says its size.
  const result = {result: {size: {source_tokens: 29947, configuration_tokens: 1828, retained_percent: 57.84, target_percent: 50, target_met: false}}};
  assert.deepEqual([target(ended(result)).status, target(ended(result)).value], ["gap", "31,775 tokens · 57.8% of original · target 50%"]);
  assert.equal(target(ended({result: {size: {source_tokens: 20000, configuration_tokens: 0, retained_percent: 40, target_percent: 50, target_met: true}}})).status, "done");
});

test("restored rounds are not author calls and the repair budget names its stop rule", () => {
  const attempts = [{n: 1, mode: "initial", exit_code: 0, duration: 30}, {n: 2, mode: "behavior_repair", exit_code: 0, duration: 30},
    {n: 3, mode: "restore", runner_invoked: false}];
  const view = base({job: job("running", ["queued", "refactoring", "verifying", "repairing", "refactoring", "verifying", "restore", "restoring", "verifying"]),
    progress: {freeze: frozen, limits, attempts}}, {states: {...done(4), 4: "active"}, current: 4, calls: ["initial", "behavior_repair", "restore"]});
  const rewrite = flow(view, 3);
  assert.equal(rewrite.now, "2 author calls completed.");
  assert.match(byLabel(rewrite, "Budgets").rule, /^Repair stops after 3 rounds without fewer failing tests and the best candidate is delivered/);
  // An author call that only reviews writes no attempt of its own; it is a call all the same, as the flow draws it.
  const call = (id, role, status = "ok") => ({kind: "tool", id, tool: "run_agent", status, detail: {role}});
  const reviewed = {...view, flow: {steps: [call("op-1", "implement"), call("op-2", "repair"), call("r3-review", "reviewer"),
    call("op-4", "repair", "not_triggered"), {...call("op-5", "implement"), job: "draft"}, {kind: "tool", id: "op-6", tool: "compare_behavior", status: "ok"}]}};
  assert.equal(flow(reviewed, 3).now, "3 author calls completed.");
});

test("an adopted workspace candidate is labeled as adopted and workspace author calls are counted", () => {
  const attempts = [{n: 1, mode: "initial", runner_invoked: false, adopted: true, exit_code: 0, duration: 1}];
  const view = base({job: job("running", ["queued", "refactoring", "workspace_agents", "refactoring", "verifying"]),
    progress: {freeze: frozen, limits, attempts, counters: {author_attempts: 2, workspace_calls: 2}}},
    {states: {...done(4), 4: "active"}, current: 4, calls: ["initial"]});
  const rewrite = flow(view, 3);
  assert.equal(rewrite.now, "0 author calls completed. 2 in implementation workspaces");
  assert.match(byLabel(rewrite, "Author call 1").value, /adopted from a workspace$/);
  assert.equal(dashboard.roundRows(attempts)[0].author, "adopted");
  inChinese(() => assert.equal(dashboard.roundRows(attempts)[0].author, "采用工作区"));
});

test("candidate defects and checks without test names are listed and counted apart from tests", () => {
  const failures = [{check: "suite", tests: [{id: "t.py::a", problem: "x"}], count: 12}, {check: "crash", tests: [], problem: "segfault", count: 1},
    {check: null, tests: [], problem: "syntax error in core.py", count: 1}];
  const view = stalled({stop_reason: "repair_stalled", unresolved_total: 14},
    {total: 14, tests: 12, checks: 1, checks_without_tests: 1, candidate_defects: 1, failures});
  const row = byLabel(flow(view, 5), "Unresolved failures");
  assert.equal(row.value, "12 tests in 1 check · 1 check without test names · 1 candidate defect");
  assert.ok(row.criteria.some(c => c.label === "Candidate defect — syntax error in core.py"), JSON.stringify(row.criteria));
  inChinese(() => assert.equal(byLabel(flow(view, 5), "未解决的失败").value, "1 项检查中的 12 个测试 · 1 项检查没有测试名 · 1 个候选版本缺陷"));
});

test("stage 02 shows a selection service that stopped and long scope lists say how many are left out", () => {
  const view = base({stages: {discover: {status: "done"}, scope: {status: "active", summary: "Choose capabilities below"}},
    review: {review_id: "b".repeat(32), status: "stopped"}}, {states: {0: "done", 1: "failed"}, current: 1});
  assert.equal(dashboard.overall(view, dashboard.model(view)).label, "Needs attention");
  const result = flow(view, 1);
  assert.equal(result.now, "The selection service is stopped; restart the review to choose a scope.");
  assert.equal(byLabel(result, "Selection service").status, "failed");
  inChinese(() => assert.equal(flow(view, 1).now, "选择服务已停止；请重启审阅后再选择范围。"));
  const long = base({review: {status: "ready"}, selection: {total: 80, excluded: [], also_removed: [{id: "a", label: "A"}], also_removed_total: 51},
    job: job("running", ["queued"])}, {states: done(2), current: 1});
  assert.deepEqual(flow(long, 1).chips.find(chip => chip[0] === "Also removed"), ["Also removed", "A, +50 more"]);
});

/* A minimal document for the browser part: enough for start() to render into. */
function fakePage(views) {
  const element = () => {
    const node = {dataset: {}, style: {}, attrs: {}, children: [], loads: 0, classList: {toggle() {}}, parentElement: {classList: {toggle() {}}},
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); if (key === "src") node.loads += 1; },
      getAttribute: key => Object.hasOwn(node.attrs, key) ? node.attrs[key] : null, removeAttribute: key => { delete node.attrs[key]; },
      addEventListener: (type, listener) => { node.listeners = {...node.listeners, [type]: listener}; }};
    return node;
  };
  const elements = {}, page = {elements, poll: null, view: views};
  const document = {documentElement: {lang: "en"}, getElementById: id => elements[id] ||= element(), querySelectorAll: () => [],
    createElement: element, createElementNS: element, createTextNode: text => ({text})};
  page.win = {document, location: {hash: "", pathname: "/"}, history: {replaceState() {}}, setInterval() {}, clearInterval() {}, clearTimeout() {}, addEventListener() {},
    getComputedStyle: () => ({display: "none"}), setTimeout: next => { page.poll = next; }, fetch: async () => ({ok: true, json: async () => page.view})};
  page.text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(page.text).join("");
  return page;
}
const settle = () => new Promise(resolve => setImmediate(resolve));

test("a page without the run page's flow is not the run page: the script starts nothing there", () => {
  /* The trajectory page loads this script for the words the function graph shares with it. Before, loading it
     anywhere began to ask /api/run for a run and to draw one. */
  let asked = 0;
  const touched = [], win = {document: {documentElement: {lang: "en"}, getElementById: id => { touched.push(id); return null; }, querySelectorAll: () => []},
    fetch: async () => { asked += 1; return {ok: true, json: async () => ({})}; }, setTimeout() { asked += 1; }, setInterval() { asked += 1; }, addEventListener() { asked += 1; }};
  assert.equal(dashboard.start(win), null);
  assert.deepEqual([touched, asked], [["flow"], 0]);
});

test("the tab's words and its icon are functions the overview page shares", () => {
  /* The overview page's tab says the run's state as this page's does: both take the title and the icon from here. */
  const running = base({job: job("running", ["queued", "refactoring"])}, {states: {...done(3), 3: "active"}, current: 3});
  const state = view => dashboard.overall(view, dashboard.model(view));
  assert.deepEqual(dashboard.tabState(running, state(running)), {kind: "active", label: "Running", title: "demo · nanolize run"});
  const waiting = {...running, flow: {focus: {state: "attention", what: "submit"}}};
  assert.deepEqual(dashboard.tabState(waiting, state(waiting)), {kind: "attention", label: "Needs you", title: "Needs you · demo · nanolize run"});
  const ended = base({job: job("succeeded", ["queued", "succeeded"])}, {states: done(6), current: 5, terminal: true});
  assert.deepEqual(dashboard.tabState(ended, state(ended)), {kind: "done", label: "Succeeded", title: "Succeeded · demo · nanolize run"});
  // A view without a project names none, and one without a state is a run that prepares: never "undefined".
  assert.equal(dashboard.tabState({...running, project: undefined}, state(running)).title, "nanolize run");
  assert.deepEqual(dashboard.tabState(null, null), {kind: "idle", label: "Preparing", title: "nanolize run"});
  inChinese(() => assert.equal(dashboard.tabState(waiting, state(waiting)).title, "等你处理 · demo · nanolize 运行进度"));
  // The icon: the mark with a dot in the state's color; a state it does not know is drawn as idle.
  for (const [kind, color] of [["active", "#248FFF"], ["attention", "#FDD506"], ["done", "#76B900"], ["failed", "#E6364E"], ["idle", "#6B6E72"], ["constructor", "#6B6E72"], [undefined, "#6B6E72"]]) {
    const icon = dashboard.tabIcon(kind);
    assert.ok(icon.startsWith("data:image/svg+xml,"), String(kind));
    assert.match(decodeURIComponent(icon), new RegExp('<circle cx="17.6" cy="17.6" r="5" fill="' + color + '"'), String(kind));
  }
  // The page's masthead has the way back to the overview, in both languages.
  const html = fs.readFileSync(path.join(__dirname, "..", "src", "nanolize", "assets", "run-dashboard.html"), "utf8");
  assert.match(html, /<a class="button masthead-back" href="\/" title="Back to the overview of this run" data-i18n-attr="title" data-i18n>Overview<\/a>/);
  for (const text of ["Overview", "Back to the overview of this run"]) assert.ok(dashboard.PAGE_TEXT.includes(text) && Object.hasOwn(dashboard.ZH, text), text);
});

test("the way back to the overview is a button of the make of the overview's way here, in the same place", () => {
  /* The overview led to this page by a button at the far end of its top bar; this page led back by a small
     underlined word at the end of a row of another height, in the page's column. The two rows are now alike. */
  const asset = name => fs.readFileSync(path.join(__dirname, "..", "src", "nanolize", "assets", name), "utf8");
  const rule = (sheet, selector) => {
    const found = new RegExp("(?:^|\\n)" + selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + " \\{([^}]*)\\}").exec(sheet);
    assert.ok(found, selector);
    return Object.fromEntries(found[1].split(";").map(part => part.trim()).filter(Boolean).map(part => [part.slice(0, part.indexOf(":")).trim(), part.slice(part.indexOf(":") + 1).trim()]));
  };
  const page = asset("run-dashboard.css"), overview = asset("run-overview.css");
  assert.match(asset("run-overview.html"), /<a class="button" id="detail-link" href="\/detail">Detailed progress<\/a>/);
  // One make: what the overview's button is drawn with, this page's button is drawn with.
  const mine = rule(page, ".button"), theirs = rule(overview, ".button");
  for (const name of ["display", "align-items", "gap", "padding", "border-radius", "font-family", "font-weight", "font-size", "background", "color", "border", "text-decoration"])
    assert.equal(mine[name], theirs[name], name);
  assert.equal(rule(page, ".button:hover")["border-color"], rule(overview, ".button:hover")["border-color"]);
  // No look of its own is left to the link: it stands at the row's far end and keeps one line.
  assert.deepEqual(rule(page, ".masthead-back"), {flex: "none", "margin-left": "auto", "white-space": "nowrap"});
  // One row: the overview's height, its spacing and its gutter, and as wide as the window.
  const row = rule(page, ".masthead"), bar = rule(overview, ".ov-top");
  for (const name of ["display", "align-items", "gap", "height"]) assert.equal(row[name], bar[name], name);
  assert.equal(rule(page, ".wrap").padding.split(" ")[1], bar.padding.split(" ")[1], "the gutter");
  assert.equal(row.margin, "0 min(0px, (var(--wrap) - 100vw) / 2)");
  assert.equal(rule(page, ".wrap")["max-width"], "var(--wrap)");
});

test("the tab says what the run needs, and a question it waits for can be answered on the page", async () => {
  /* Before, the tab read "<project> · nanolize run" whether the run ran, waited for its owner or had ended, and the
     page that showed the controller's question named a command for the answer. */
  const running = base({job: job("running", ["queued", "refactoring"])}, {states: {...done(3), 3: "active"}, current: 3});
  const page = fakePage(running);
  dashboard.start(page.win);
  await settle();
  const document = page.win.document;
  assert.equal(document.title, "demo · nanolize run");
  assert.match(decodeURIComponent(page.elements.favicon.attrs.href), /fill="#248FFF"/);  // the mark, and the dot of a run at work
  // It waits for its owner: the tab says so first.
  const asked = {...job("paused", ["queued", "controller", "paused"]), job_id: "a".repeat(32), operation_contract_digest: "d".repeat(64),
    actions: ["cancel"], pause: {reason: "awaiting_clarification", awaiting: ["clarification-1"]}};
  const waiting = base({job: asked, progress: {ledger: {questions: [{id: "clarification-1", question: "Is zero a value?", waiting: true}]}},
    flow: {focus: {state: "attention", actor: "owner", stage: "verify", what: "awaiting_clarification"}}}, {states: {...done(4), 4: "paused"}, current: 4});
  page.view = waiting;
  await page.poll();
  assert.equal(document.title, "Needs you · demo · nanolize run");
  assert.match(decodeURIComponent(page.elements.favicon.attrs.href), /fill="#FDD506"/);
  // The question carries what its answer is sent with, while the job's review serves (its controls are offered).
  const ask = {path: "/api/jobs/" + asked.job_id + "/answer", id: "clarification-1",
    body: {operation_contract_digest: asked.operation_contract_digest, request_id: "clarification-1"}};
  assert.deepEqual(dashboard.pauseNeeds(waiting), [{label: "Question clarification-1", text: "Is zero a value?", ask}]);
  assert.deepEqual(dashboard.pauseNeeds({...waiting, job: {...asked, actions: []}}), [{label: "Question clarification-1", text: "Is zero a value?"}]);
  // A revision request is authorized by its owner's command, never from a page.
  const revision = {...waiting, job: {...asked, pause: {reason: "awaiting_authorization", awaiting: ["revision-request-1"]}},
    progress: {ledger: {revisions: [{id: "revision-request-1", reason: "A check is wrong", waiting: true}]}}};
  assert.deepEqual(dashboard.pauseNeeds(revision), [{label: "Revision request revision-request-1", text: "A check is wrong"}]);
  // A run that ended says how in its tab.
  page.view = base({job: job("completed_with_gaps", ["queued", "refactoring", "completed"])}, {states: {...done(5), 5: "gap"}, current: 5, terminal: true});
  await page.poll();
  assert.equal(document.title, "Completed with gaps · demo · nanolize run");
});

test("the header says how long the whole run has taken, and a running step what bounds it", async () => {
  /* Before, the page said how long the step that runs had taken and nothing of the whole run, and a step of an hour
     said nothing of how long it could still take. */
  const at = text => Date.parse(text);
  const running = base({events: [{time: "2026-11-23T08:00:00+00:00", stage: "discover", status: "active", message: ""}],
    job: {...job("running", ["queued", "refactoring"]), events: [{phase: "queued", message: "", time: "2026-11-23T08:20:00+00:00"},
      {phase: "refactoring", message: "", time: "2026-11-23T08:30:00+00:00"}]}}, {states: {...done(3), 3: "active"}, current: 3});
  assert.deepEqual(dashboard.runSpan(running, at("2026-11-23T10:05:00+00:00")), {seconds: 7500, ended: false});
  // A run that ended took until its job's last event, whenever the page is read.
  const ended = {...running, job: {...running.job, status: "succeeded"}};
  assert.deepEqual(dashboard.runSpan(ended, at("2026-11-25T00:00:00+00:00")), {seconds: 1800, ended: true});
  // A job that waits for its owner has not ended: the wait is time of the run.
  assert.deepEqual(dashboard.runSpan({...running, job: {...running.job, status: "paused"}}, at("2026-11-23T10:05:00+00:00")), {seconds: 7500, ended: false});
  // Without the host agent's records the job's own first event is the start; without any time there is nothing to say.
  assert.deepEqual(dashboard.runSpan({...running, events: []}, at("2026-11-23T08:50:00+00:00")), {seconds: 1800, ended: false});
  assert.equal(dashboard.runSpan(base(), Date.now()), null);
  assert.equal(dashboard.runSpan({events: [{time: "not a time"}], job: null}, Date.now()), null);
  assert.deepEqual([45, 600, 3599, 3600, 7500, 86400].map(dashboard.span), ["45 s", "10 min", "60 min", "1 h 00 min", "2 h 05 min", "24 h 00 min"]);
  inChinese(() => assert.equal(dashboard.span(7500), "2 小时 05 分"));
  // The header measures to the page's own clock where one is set (a page that replays a recorded moment), else to now.
  const page = fakePage(running);
  page.win.NANOLIZE_CLOCK = () => at("2026-11-23T10:05:00+00:00");
  dashboard.start(page.win);
  await settle();
  assert.match(page.text(page.elements.jobmeta), /running for 2 h 05 min/);

  // What bounds the step that runs: the knockouts' time, or one author session's.
  const now = at("2026-11-23T10:00:00+00:00");
  const stepping = (tool, extra = {}) => ({job: {status: "running", ...extra}, progress: {limits: {runner_timeout: 7200}},
    flow: {focus: {state: "active", step: 0}, steps: [{kind: "tool", tool, state: "active"}]}});
  const knocking = ends => stepping("capture_baseline", {step_progress: {tool: "capture_baseline", stage: "knockouts", knockouts: {leaves: 9, budget_ends: ends}}});
  assert.equal(dashboard.stepLimit(knocking("2026-11-23T10:45:00+00:00"), now), "the knockouts have 45 min more at most");
  assert.equal(dashboard.stepLimit(knocking("2026-11-23T09:59:00+00:00"), now), "the knockouts' time is up: what is left is not assessed");
  assert.equal(dashboard.stepLimit(knocking(undefined), now), "");
  for (const tool of ["run_agent", "run_parallel_agents"]) assert.equal(dashboard.stepLimit(stepping(tool), now), "an author session may run 2 h 00 min at most");
  // No record of the job states a limit for any other step, and a step that does not run is bound by nothing.
  for (const tool of ["compare_behavior", "design_leaf_tests", "seal_contract"]) assert.equal(dashboard.stepLimit(stepping(tool), now), "", tool);
  assert.equal(dashboard.stepLimit({...stepping("run_agent"), progress: {limits: {runner_timeout: null}}}, now), "");
  assert.equal(dashboard.stepLimit({...stepping("run_agent"), flow: {focus: {state: "ended"}, steps: []}}, now), "");
  assert.equal(dashboard.stepLimit({job: null, flow: {}}, now), "");
  // The progress of another tool's step says nothing of this one.
  assert.equal(dashboard.stepLimit(stepping("compare_behavior", {step_progress: {tool: "capture_baseline", knockouts: {budget_ends: "2026-11-23T10:45:00+00:00"}}}), now), "");
  inChinese(() => assert.equal(dashboard.stepLimit(stepping("run_agent"), now), "单个 author 会话最长 2 小时 00 分"));
});

test("a delivery whose gaps are only checks nobody configured is not shown as loudly as one that fell short", async () => {
  /* Before, a run whose every check passed and whose installation check was never configured ended under the same
     amber "Completed with gaps" as a run whose behavior checks failed. The outcome is the job's and stays. */
  const idle = delivered(gapsResult);
  assert.deepEqual(dashboard.endNote(idle), {quiet: true,
    text: "Nothing failed. Not checked, because nothing is configured for it: Installation check."});
  assert.deepEqual(dashboard.overall(idle, dashboard.model(idle)), {label: "Completed with gaps", cls: "gap", quiet: true});
  const short = delivered({...gapsResult, verification_status: "checks_failed"});
  assert.deepEqual(dashboard.endNote(short), {quiet: false, text: "Acceptance criteria not confirmed: Behavior checks passed."});
  assert.deepEqual(dashboard.overall(short, dashboard.model(short)), {label: "Completed with gaps", cls: "gap"});
  // Every other end has no such note: a job that succeeded, failed or still runs.
  for (const status of ["succeeded", "failed", "running", "delivered_with_failures"])
    assert.equal(dashboard.endNote({...idle, job: {...idle.job, status}}), null, status);
  assert.equal(dashboard.endNote({job: null}), null);
  inChinese(() => assert.equal(dashboard.endNote(idle).text, "没有失败。未检查（因为没有配置）：安装检查。"));
  // The pill of the header keeps its word and is drawn as an outline.
  const page = fakePage(idle);
  dashboard.start(page.win);
  await settle();
  assert.equal(page.elements.jobmeta.children[0].className, "pill gap quiet");
  page.view = short;
  await page.poll();
  assert.equal(page.elements.jobmeta.children[0].className, "pill gap");
});

test("the end note of a delivery with gaps reads the gaps the delivery recorded, not only the page's own criteria", async () => {
  /* A controller job's delivery names its gaps (result.acceptance.gaps, names of job_tools.acceptance.GAPS), and
     no criterion of the page stands for some of them. Before, a delivery whose preparation recipes failed beside
     the delivered candidate, with every check passing and no installation check configured, read "Nothing failed.
     Not checked, because nothing is configured for it: Installation check.", drawn lighter. */
  const recorded = (gaps, result = gapsResult) => delivered({...result, acceptance: {outcome: "incomplete", profile: "delivery", gaps, failed: false}});
  const quiet = {quiet: true, text: "Nothing failed. Not checked, because nothing is configured for it: Installation check."};
  const pill = view => dashboard.overall(view, dashboard.model(view));
  // (1) The recipes failed, the installation is not configured, every check passed: said, and not drawn lighter.
  const unprepared = recorded(["installation_not_passed", "candidate_preparation_not_passed"]);
  assert.deepEqual(dashboard.endNote(unprepared), {quiet: false, text: "Recorded by the delivery as a gap: Candidate preparation not passed."});
  assert.deepEqual(pill(unprepared), {label: "Completed with gaps", cls: "gap"});
  // (2) Only the unconfigured installation, and the list names just that gap: quiet, as it was.
  const idle = recorded(["installation_not_passed"]);
  assert.deepEqual(dashboard.endNote(idle), quiet);
  assert.deepEqual(pill(idle), {label: "Completed with gaps", cls: "gap", quiet: true});
  // (3) A result without recorded gaps (a fixed job), with gaps that are null, or whose acceptance is no object: read
  // by the criteria alone.
  for (const acceptance of [undefined, null, {}, {gaps: null}, {gaps: undefined}, "candidate_preparation_not_passed", [], 3, true])
    assert.deepEqual(dashboard.endNote(delivered({...gapsResult, acceptance})), quiet, JSON.stringify(acceptance));
  assert.deepEqual(dashboard.endNote(recorded([])), quiet);
  // The page's word for the gap, as a cap or a held delivery says it too.
  assert.equal(dashboard.GAPS.candidate_preparation_not_passed, "Candidate preparation not passed");

  // The gaps follow the criteria that do not hold, each said once: a criterion named there stands for its gaps
  // (the two of the behavior checks), and an unconfigured check is not what fell short.
  const short = recorded(["current_full_behavior_comparison_missing_or_failed", "original_retained_checks_not_passed", "installation_not_passed",
    "unstable_observations", "candidate_preparation_not_passed"], {...gapsResult, verification_status: "checks_failed"});
  assert.deepEqual(dashboard.endNote(short), {quiet: false,
    text: "Acceptance criteria not confirmed: Behavior checks passed. Recorded by the delivery as a gap: Unstable observations, Candidate preparation not passed."});
  // An installation that ran and did not pass is a criterion that does not hold: its gap is not said beside it.
  assert.deepEqual(dashboard.endNote(recorded(["installation_not_passed"], {...gapsResult, installation: {status: "failed"}})),
    {quiet: false, text: "Acceptance criteria not confirmed: Installation passed."});
  // So for every criterion: a result as a delivery writes it for the gap (job_tools.deliver) says the criterion
  // alone, and each name a criterion stands for is a gap the page has words for (a name misspelt stands for nothing).
  for (const [gap, extra, progress, said] of [
    ["original_coverage_incomplete", {}, {freeze: {...frozen, baseline: {...frozen.baseline, status: "unverified"}}}, "Original baseline ready"],
    ["behavior_obligations_incomplete", {obligations_complete: false}, {}, "Obligation ledger complete"],
    ["original_checks_not_verified", {original_checks: {summary: {tests: 5, unverified: 3}}}, {}, "Left-out original tests verified"],
    ["performance_not_preserved", {performance: {status: "failed"}}, {}, "Performance preserved"],
    // The gap of what was not measured, named by the criterion as the result names it, and a result from before
    // deliveries said their gap (no such key), which reads as it did.
    ["performance_not_measured", {performance: {status: "no_criteria", gap: "performance_not_measured"}}, {}, "Performance measured"],
    ["performance_not_measured", {performance: {status: "no_criteria"}}, {}, "Performance preserved"],
    ["unresolved_unknowns", {unknowns: [{id: "unknown-1", status: "blocked"}]}, {}, "No question left blocked"],
    ["original_coverage_incomplete", {not_criteria: {by_reason: {fails_in_scope_baseline: ["check-3"]}}}, {}, "No retained check set aside for the scope"]]) {
    const view = delivered({...gapsResult, ...extra, acceptance: {gaps: ["installation_not_passed", gap]}}, progress);
    assert.deepEqual(dashboard.endNote(view), {quiet: false, text: "Acceptance criteria not confirmed: " + said + "."}, said);
    for (const criterion of dashboard.outcomeCriteria(view, dashboard.model(view)))
      for (const name of criterion.gaps) assert.ok(Object.hasOwn(dashboard.GAPS, name), name);
  }
  // A delivery that says nothing of what the project declares was owed a measurement (its gap is null on a status that
  // is not passed): performance is no criterion of it, as for a project that declares none. A record that passed is one.
  const labels = result => dashboard.outcomeCriteria(delivered(result), dashboard.model(delivered(result))).map(criterion => criterion.label);
  assert.equal(labels({...gapsResult, performance: {status: "no_criteria", gap: null}}).includes("Performance preserved"), false);
  assert.equal(labels({...gapsResult, performance: {status: "not_measured", gap: null}}).includes("Performance preserved"), false);
  assert.equal(labels({...gapsResult, performance: {status: "passed", gap: null}}).includes("Performance preserved"), true);
  assert.equal(labels({...gapsResult, performance: {status: "no_criteria", gap: "performance_not_measured"}}).includes("Performance measured"), true);
  assert.equal(dashboard.GAPS.performance_not_measured, "Performance not measured");
  // Every criterion of the page holds and the delivery recorded a gap: before, no note at all.
  const installed = {...gapsResult, installation: {status: "passed"}};
  assert.equal(dashboard.endNote(delivered(installed)), null);
  assert.deepEqual(dashboard.endNote(recorded(["candidate_preparation_not_passed"], installed)),
    {quiet: false, text: "Recorded by the delivery as a gap: Candidate preparation not passed."});
  // A gap whose criterion holds by the page's own records is said by its name: the delivery recorded it.
  assert.deepEqual(dashboard.endNote(recorded(["installation_not_passed", "original_coverage_incomplete"])),
    {quiet: false, text: "Recorded by the delivery as a gap: Original coverage or baseline incomplete."});
  // A name the page has no words for is said as it is, and a name twice once. A name that is a property of every
  // object is a name without words as any other.
  assert.deepEqual(dashboard.endNote(recorded(["installation_not_passed", "a_gap_of_tomorrow", "a_gap_of_tomorrow", "constructor"])),
    {quiet: false, text: "Recorded by the delivery as a gap: a gap of tomorrow, constructor."});
  // An entry may be an object that names its gap, as a round's context and a held delivery give one: read by that name.
  assert.deepEqual(dashboard.endNote(recorded([{gap: "installation_not_passed", failed: false, closable: false},
    {gap: "candidate_preparation_not_passed", failed: false, closable: true}])),
    {quiet: false, text: "Recorded by the delivery as a gap: Candidate preparation not passed."});
  assert.deepEqual(dashboard.endNote(recorded([{gap: "installation_not_passed", failed: false, closable: false}])), quiet);
  // What is neither (no code, or an object without one) is a gap the page cannot read. Such a list is never quiet,
  // also where everything else in it is the unconfigured installation: the rule does not err toward "nothing failed".
  const unread = {quiet: false, text: "Recorded by the delivery as a gap: Something recorded in a form the page cannot read."};
  for (const entry of [7, null, undefined, "", " ", "Not a code", "__proto__", "a".repeat(65), {}, {gap: 3}, {gap: "Not a code"}, {name: "installation_not_passed"},
    ["installation_not_passed"], true, "Installation_not_passed", "toString", "1st_gap", "candidate-preparation-not-passed"])
    assert.deepEqual(dashboard.endNote(recorded(["installation_not_passed", entry])), unread, JSON.stringify(entry));
  // A name is a code: small letters, digits and underscores, a letter first, 64 characters at most.
  assert.deepEqual(dashboard.endNote(recorded(["a".repeat(64)], installed)),
    {quiet: false, text: "Recorded by the delivery as a gap: " + "a".repeat(64) + "."});
  assert.deepEqual(dashboard.endNote(recorded(["gap_2_of_3"], installed)), {quiet: false, text: "Recorded by the delivery as a gap: gap 2 of 3."});
  // Every criterion holds and the list holds only what the page cannot read: said, where there was no note.
  assert.deepEqual(dashboard.endNote(recorded([7], installed)), unread);
  // Gaps that are there and are no list (the name alone, an object keyed by the gap as the report's details are, a
  // number) record something the page cannot read, as an entry does: never "Nothing failed".
  for (const gaps of ["candidate_preparation_not_passed", {candidate_preparation_not_passed: {failed: false}}, 3, true, false, 0, "", {}]) {
    assert.deepEqual(dashboard.endNote(recorded(gaps)), unread, JSON.stringify(gaps));
    assert.deepEqual(pill(recorded(gaps)), {label: "Completed with gaps", cls: "gap"}, JSON.stringify(gaps));
    assert.deepEqual(flow(recorded(gaps), 5).items[0].criteria.at(-1), {label: "Something recorded in a form the page cannot read", status: "gap"}, JSON.stringify(gaps));
  }
  assert.deepEqual(dashboard.endNote(recorded([7, {gap: "x"}, null, "candidate_preparation_not_passed"])),
    {quiet: false, text: "Recorded by the delivery as a gap: x, Candidate preparation not passed, Something recorded in a form the page cannot read."});
  // Said once, however much of the record the page cannot read: the words name no number.
  assert.deepEqual(dashboard.endNote(recorded([7, null, {}, [], "Not a code"], installed)), unread);
  assert.deepEqual(pill(recorded(["installation_not_passed", 7])), {label: "Completed with gaps", cls: "gap"});
  // Every other end has no note, whatever its result lists.
  for (const status of ["succeeded", "failed", "running", "delivered_with_failures"])
    assert.equal(dashboard.endNote({...unprepared, job: {...unprepared.job, status}}), null, status);
  inChinese(() => {
    assert.equal(dashboard.endNote(unprepared).text, "交付记录为缺口的：候选版本的准备步骤没有通过。");
    assert.equal(dashboard.endNote(short).text, "还没确认的验收条件：行为检查通过。 交付记录为缺口的：观察结果不稳定、候选版本的准备步骤没有通过。");
    assert.equal(dashboard.endNote(recorded(["installation_not_passed", 7])).text, "交付记录为缺口的：以本页面读不出的形式记录的缺口。");
  });

  /* The Outcome item of stage 06, which the note leads to and whose rule says "Succeeded only when every
     criterion below holds", lists the same gaps after its criteria, each as a gap. Before, a delivery whose one
     gap has no criterion read "Completed with gaps" over criteria that all hold. */
  const outcome = view => flow(view, 5).items[0];
  const three = [{label: "Behavior checks passed", status: "done"}, {label: "Original baseline ready", status: "done"},
    {label: "Obligation ledger complete", status: "done"}];
  // The installation passed and the preparation failed: every criterion holds, and the preparation's line follows them.
  const prepared = recorded(["candidate_preparation_not_passed"], installed);
  assert.deepEqual([outcome(prepared).label, outcome(prepared).status, outcome(prepared).rule],
    ["Outcome: Completed with gaps", "gap", "Succeeded only when every criterion below holds; otherwise completed with gaps or failed"]);
  assert.deepEqual(outcome(prepared).criteria, [...three, {label: "Installation passed", status: "done"},
    {label: "Candidate preparation not passed", status: "gap"}]);
  assert.deepEqual(outcome(unprepared).criteria, [...three, {label: "Installation check — not configured", status: "skipped"},
    {label: "Candidate preparation not passed", status: "gap"}]);
  // A result without the list (a fixed job) and one whose list names only what a criterion accounts for: the item as it was.
  const before = [...three, {label: "Installation check — not configured", status: "skipped"}];
  for (const view of [delivered(gapsResult), idle, recorded([]), delivered({...gapsResult, acceptance: {gaps: null}})])
    assert.deepEqual(outcome(view), {kind: "gate", label: "Outcome: Completed with gaps", status: "gap",
      rule: "Succeeded only when every criterion below holds; otherwise completed with gaps or failed", criteria: before});
  // A gap a criterion that does not hold stands for is that criterion's line and no second one; the others follow.
  assert.deepEqual(outcome(short).criteria, [{label: "Behavior checks passed", status: "gap"}, ...three.slice(1), before[3],
    {label: "Unstable observations", status: "gap"}, {label: "Candidate preparation not passed", status: "gap"}]);
  assert.deepEqual(outcome(recorded(["installation_not_passed", 7, "a_gap_of_tomorrow"])).criteria.slice(4),
    [{label: "a gap of tomorrow", status: "gap"}, {label: "Something recorded in a form the page cannot read", status: "gap"}]);
  // The names are cut as the page cuts its other lists: twenty, then how many more, in the note and under the item,
  // and what the page cannot read after them.
  const many = n => Array.from({length: n}, (_, i) => "gap_" + (i + 1));
  const said = n => many(n).map(name => name.replaceAll("_", " "));
  const cut = (gaps, result = installed) => [dashboard.endNote(recorded(gaps, result)).text, outcome(recorded(gaps, result)).criteria.slice(4).map(line => line.label)];
  assert.deepEqual(cut(many(20)), ["Recorded by the delivery as a gap: " + said(20).join(", ") + ".", said(20)]);
  assert.deepEqual(cut(many(21)), ["Recorded by the delivery as a gap: " + said(20).join(", ") + ", +1 more.", [...said(20), "+1 more"]]);
  assert.deepEqual(cut([...many(45), 7]), ["Recorded by the delivery as a gap: " + said(20).join(", ") + ", +25 more, Something recorded in a form the page cannot read.",
    [...said(20), "+25 more", "Something recorded in a form the page cannot read"]]);
  // What a criterion that does not hold stands for is not counted among them, and a name twice is one name.
  assert.deepEqual(cut(["installation_not_passed", ...many(20), ...many(20)], gapsResult)[1], said(20));
  // So for a list that is still longer than twenty afterwards: the number is of the names left, not of the entries.
  assert.deepEqual(cut([...many(21), "installation_not_passed", ...many(22)], gapsResult),
    ["Recorded by the delivery as a gap: " + said(20).join(", ") + ", +2 more.", [...said(20), "+2 more"]]);
  // The item lists what the delivery recorded under every end that has it, not only "completed with gaps": gaps
  // that are no list have their line there too.
  for (const status of ["delivered_with_failures", "succeeded", "failed"]) {
    const view = recorded("candidate_preparation_not_passed", installed);
    assert.deepEqual(outcome({...view, job: {...view.job, status}}).criteria.at(-1),
      {label: "Something recorded in a form the page cannot read", status: "gap"}, status);
  }
  assert.deepEqual(outcome(recorded(many(21), installed)).criteria.at(-1), {label: "+1 more", status: "gap"});
  inChinese(() => assert.equal(cut(many(22))[1].at(-1), "另外 2 项"));
  // The item's lines of gaps are the ones the note says, for every view of this test.
  for (const view of [unprepared, idle, short, prepared, recorded(["installation_not_passed", "original_coverage_incomplete"]),
    recorded(["installation_not_passed", 7, {gap: "x"}]), delivered(gapsResult)]) {
    const listed = outcome(view).criteria.slice(dashboard.outcomeCriteria(view, dashboard.model(view)).length).map(line => line.label);
    const said = /Recorded by the delivery as a gap: (.*)\.$/.exec((dashboard.endNote(view) || {}).text || "");
    assert.deepEqual(listed, said ? said[1].split(", ") : []);
  }
  // A delivery with failures has no note; its Outcome lists what it recorded all the same.
  const failing = {...prepared, job: {...prepared.job, status: "delivered_with_failures"}};
  assert.deepEqual([dashboard.endNote(failing), outcome(failing).criteria.at(-1)], [null, {label: "Candidate preparation not passed", status: "gap"}]);
  // Every line of the item is a label and a status, as it was: nothing else of a criterion reaches it.
  for (const view of [unprepared, prepared, short]) for (const line of outcome(view).criteria) assert.deepEqual(Object.keys(line), ["label", "status"]);
  inChinese(() => assert.deepEqual(outcome(prepared).criteria.at(-1), {label: "候选版本的准备步骤没有通过", status: "gap"}));

  // (4) The pill of the header and the note under the page's first line (run-flow.js, which asks the page for
  // the note) follow: the page as both scripts draw it.
  const ended = {focus: {state: "ended", actor: null, stage: "deliver", what: "completed_with_gaps"}, path: {direction: null, actors: []},
    stages: [], lanes: [], steps: []};
  const all = node => [node, ...(node.children || []).flatMap(all)];
  const page = fakePage({...unprepared, flow: ended});
  page.win.NanolizeRunFlow = require("../src/nanolize/assets/run-flow.js");
  page.win.document.getElementById("flow").style.setProperty = () => {};
  const noted = () => all(page.elements.now).filter(node => /\bnow-note\b/.test(node.className || "")).map(node => [node.className, page.text(node)]);
  dashboard.start(page.win);
  await settle();
  assert.equal(page.elements.jobmeta.children[0].className, "pill gap");
  assert.deepEqual(noted(), [["now-sub now-note", "Recorded by the delivery as a gap: Candidate preparation not passed."]]);
  page.view = {...idle, flow: ended};
  await page.poll();
  assert.equal(page.elements.jobmeta.children[0].className, "pill gap quiet");
  assert.deepEqual(noted(), [["now-sub now-note quiet", quiet.text]]);
});

test("the page reloads the selection frame for a newly linked review and empties it once a job exists", async () => {
  const waiting = id => base({stages: {discover: {status: "done"}, scope: {status: "active"}}, review: {review_id: id, status: "ready"}},
    {states: {0: "done", 1: "active"}, current: 1});
  const page = fakePage(waiting("b".repeat(32)));
  dashboard.start(page.win);
  await settle();
  const frame = page.elements["select-frame"];
  assert.deepEqual([frame.getAttribute("src"), frame.loads], ["/select", 1]);
  page.view = {...waiting("b".repeat(32)), events: [{time: "t", stage: "scope", status: "active", message: "still waiting"}]};
  await page.poll();
  assert.equal(frame.loads, 1, "polling never reloads the frame");
  page.view = waiting("c".repeat(32));
  await page.poll();
  assert.equal(frame.loads, 2, "a restarted review is loaded");
  page.view = base({job: job("running", ["queued", "refactoring", "verifying", "restore", "restoring", "verifying", "repairing", "refactoring"])},
    {states: {...done(3), 3: "active", 4: "looped"}, current: 3, calls: ["initial", "restore", "behavior_repair"]});
  await page.poll();
  assert.equal(frame.getAttribute("src"), null, "the frame empties once a job exists");
});

test("the page takes its key out of the address once it is open", async () => {
  // Safety recheck (F5): the page is opened by a link that carries its key; the cookie that came with
  // it is what its requests are served for, so the key does not stay where a screenshot or the
  // history would show it. A link to a stage keeps its stage.
  for (const [search, hash, expected] of [["?key=secret", "", ["/"]], ["?key=secret", "#stage-3", ["/#stage-3"]],
                                           ["?other=1&key=secret", "", ["/"]], ["", "", []], ["?monkey=1", "", []],
                                           [undefined, "#stage-2", []]]) {
    const page = fakePage(base({}, {states: {}, current: 0})), replaced = [];
    Object.assign(page.win.location, {search, hash});
    page.win.history.replaceState = (state, title, url) => replaced.push(url);
    dashboard.start(page.win);
    await settle();
    assert.deepEqual(replaced, expected, JSON.stringify([search, hash]));
  }
});

test("the selection frame sizes its chat by the dashboard window, so fitting the frame converges", async () => {
  const page = fakePage(base({stages: {discover: {status: "done"}, scope: {status: "active"}}, review: {review_id: "b".repeat(32), status: "ready"}},
    {states: {0: "done", 1: "active"}, current: 1}));
  const listeners = {}, observers = [];
  Object.assign(page.win, {innerHeight: 700, addEventListener: (type, listener) => { listeners[type] = listener; },
    requestAnimationFrame: next => { next(); return 1; }, cancelAnimationFrame() {},
    ResizeObserver: class { constructor(callback) { observers.push(callback); } observe() {} }});
  dashboard.start(page.win);
  await settle();
  const frame = page.elements["select-frame"];
  // The embedded page as its style lays it out: a chat as tall as --nanolize-view beside the rest of the page.
  const vars = {};
  const inner = {style: {setProperty: (name, value) => { vars[name] = value; }},
    get scrollHeight() { return 1200 + (parseInt(vars["--nanolize-view"], 10) || 0); }};
  frame.contentDocument = {documentElement: inner};
  frame.listeners.load();
  assert.equal(vars["--nanolize-view"], "700px", "the dashboard window's height, not the frame's");
  assert.equal(frame.style.height, "1908px");
  observers.forEach(fit => fit());
  assert.equal(frame.style.height, "1908px", "fitting the fitted frame again changes nothing");
  page.win.innerHeight = 300;
  listeners.resize();
  assert.deepEqual([vars["--nanolize-view"], frame.style.height], ["480px", "1688px"], "a resized window refits, with a floor");
});

test("job controls are the ones the job record offers and carry the contract identity", () => {
  // The service computes them (ExecutionController.status); the run page and the selection page only show them.
  const record = actions => ({job_id: "a".repeat(32), status: "running", operation_contract_digest: "f".repeat(64), actions});
  assert.deepEqual(dashboard.jobActions(record(["cancel"])).map(action => action.label), ["Cancel run"]);
  assert.deepEqual(dashboard.jobActions(record(undefined)), []);
  const [resume] = dashboard.jobActions(record(["resume"]));
  assert.deepEqual([resume.label, resume.path, resume.body], ["Resume from the last checkpoint", "/api/jobs/" + "a".repeat(32) + "/resume",
    {operation_contract_digest: "f".repeat(64)}]);
});

test("a finished job that still needs cleanup offers it where the job is", async () => {
  const view = base({job: {...job("succeeded", ["queued", "completed"]), actions: ["cleanup"], operation_contract_digest: "f".repeat(64)}},
    {states: done(6), current: 5, terminal: true});
  const page = fakePage(view);
  dashboard.start(page.win);
  await settle();
  assert.match(page.text(page.elements["detail-main"]), /Retry cleanup/);
});

test("a poll answered after a newer one changes nothing and starts no second chain", async () => {
  const state = message => base({project: message, events: [{time: "t", stage: "discover", status: "active", message}]});
  const page = fakePage(state("before"));
  let timers = 0;
  page.win.setTimeout = next => { timers += 1; page.poll = next; };
  dashboard.start(page.win);
  await settle();
  const answers = [];
  page.win.fetch = () => new Promise(resolve => answers.push(resolve));
  const older = page.poll(), newer = page.poll();  // an action polls while a scheduled poll is in flight
  const reply = view => ({ok: true, json: async () => view});
  answers[1](reply(state("after upload")));
  await newer;
  answers[0](reply(state("stale")));
  await older;
  assert.equal(page.elements.title.textContent, "after upload");  // what the page drew last is the newer answer
  assert.equal(timers, 2, "the first poll and the newer one schedule; the stale answer does not");
});

test("a page whose service was started again asks for its link and neither reloads nor sends its key", async () => {
  // The service takes only the cookie it gave since its last start. A page that reloaded with its key would
  // hand the key to whatever answers at its address; its user opens the link again instead.
  const page = fakePage(base({}, {states: {0: "active"}, current: 0}));
  const moved = [], asked = [];
  page.win.location = {hash: "", pathname: "/", search: "?key=the-page-key", reload: () => moved.push("reload"),
    assign: url => moved.push(url), replace: url => moved.push(url)};
  page.win.history = {replaceState: (state, title, address) => { page.win.location.search = ""; moved.push("address " + address); }};
  let timers = 0;
  page.win.setTimeout = next => { timers += 1; page.poll = next; };
  dashboard.start(page.win);
  await settle();
  assert.deepEqual(moved, ["address /"], "the key leaves the address when the page has opened");
  assert.equal(page.elements.notice.hidden, true);
  page.win.fetch = async (path, options) => { asked.push(path); return {ok: false, status: 401, json: async () => ({error: "x"})}; };
  const before = timers;
  await page.poll();
  assert.equal(page.elements.notice.hidden, false);
  assert.match(page.elements.notice.textContent, /service was started again\. Open the link nanolize gave for this run once more/);
  assert.deepEqual(moved, ["address /"], "no reload, no navigation");
  assert.equal(timers, before, "and no further request is scheduled");
  assert.ok(asked.every(path => !/key=/.test(path)), JSON.stringify(asked));
  inChinese(() => assert.equal(dashboard.T("This page's service was started again. Open the link nanolize gave for this run once more. The run itself is unaffected."),
    "这个页面的服务重新启动过。请再打开一次 nanolize 为这次运行给出的链接。运行本身不受影响。"));
});

test("an action stays busy across renders and never restarts a stopped page", async () => {
  const view = message => base({job: {...job("succeeded", ["queued", "completed"]), actions: ["cleanup"],
    operation_contract_digest: "f".repeat(64)}, events: [{time: "t", stage: "discover", status: "done", message}]},
  {states: done(6), current: 5, terminal: true});
  const page = fakePage(view("first"));
  const posts = [], polls = [];
  page.win.fetch = (path, options) => {
    if (options && options.method === "POST") return new Promise(resolve => posts.push(resolve));
    polls.push(path);
    return Promise.resolve({ok: true, json: async () => page.view});
  };
  const find = node => node.listeners && node.listeners.click && /cleanup|Working/.test(page.text(node)) ? node
    : (node.children || []).map(find).find(Boolean);
  const dashboardPage = dashboard.start(page.win);
  await settle();
  find(page.elements["detail-main"]).listeners.click();
  await settle();
  page.view = view("second");
  await page.poll();  // a render replaces the button while the cleanup request is in flight
  const again = find(page.elements["detail-main"]);
  assert.equal(again.disabled, true);
  await again.listeners.click();
  assert.equal(posts.length, 1, "the replacement button sends no second request");
  dashboardPage.stop();
  const before = polls.length;
  posts[0]({ok: true, json: async () => ({})});
  await settle(); await settle();
  assert.equal(polls.length, before, "a request settling after stop() polls no more");
});

test("agent progress and job events merge newest first", () => {
  const view = base({events: [{time: "2026-11-08T05:00:00+00:00", stage: "discover", status: "done", message: "Mapped"}],
    job: job("running", ["queued", "preparing"])}, {event_stages: [1, 2]});
  assert.deepEqual(dashboard.timeline(view).map(row => [row.phase, row.stage]), [["preparing", 2], ["queued", 1], ["agent · done", 0]]);
});

test("a paused job says at the top what it needs from its owner", () => {
  const paused = (pause, progress = {}) => ({job: {...job("paused", ["queued", "controller", "paused"]), pause}, progress});
  const ledger = {questions: [{id: "clarification-1", question: "Must a stored empty string be returned as it is?", waiting: true},
    {id: "clarification-2", question: "Recorded, and not waited for", waiting: false}],
    revisions: [{id: "revision-1", reason: "Append a check of the empty string", waiting: true}]};
  // The question itself, not its id: an owner answers what they can read.
  assert.deepEqual(dashboard.pauseNeeds(paused({reason: "awaiting_clarification", awaiting: ["clarification-1"]}, {ledger})),
    [{label: "Question clarification-1", text: "Must a stored empty string be returned as it is?"}]);
  assert.deepEqual(dashboard.pauseNeeds(paused({reason: "awaiting_authorization", awaiting: ["revision-1"]}, {ledger})),
    [{label: "Revision request revision-1", text: "Append a check of the empty string"}]);
  // Any other stop is explained by the job's last event, which names what stopped it.
  const stopped = [{label: "The job's last event", text: "paused message"}];
  assert.deepEqual(dashboard.pauseNeeds(paused({reason: "runner_trial_failed", awaiting: []})), stopped);
  assert.deepEqual(dashboard.pauseNeeds(paused({reason: "awaiting_clarification", awaiting: ["clarification-9"]})), stopped, "a question no ledger holds");
  // A hold the owner asked for stopped nothing; a job that runs, and a run without a job, need nothing.
  assert.deepEqual(dashboard.pauseNeeds(paused({reason: "owner_hold", awaiting: []})), []);
  assert.deepEqual(dashboard.pauseNeeds({job: job("running", ["queued", "controller"])}), []);
  assert.deepEqual(dashboard.pauseNeeds({job: null}), []);
  inChinese(() => assert.equal(dashboard.pauseNeeds(paused({reason: "awaiting_clarification", awaiting: ["clarification-1"]}, {ledger}))[0].label, "问题 clarification-1"));
});

test("a run that delivered says at the top what it delivered", () => {
  const size = {total_tokens: 16, baseline_tokens: 3320, retained_percent: 4.819277108433735};
  const ended = status => ({job: {...job(status, ["queued", "completed"]), result: {size}},
    progress: {attempts: [{verification: verification(3, 1)}], export: {name: "demo-nanolized-20261115-171907", status: "saved"},
      ledger: {candidates: [{id: "candidate-1", selected: false, verification: verification(0, 4)},
        {id: "candidate-2", selected: true, verification: verification(4, 0)}]}}});
  assert.deepEqual(dashboard.resultFacts(ended("completed_with_gaps")), [
    {label: "Size", value: "16 tokens · 4.8% of the original's 3,320"},
    {label: "Behavior checks", value: "4 passed · 1 retired"},  // of the candidate the controller selected, not of its last
    {label: "Local copy", value: "demo-nanolized-20261115-171907", note: "a folder next to the project's own"}]);
  // The report the job generated is read at the page itself, once the page is told that it is there.
  const reported = ended("succeeded");
  reported.progress.report = {route: "/report/"};
  assert.deepEqual(dashboard.resultFacts(reported).at(-1), {label: "Report", value: "Open the report", href: "/report/"});
  assert.ok(flow({...delivered(gapsResult, {report: {route: "/report/"}})}, 5).notes.some(note => note.href === "/report/" && note.label === "Open the report"));
  assert.ok(!flow(delivered(gapsResult), 5).notes.some(note => note.href === "/report/"));
  for (const route of ["https://example.org/", "/api/run", null]) {  // nothing but the page's own route is a link
    reported.progress.report = {route};
    assert.ok(!dashboard.resultFacts(reported).some(fact => fact.href), String(route));
  }
  // A fixed job keeps no ledger and delivers its last candidate; a copy that failed is not offered as one.
  const fixed = ended("delivered_with_failures");
  delete fixed.progress.ledger;
  fixed.progress.export = {name: "demo-nanolized", status: "failed", error: "disk full"};
  assert.deepEqual(dashboard.resultFacts(fixed).map(fact => fact.label + ": " + fact.value),
    ["Size: 16 tokens · 4.8% of the original's 3,320", "Behavior checks: 3 passed · 1 failed · 1 retired"]);
  // The capabilities that had no valid test at the seal: those an author rewrote all the same apart from those
  // the delivery holds as the original's. Before, the top of a finished run said nothing of either. What is
  // kept stands under "Kept as the original's", by the reason its record gives (tests/run-dashboard-kept.test.cjs):
  // a record that gives none says so, where the page once said "carried for want of a valid test" of every one.
  const untested = ended("completed_with_gaps");
  untested.job.result.untested_capabilities = {policy: "carry", carried: ["kernels"], rewritten: ["export", "plots"]};
  assert.deepEqual(dashboard.resultFacts(untested).slice(2, 4), [
    {label: "Rewritten without a valid test", value: "export, plots", note: "an author rewrote them, and no check of the job fails when that code is wrong"},
    {label: "Kept as the original's", value: "1 capability", note: "No reason recorded: kernels; none of them verified by a check on this machine"}]);
  untested.job.result.untested_capabilities = {policy: "rewrite", carried: [], rewritten: Array.from({length: 23}, (_, n) => "leaf-" + n)};
  const many = dashboard.resultFacts(untested).filter(fact => fact.label.includes("valid test"));
  assert.equal(many.length, 1);  // nothing carried: no line for it
  assert.ok(many[0].value.endsWith("leaf-19, +3 more"), many[0].value);
  dashboard.setLocale("zh-CN");
  try {
    assert.equal(dashboard.resultFacts(untested).find(fact => fact.value.includes("leaf-0")).label, "没有有效测试却照样重写");
  } finally { dashboard.setLocale("en"); }
  // The capabilities that count as tested by the weaker knockout alone (their checks fail when what the owner's
  // preparation built is withheld; no function of them could be knocked out). They are none of the untested
  // ones, so before this line a finished run said nothing of them: only the baseline's own record did.
  const weak = ended("succeeded");
  assert.equal(dashboard.resultFacts(weak).filter(fact => fact.label.startsWith("Tested only")).length, 0);
  weak.job.result.validated_by_withheld_product = ["kernels", "ops"];
  assert.deepEqual(dashboard.resultFacts(weak).filter(fact => fact.label.startsWith("Tested only")), [
    {label: "Tested only by withholding the built product", value: "kernels, ops",
     note: "their checks need what the preparation built; nothing shows that they notice a wrong result of it"}]);
  dashboard.setLocale("zh-CN");
  try {
    assert.deepEqual(dashboard.resultFacts(weak).filter(fact => fact.value === "kernels, ops").map(fact => [fact.label, fact.note]),
      [["仅凭拿走构建产物验证", "它们的检查离不开预处理构建出的产物；没有证据表明产物算错时检查会失败"]]);
  } finally { dashboard.setLocale("en"); }
  // A run that delivered nothing has no result: its error says what happened.
  for (const status of ["failed", "cancelled", "running", "paused"]) assert.deepEqual(dashboard.resultFacts(ended(status)), [], status);
  assert.deepEqual(dashboard.resultFacts({job: null}), []);
  assert.deepEqual(dashboard.resultFacts({job: job("succeeded", ["completed"])}), [], "a record without the numbers says none");
});

test("the detail calls a tool what the catalog calls it, and by its id while no catalog is known", () => {
  const rounds = [{round: 1, outcome: "applied", tokens: 1, cached_input_tokens: 0,
    calls: [{tool: "compare_behavior", status: "ok"}, {tool: "tool_of_tomorrow", status: "blocked"}]}];
  assert.equal(dashboard.controllerRows(rounds)[0].calls, "compare_behavior, tool_of_tomorrow (blocked)");
  try {
    dashboard.useCatalog({tools: {compare_behavior: {title: "Compare with the original"}}, stages: []}, text => text.toUpperCase());
    assert.equal(dashboard.controllerRows(rounds)[0].calls, "COMPARE WITH THE ORIGINAL, tool_of_tomorrow (blocked)");
    // What answers in a catalog's place (an older server, an error page) names nothing and breaks nothing.
    for (const broken of [null, {}, {stages: {discover: {}}, tools: null}, {stages: "x", tools: 3}]) {
      dashboard.useCatalog(broken);
      assert.equal(dashboard.controllerRows(rounds)[0].calls, "compare_behavior, tool_of_tomorrow (blocked)");
    }
  } finally { dashboard.useCatalog(null); }
});

/* ------------------------------ Chinese page ------------------------------ */
const fs = require("node:fs"), path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-dashboard.js"), "utf8");
function inChinese(run) {
  assert.equal(dashboard.setLocale("zh-CN"), "zh-CN");
  try { return run(); } finally { dashboard.setLocale("en"); }
}
const slots = value => [...value.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();

test("every page string has a Chinese translation with the same slots, and none is stale", () => {
  const used = new Set([...source.matchAll(/\bT\("((?:[^"\\]|\\.)*)"/g)].map(m => JSON.parse(`"${m[1]}"`)));
  for (const value of [STAGES.map(s => s.title), Object.values(dashboard.ROLES), Object.values(dashboard.LABEL),
    Object.values(dashboard.MODES), Object.values(dashboard.DECISIONS), Object.values(dashboard.REASONS), Object.values(dashboard.STOP_RULES),
    Object.values(dashboard.JOB_STATUS), dashboard.ROUND_HEADERS, dashboard.DISCOVER_STEPS.flatMap(s => [s.label, s.rule]), dashboard.PAGE_TEXT,
    Object.keys(dashboard.ENUM_WORDS), Object.values(dashboard.GAPS), Object.values(dashboard.REQUIRE), Object.values(dashboard.EVIDENCE_KINDS),
    Object.values(dashboard.CLAIM_REASONS), Object.values(dashboard.COMMAND_REASONS), Object.values(dashboard.COMMAND_OUTCOMES),
    Object.values(dashboard.BENCHMARK_LANGUAGES),
    // why code is kept as the original's or left out, by group and by reason; why a path is suggested; what kind a candidate is
    Object.values(dashboard.KEEP_GROUP_LABELS), Object.values(dashboard.KEEP_REASONS), Object.values(dashboard.CARRY_WHY),
    Object.values(dashboard.CARRY_KINDS),
    // a pair's jobs and gates; how the check of the names between kept and rewritten code stands; the words of what a delivery lacks
    Object.values(dashboard.PAIR_JOBS), Object.values(dashboard.PAIR_GATES), Object.values(dashboard.JOIN_STATUS), Object.values(dashboard.LACK_REASONS),
    Object.values(dashboard.LACK_KINDS), Object.values(dashboard.LACK_USERS), Object.values(dashboard.LACK_STATES),
    Object.values(dashboard.LACK_MARKERS)].flat()) used.add(value);
  assert.deepEqual([...used].filter(key => !Object.hasOwn(dashboard.ZH, key)), [], "untranslated");
  assert.deepEqual(Object.keys(dashboard.ZH).filter(key => !used.has(key)), [], "stale translations");
  for (const [key, value] of Object.entries(dashboard.ZH)) assert.deepEqual(slots(value), slots(key), key);
  const nouns = new Set([...source.matchAll(/plural\([^;]*?, "([^"]+)"\)/g)].map(m => m[1]));
  assert.deepEqual([...nouns].sort(), Object.keys(dashboard.ZH_NOUNS).sort());
  for (const value of Object.values(dashboard.ZH_NOUNS)) assert.deepEqual(slots(value), ["n"]);
});

test("the locale defaults to English and only accepts the served languages", () => {
  assert.equal(dashboard.setLocale("fr"), "en");
  assert.equal(dashboard.setLocale(undefined), "en");
  assert.equal(dashboard.T("Done"), "Done");
  inChinese(() => {
    assert.equal(dashboard.T("Done"), "完成");
    assert.equal(dashboard.T("an unknown sentence"), "an unknown sentence");
    // Inserted text is never expanded again, so agent or job text cannot fill other slots.
    assert.equal(dashboard.T("Outcome: {label}", {label: "{label} $& $1"}), "结果：{label} $& $1");
  });
});

test("the Chinese page translates stage chrome, states and the scope hand-off", () => {
  const waiting = base({stages: {discover: {status: "done"}, scope: {status: "active"}},
    review: {review_id: "b".repeat(32), status: "ready", url: "http://127.0.0.1:9"}}, {states: {0: "done", 1: "active"}, current: 1});
  const submitted = base({review: {status: "ready"}, selection: {total: 4, excluded: [{id: "x", label: "Extra"}], retain_percent: 50},
    job: job("running", ["queued", "preparing"])}, {states: {...done(2), 2: "active"}, current: 2});
  inChinese(() => {
    assert.equal(dashboard.overall(waiting, dashboard.model(waiting)).label, "等待 Submit");
    assert.deepEqual(STAGES.map(s => dashboard.T(s.title)),
      ["发现", "选择范围", "冻结契约", "重写", "验证与修复", "交付"]);
    const open = flow(waiting, 1);
    assert.equal(open.now, "请在下方选择能力，然后点击 Submit & start。");
    assert.equal(byLabel(open, "选择能力").value, "在下方面板中");
    assert.equal(byLabel(open, "提交检查").kind, "gate");
    const result = flow(submitted, 1);
    assert.equal(byLabel(result, "选择能力").value, "保留 3/4");
    assert.deepEqual(result.chips, [["规模目标", "50% · 仅供参考"], ["已排除", "Extra"]]);
    assert.equal(dashboard.overall(submitted, dashboard.model(submitted)).label, "进行中");
  });
  // Switching back restores the English page exactly.
  assert.equal(dashboard.overall(waiting, dashboard.model(waiting)).label, "Waiting for Submit");
  assert.equal(byLabel(flow(submitted, 1), "Choose capabilities").value, "3 of 4 kept");
});

test("Chinese discovery keeps the agent's own wording only when it adds something", () => {
  const view = base({stages: {discover: {status: "active", steps: [{id: "env", label: "测试环境", status: "done"},
    {id: "evidence", label: "静态证据：312 个文件", status: "active"}, {id: "manifest", label: "Capability map", status: "pending"}]}, scope: {status: "pending"}}},
    {states: {0: "active"}});
  inChinese(() => {
    const result = flow(view, 0);
    assert.equal(result.now, "宿主 agent 正在梳理仓库。");
    assert.equal(byLabel(result, "测试环境").value, "");
    assert.equal(byLabel(result, "静态证据").value, "静态证据：312 个文件");
    assert.equal(byLabel(result, "能力图").value, "");
    assert.equal(byLabel(result, "结构索引").value, "可选");
    assert.equal(byLabel(result, "结构索引").rule, "由 nanolize 在该提交的副本上构建；是否过期按文件内容判断，不看提交号");
    assert.equal(byLabel(result, "绑定到索引").value, "可选");
    assert.equal(byLabel(result, "绑定到索引").rule, "在最终的清单上、规划之前：把能力之间的引用按类型计数；绑定被拒时运行照常继续、不带索引，并明确说明");
    assert.equal(byLabel(result, "就绪审计").rule, "每个选中的源码叶节点都有直接检查，至少一项输出比对，混合检查已适配");
  });
});

test("Chinese counts use measure words while job values stay as recorded", () => {
  const freezing = base({job: job("running", ["queued", "preparing", "baseline"]), progress: {freeze: {worktree: true, prepare: {passed: true, count: 0},
    readiness: {...frozen.readiness, mixed_checks: 2}}, limits}}, {states: {...done(2), 2: "active"}, current: 2});
  inChinese(() => {
    const live = flow(freezing, 2);
    assert.equal(byLabel(live, "执行就绪").value, "已覆盖 3/3 个选中叶节点 · 1 项输出比对 · 2 项混合检查");
    assert.equal(byLabel(live, "隔离 worktree").value, "分支 codex/nanolize-x");
    const rewrite = flow(rewriting(), 3);
    assert.equal(rewrite.now, "第 2 次作者调用：行为修复，在编写工作区中进行。");
    assert.equal(byLabel(rewrite, "第 2 次作者调用").status, "active");
    assert.equal(byLabel(rewrite, "预算").value, "按失败驱动（不限调用次数） · ≤ 3 轮优化 · runner ≤ 60 分钟 · job ≤ 120 分钟");
    assert.deepEqual(dashboard.roundRows(rewrite.rounds).map(row => [row.mode, row.author, row.suite, row.decision]),
      [["初次重写", "退出码 0 · 30 秒", "3 通过 · 1 失败 · 1 已退役", "修复失败的行为"], ["—", "运行中", "—", "—"]]);
    const verifying = rewriting();
    verifying.progress.attempts = [roundOne];
    const verify = flow(verifying, 4);
    assert.equal(byLabel(verify, "行为验收").value, "1 项失败检查 · 0 项未验证");
    assert.equal(byLabel(verify, "下一步").value, "修复失败的行为 · 检查失败");
    assert.equal(byLabel(verify, "token 目标").value, "1,200 token · 原版的 60.0% · 目标 50%");
  });
});

test("Chinese delivery and events keep the job's own summary and messages", () => {
  const view = delivered(gapsResult);
  view.events = [{time: "2026-11-08T05:00:00+00:00", stage: "discover", status: "done", message: ""}];
  inChinese(() => {
    const result = flow(view, 5);
    assert.equal(result.now, "Candidate artifacts are available with verification gaps.");
    assert.equal(result.items[0].label, "结果：完成但有缺口");
    assert.deepEqual(result.items[0].criteria.map(c => c.label), ["行为检查通过", "原版基线就绪", "义务台账完整", "安装检查 — 未配置"]);
    const rows = dashboard.timeline(view);
    assert.equal(rows.find(row => row.phase === "agent · done").message, "发现：完成");
    assert.equal(rows.find(row => row.phase === "queued").message, "queued message");
    assert.equal(byLabel(result, "报告站点").value, "已生成");
    assert.equal(byLabel(result, "源码分支发布").value, "codex/nanolize-x · 未请求");
  });
  // English keeps the recorded words, with underscores shown as spaces as before.
  assert.equal(byLabel(flow(view, 5), "Source branch publication").value, "codex/nanolize-x · not requested");
  assert.equal(dashboard.timeline(view).find(row => row.phase === "agent · done").message, "Discover: done");
});

test("Chinese pages translate known recorded status words and keep unknown ones verbatim", () => {
  const rounds = [{n: 1, mode: "initial", exit_code: 0, duration: 30, installation: {status: "passed", passed: 2, total: 2}},
    {n: 2, mode: "initial", exit_code: 0, duration: 30, installation: {status: "weird_state", passed: 0, total: 2}}];
  inChinese(() => {
    assert.deepEqual(dashboard.roundRows(rounds).map(row => row.install), ["通过", "weird_state"]);
    const view = base({job: job("running", ["queued", "refactoring", "verifying", "installing"]), progress: {freeze: frozen, limits, attempts: [rounds[0]]}},
      {states: {...done(4), 4: "active"}, current: 4});
    assert.equal(byLabel(flow(view, 4), "全新安装").value, "2/2 步 · 通过");
    const sealed = flow(base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]), progress: {freeze: frozen, limits}},
      {states: {...done(3), 3: "active"}, current: 3}), 2);
    assert.equal(byLabel(sealed, "验证包").value, "已导出");
    assert.equal(byLabel(sealed, "冻结封印").value, "检查点 已冻结");
  });
  assert.deepEqual(dashboard.roundRows(rounds).map(row => row.install), ["passed", "weird_state"]);
});

test("a controller job shows its rounds in the verify stage; fixed jobs show none", () => {
  const verifying = rewriting();
  verifying.progress.attempts = [roundOne];
  assert.equal(byLabel(flow(verifying, 4), "Controller"), undefined);
  verifying.progress.strategy = {name: "controller", max_rounds: 100, rounds: 2, calls: 7, fixed_steps: 1, decisions: [
    {round: 1, outcome: "applied", tools: ["prepare_environment", "capture_baseline"]},
    {round: 2, outcome: "invalid", tools: []}, {round: 3, outcome: "budget_exhausted", tools: []}]};
  const row = byLabel(flow(verifying, 4), "Controller");
  assert.equal(row.value, "Round 1: prepare_environment, capture_baseline · Round 2: invalid answer · Round 3: over budget · 2/100 rounds · 7 calls · 1 mainline steps");
  // A job that keeps a ledger lists its rounds in a table under this list: what each chose is not said twice.
  const tabled = rewriting();
  tabled.progress.attempts = [roundOne];
  tabled.progress.strategy = verifying.progress.strategy;
  tabled.progress.ledger = {head: {}, candidates: [], operations: [], questions: [], revisions: [],
    rounds: [{round: 1, outcome: "applied", calls: [{tool: "prepare_environment", status: "ok"}], tokens: 110, cached_input_tokens: 0}]};
  assert.equal(byLabel(flow(tabled, 4), "Controller").value, "2/100 rounds · 7 calls · 1 mainline steps");
  inChinese(() => assert.equal(byLabel(flow(verifying, 4), "Controller").value,
    "第 1 轮：prepare_environment, capture_baseline · 第 2 轮：回答无效 · 第 3 轮：超出预算 · 2/100 轮 · 7 次调用 · 主线 1 步"));
  /* The steps no round chose are the mainline's, as the flow heads them: before, this item counted "fixed steps" and
     said "the fixed pipeline takes the step", and a round after which the agent is asked no more read "fixed pipeline
     from here", on a page whose flow and rounds table say mainline. */
  assert.match(row.rule, /; when it cannot answer, the mainline takes the step$/);
  const asksNoMore = () => dashboard.controllerRows([{round: 4, outcome: "disabled", calls: []}])[0].answer;
  assert.equal(asksNoMore(), "mainline from here");
  inChinese(() => assert.equal(asksNoMore(), "此后走主线"));
});

test("an author call that returned is being integrated, not followed by a call that has not begun", () => {
  const rewriting = attempts => base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]),
    progress: {freeze: frozen, limits, counters: {}, attempts}}, {states: {...done(3), 3: "active"}, current: 3, calls: ["initial"]});
  const call = {n: 1, mode: "initial", runner_invoked: true, exit_code: 0, duration: 12, generated: null, preserved: null, head: null};
  const settling = flow(rewriting([call]), 3);
  assert.equal(settling.now, "Author call 1 returned; its files are being integrated.");
  assert.deepEqual([byLabel(settling, "Author call 1").status, byLabel(settling, "Integrate generated files").status], ["done", "active"]);
  // While the runner works its record has no exit code yet: that call is the one running.
  const working = flow(rewriting([{...call, exit_code: null, duration: null}]), 3);
  assert.equal(working.now, "Author call 1: Initial rewrite in the authoring workspace.");
  assert.equal(byLabel(working, "Author call 1").status, "active");
  // Integrated and still rewriting: the next call has begun.
  assert.match(flow(rewriting([{...call, generated: 2, preserved: 1, head: "abc1234def"}]), 3).now, /^Author call 2: /);
});

test("a job without preparation recipes skips the owner's prepare checks instead of waiting for them", () => {
  const freezing = prepare => base({job: job("running", ["queued", "preparing", "baseline", "refactoring"]),
    progress: {freeze: {...frozen, prepare}, limits, counters: {}, attempts: []}}, {states: {...done(3), 3: "active"}, current: 3});
  assert.equal(byLabel(flow(freezing(null), 2), "Owner prepare checks").status, "skipped");
  assert.equal(byLabel(flow(freezing({passed: true, count: 0}), 2), "Owner prepare checks").status, "done");
  const configured = base({job: job("running", ["queued", "preparing"]), progress: {freeze: {worktree: true, prepare: null},
    limits: {...limits, prepare_configured: true}, counters: {}, attempts: []}}, {states: {...done(2), 2: "active"}, current: 2});
  assert.equal(byLabel(flow(configured, 2), "Owner prepare checks").status, "active");
});

/* ------------------------------ performance acceptance ------------------------------
   An owner switch. A job that has it on has `limits.performance`, the counter
   `performance_repair_attempts`, a `performance` summary on each attempt that was measured
   (run_dashboard._performance_summary) and `result.performance` once delivered. A job without it has
   none of these, and its page is the one it always had. */
const timedLimits = {...limits, performance: {tolerance_percent: 20, max_repairs: 2}};
const slowerRun = {status: "failed", criteria: 7, passed: 5, slower: 2, error: 0, timed_out: 0, inconclusive: 0, widened: 1,
  largest_slower_percent: 43, place: "slurm", by_processor_time: 0};
const timedAttempt = (performance, decision) => ({n: 1, mode: "initial", exit_code: 0, duration: 30, generated: 2, preserved: 3,
  candidate_checks: {passed: true, count: 0}, verification: verification(4, 0), installation: {status: "passed", passed: 1, total: 1},
  ...(decision ? {decision: {behavior_accepted: true, unsafe: false, failed_capabilities: [], failed_checks: 0, unverified_checks: 0, ...decision}} : {}),
  ...(performance ? {performance} : {})});
const verifyingTimed = (attempts, phase = "verifying") => base({job: job("running", ["queued", "refactoring", "verifying", phase]),
  progress: {freeze: frozen, limits: timedLimits, attempts, counters: {performance_repair_attempts: 0}}}, {states: {...done(4), 4: "active"}, current: 4});
// What the delivery of such a job publishes (performance_evidence.public).
const slowerResult = {...gapsResult, installation: {status: "passed"},
  performance: {status: "failed", tolerance_percent: 20, repetitions: 5, benchmarks: 9, criteria: 7, passed: 5, slower: 2, error: 0,
    timed_out: 0, inconclusive: 0, widened: 1, largest_slower_percent: 43, place: "slurm", by_processor_time: 0,
    capabilities: {core: {criteria: 2, passed: 1, slower: 1, inconclusive: 0}},
    not_criteria: {total: 2, by_reason: {slowdown_not_detected: 1, too_noisy: 1}}, leaves: {measured: 4, without_criteria: 2},
    repairs: {used: 2, max: 2}, rolled_back_optimizations: 1}};

test("a comparison with the original reads as counts, whatever way it ended", () => {
  const text = dashboard.performanceText;
  assert.equal(text(slowerRun), "5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node");
  assert.equal(text({...slowerRun, status: "passed", passed: 7, slower: 0, widened: 0, largest_slower_percent: null, place: "local"}),
    "7 of 7 benchmarks within the allowed difference · where the job runs");
  // A count test whose bound was exceeded is slower without a percentage; errors and time limits fail too.
  assert.equal(text({...slowerRun, slower: 1, error: 1, timed_out: 1, inconclusive: 1, widened: 0, largest_slower_percent: null, place: "worker"}),
    "5 of 7 benchmarks within the allowed difference · 1 slower · 1 raised an error · 1 timed out · 1 inconclusive · in the job's process");
  assert.equal(text({status: "no_criteria"}), "no benchmark became a criterion");
  assert.equal(text({status: "not_measured", reason: "behavior_acceptance_pending"}), "not measured · behavior not accepted yet");
  assert.equal(text({status: "not_measured", reason: "a_reason_of_tomorrow"}), "not measured · a_reason_of_tomorrow");
  assert.equal(text(undefined), "");
  inChinese(() => {
    assert.equal(text(slowerRun), "7 个基准中 5 个在允许的差距之内 · 2 个变慢（最慢的慢了 43%） · 1 个放宽了允许的差距 · 在计算节点上测量");
    assert.equal(text({status: "not_measured", reason: "no_contract"}), "未测量 · 没有冻结的性能基准");
    assert.equal(text({status: "not_measured", reason: "design_not_run"}), "未测量 · 性能基准的设计没有运行到结束");
  });
});

test("stage 04 of a job with performance acceptance counts its performance repairs against the owner's limit", () => {
  const view = rewriting();
  view.progress.limits = timedLimits;
  view.progress.counters = {...view.progress.counters, performance_repair_attempts: 1};
  const result = flow(view, 3);
  assert.equal(byLabel(result, "Budgets").value, "failure-driven (no call cap) · ≤ 3 optimization rounds · ≤ 2 performance repairs · runner ≤ 60 min · job ≤ 120 min");
  assert.deepEqual(result.chips.map(([label, value]) => [label, value]).slice(1), [["Repairs", "0"], ["Optimizations", "0/3"], ["Performance repairs", "1/2"]]);
  // The author call of such a repair is named by its own mode.
  assert.equal(dashboard.roundRows([{n: 2, mode: "performance_repair", exit_code: 0, duration: 30}])[0].mode, "Performance repair");
  inChinese(() => assert.deepEqual(flow(view, 3).chips.at(-1), ["性能修复", "1/2"]));
});

test("stage 05 of a job with performance acceptance shows the candidate's comparison with the original", () => {
  const gate = view => byLabel(flow(view, 4), "Performance against the original");
  // Not measured yet: the gate waits, and runs while the job announces the comparison.
  assert.deepEqual([gate(verifyingTimed([timedAttempt()])).status, gate(verifyingTimed([timedAttempt()])).value], ["pending", ""]);
  assert.equal(gate(verifyingTimed([timedAttempt()], "performance")).status, "active");
  const slower = gate(verifyingTimed([timedAttempt(slowerRun)]));
  assert.deepEqual([slower.kind, slower.status, slower.value], ["gate", "gap",
    "5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node"]);
  assert.match(slower.rule, /a benchmark fails when the candidate is more than 20% slower/);
  assert.equal(gate(verifyingTimed([timedAttempt({...slowerRun, status: "passed", passed: 7, slower: 0})])).status, "done");
  assert.equal(gate(verifyingTimed([timedAttempt({status: "not_measured", reason: "behavior_acceptance_pending"})])).status, "gap", "not measured is no pass");
  // It stands after the behavior acceptance it waits for, and each round's row has it.
  const labels = flow(verifyingTimed([timedAttempt(slowerRun)]), 4).items.map(entry => entry.label);
  assert.equal(labels.indexOf("Performance against the original"), labels.indexOf("Behavior acceptance") + 1);
  const rows = dashboard.roundRows([timedAttempt(slowerRun), timedAttempt()]);
  assert.deepEqual([rows[0].performance, rows[0].performanceStatus, "performance" in rows[1]],
    ["5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node", "gap", false]);
  inChinese(() => assert.equal(byLabel(flow(verifyingTimed([timedAttempt(slowerRun)]), 4), "与原版的性能对比").value,
    "7 个基准中 5 个在允许的差距之内 · 2 个变慢（最慢的慢了 43%） · 1 个放宽了允许的差距 · 在计算节点上测量"));
});

test("a decision about performance is worded, and a restore is worded for every case only where it can be one of them", () => {
  const next = (decision, limit = timedLimits) => {
    const view = verifyingTimed([timedAttempt(slowerRun, decision)]);
    view.progress.limits = limit;
    return flow(view, 4).items.find(entry => entry.key === "next-action");
  };
  assert.equal(next({next_action: "performance_repair", reason: "retrying_performance"}).value, "Repair performance · slower than the original allows");
  assert.equal(next({next_action: null, reason: "performance_repair_limit_reached"}).value, "Finish this job · performance repair limit reached");
  assert.match(next({next_action: null, reason: "no_executed_failures"}).rule, /repair delivery › repair performance › simplify/);
  // With performance acceptance on a restore also undoes an optimization that slowed the candidate and a
  // performance repair that broke behavior; without it only an optimization is ever undone.
  assert.equal(next({next_action: "restore", reason: "restoring_accepted_candidate"}).value, "Restore the saved candidate · the last change broke what had passed");
  const plain = next({next_action: "restore", reason: "restoring_accepted_candidate"}, limits);
  assert.equal(plain.value, "Restore the saved candidate · optimization did not help");
  assert.equal(plain.rule, "Priority: restore › repair behavior › repair delivery › simplify › finish");
  inChinese(() => assert.equal(next({next_action: "performance_repair", reason: "retrying_performance"}).value, "修复性能 · 比原版慢，超出允许的幅度"));
});

test("an optimization reads as one in the author call's mode and in why it is undone", () => {
  // An optimization is an author call on an accepted candidate, which only a controller asks for. Its mode is
  // recorded as task_optimization; the page says "optimization" wherever a person reads it. No decision of the
  // repair policy asks for one: the decision after it restores the saved candidate, or goes on.
  const optimized = {n: 2, mode: "task_optimization", exit_code: 0, duration: 30,
    decision: {next_action: "restore", reason: "restoring_accepted_candidate", behavior_accepted: false, failed_capabilities: [], failed_checks: 1, unverified_checks: 0}};
  const row = dashboard.roundRows([optimized])[0];
  assert.deepEqual([row.mode, row.decision], ["Optimization", "Restore the saved candidate"]);
  assert.equal(dashboard.REASONS.restoring_accepted_candidate, "optimization did not help");
  // A decision that has an author call made again after its output was refused names that call's phase
  // (job_tools.decide), which can be an optimizing call's: without a name for it the page says "Finish this job".
  const again = {...optimized, decision: {...optimized.decision, next_action: "task_optimization", reason: "retrying_rejected_output"}};
  assert.equal(dashboard.roundRows([again])[0].decision, "Optimize the candidate");
  // Why that decision was made had no words either: the page showed the reason's id.
  assert.equal(dashboard.REASONS.retrying_rejected_output, "the author's output was refused");
  inChinese(() => {
    const zh = dashboard.roundRows([optimized, again]);
    assert.deepEqual([zh[0].mode, zh[1].decision, dashboard.T(dashboard.REASONS.restoring_accepted_candidate),
      dashboard.T(dashboard.REASONS.retrying_rejected_output)], ["优化", "优化候选版本", "优化没有改善", "作者的输出被拒绝"]);
  });
});

test("stage 06 of a job with performance acceptance says what the delivered candidate held of the original's performance", () => {
  const result = flow(delivered(slowerResult, {limits: timedLimits}), 5);
  assert.deepEqual(result.items[0].criteria.at(-1), {label: "Performance preserved", status: "gap"});
  const item = byLabel(result, "Performance against the original");
  assert.deepEqual([item.kind, item.status], ["gate", "gap"]);
  assert.equal(item.value, "5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node"
    + " · 2/2 performance repairs used · optimizations undone because they slowed the candidate: 1");
  assert.match(item.rule, /as a gap and never as a failure/);
  const held = flow(delivered({...slowerResult, performance: {...slowerResult.performance, status: "passed", passed: 7, slower: 0, widened: 0,
    largest_slower_percent: null, repairs: {used: 0, max: 2}, rolled_back_optimizations: 0}}, {limits: timedLimits}), 5);
  assert.deepEqual(held.items[0].criteria.at(-1), {label: "Performance preserved", status: "done"});
  assert.deepEqual([byLabel(held, "Performance against the original").status, byLabel(held, "Performance against the original").value],
    ["done", "7 of 7 benchmarks within the allowed difference · on a compute node"]);
  const unmeasured = flow(delivered({...slowerResult, performance: {status: "no_criteria", tolerance_percent: 20, repetitions: 5, benchmarks: 2,
    criteria: 0, repairs: {used: 0, max: 2}, rolled_back_optimizations: 0}}, {limits: timedLimits}), 5);
  assert.deepEqual([byLabel(unmeasured, "Performance against the original").status, byLabel(unmeasured, "Performance against the original").value],
    ["gap", "no benchmark became a criterion"]);
  inChinese(() => {
    const shown = flow(delivered(slowerResult, {limits: timedLimits}), 5);
    assert.equal(shown.items[0].criteria.at(-1).label, "性能已保持");
    assert.match(byLabel(shown, "与原版的性能对比").value, / · 已用 2\/2 次性能修复 · 因为让候选版本变慢而被撤销的优化：1 次$/);
  });
});

const processorNote = " · 2 judged by processor time: on that machine the seconds of equal code varied more than the tolerance, "
  + "and for those a candidate is not held to the time it waits (a sleep, a lock, the network, a child process)";

test("a comparison whose criteria the processor time decided says so where it is read in full", () => {
  // Where a machine holds processes up, the seconds of equal code differ by more than the tolerance and the
  // processor time decides a timed benchmark: a candidate is then not held to the time it waits.
  const counted = {...slowerRun, by_processor_time: 2}, line = dashboard.performanceText(slowerRun);
  assert.equal(dashboard.performanceText(counted, true), line + processorNote);
  assert.equal(byLabel(flow(verifyingTimed([timedAttempt(counted)]), 4), "Performance against the original").value, line + processorNote);
  const item = byLabel(flow(delivered({...slowerResult, performance: {...slowerResult.performance, by_processor_time: 2}}, {limits: timedLimits}), 5),
    "Performance against the original");
  assert.equal(item.value, line + processorNote + " · 2/2 performance repairs used · optimizations undone because they slowed the candidate: 1");
  // A cell of the rounds table has the counts only: the sentence stands once, in the gate above the table.
  assert.equal(dashboard.roundRows([timedAttempt(counted)])[0].performance, line);
  inChinese(() => assert.match(dashboard.performanceText(counted, true),
    / · 2 个按处理器时间判定：那台机器上同样的代码所用的秒数波动超过了容差，对这些基准不追究候选版本等待的时间（sleep、锁、网络、子进程）$/));
});

test("a comparison the seconds decided says nothing of the processor time", () => {
  const {by_processor_time, ...older} = slowerRun;
  for (const summary of [slowerRun, older, {...slowerRun, by_processor_time: null}]) {
    assert.equal(dashboard.performanceText(summary, true), dashboard.performanceText(summary));
    assert.doesNotMatch(JSON.stringify(flow(verifyingTimed([timedAttempt(summary)]), 4).items), /processor/);
  }
  // Nothing was measured: no clock decided anything.
  assert.equal(dashboard.performanceText({status: "not_measured", reason: "no_contract", by_processor_time: 3}, true), "not measured · no frozen performance benchmarks");
  // A job whose design of the benchmarks stopped: the reason is the job's own, not "no benchmark became a criterion".
  assert.equal(dashboard.performanceText({status: "not_measured", reason: "design_not_run"}, true),
    "not measured · the design of the benchmarks did not run to its end");
  assert.doesNotMatch(JSON.stringify(flow(delivered(slowerResult, {limits: timedLimits}), 5).items), /processor/);
});

/* A job measures what the project itself declares (scope "declared", the default): the delivery's
   result lists the project's claims (performance_evidence.claim_rows), and a project that declares
   none says `not_declared`, in its result and, while it runs, among its limits. A row's status
   "measured" says that a benchmark of the claim is frozen (timed on the original when the contract was
   frozen); its `compared` says whether the delivered code was measured against it. */
const claimed = [
  {id: "parse-speed", device: "cpu", status: "measured", compared: true, gpus: 0, outcome: "passed", capability: "core", kind: "statement",
    criteria: 2, source: {file: "README.md", line: 21, quote: "Parses a million rows in under a second"}, measures: "Parsing a large table."},
  {id: "train-speed", device: "gpu", status: "measured", compared: true, gpus: 1, outcome: "slower", capability: "train", kind: "statement",
    criteria: 1, claimed_gpus: 8, source: {file: "docs/speed.md", line: 7, quote: "Trains in two hours on 8 GPUs"}, measures: "One training step."},
  {id: "tokenize", device: "cpu", status: "measured", compared: true, gpus: 0, reason: "slowdown_not_detected", capability: "text",
    kind: "benchmark", criteria: 0, source: {file: "benchmarks/run.py", line: 3}, measures: "Tokenizing a corpus."},
  {id: "eval-speed", device: "gpu", status: "not_measured", gpus: 0, reason: "no_gpu_available", capability: "eval", kind: "statement",
    claimed_gpus: 2, source: {file: "README.md", line: 30, quote: "Evaluation is fast"}, measures: "One evaluation pass."}];
const claimedResult = {...slowerResult, performance: {...slowerResult.performance, scope: "declared", claims: claimed, gpu_models: ["Model A 80GB"]}};
const undeclaredResult = {...slowerResult, performance: {status: "not_declared", scope: "declared", claims: [], tolerance_percent: 20,
  repetitions: 5, benchmarks: 0, criteria: 0, not_criteria: {total: 0, by_reason: {}}, leaves: {measured: 0, without_criteria: 0},
  repairs: {used: 0, max: 2}, rolled_back_optimizations: 0}};
const undeclaredSentence = "the project declares no performance, so none was held";

/* The project's own benchmark commands (command claims): the rows a delivery's result and an attempt's summary hold
   (performance_evidence.command_rows). */
const speedNumber = {id: "perf-8", name: "tokens_per_second", direction: "higher", criterion: true, tolerance_percent: 10, max_spread_percent: 5};
const commandClaims = [
  {id: "text-speed", status: "measured", compared: true, gpus: 1, repeats: 3, criteria: 3, outcome: "slower", measures: "Tokens per second of the text benchmark.",
    numbers: [{...speedNumber, status: "slower", original: 100.5, candidate: 80.25, slower_percent: 25.2, spread_percent: 1.49, candidate_spread_percent: 2},
      {id: "perf-9", name: "first_token_ms", direction: "lower", criterion: true, tolerance_percent: 20, max_spread_percent: 10, status: "passed",
        original: 6.19, candidate: 5.5, slower_percent: -11.1, spread_percent: 8.89},
      {id: "perf-10", name: "peak_memory", direction: "lower", criterion: true, memory: true, tolerance_percent: 5, max_spread_percent: 2.5,
        status: "error", reason: "number_not_found"},
      {id: "perf-14", name: "idle_ms", direction: "lower", criterion: true, tolerance_percent: 10, max_spread_percent: 5,
        status: "error", reason: "not_positive", original: 6, candidate: 0, spread_percent: 0.5},
      {id: "perf-11", name: "vision_ms", direction: "lower", criterion: false, reason: "not_stable", tolerance_percent: 5, max_spread_percent: 2.5,
        status: "measured", original: 33.75, candidate: 33.1, slower_percent: -1.9, spread_percent: 2.9}]},
  {id: "video-speed", status: "measured", compared: false, uncompared: "no_gpu_available", gpus: 2, repeats: 3, criteria: 1,
    numbers: [{id: "perf-12", name: "frames_per_second", direction: "higher", criterion: true, tolerance_percent: 10, max_spread_percent: 5,
      original: 16.4, spread_percent: 0.7}]},
  {id: "train-speed", status: "not_measured", reason: "fails_on_original", gpus: 8, repeats: 3, criteria: 0,
    numbers: [{id: "perf-13", name: "steps_per_second", direction: "higher", criterion: false, reason: "fails_on_original"}]}];
const commandResult = {...slowerResult, performance: {...slowerResult.performance, commands: commandClaims, gpu_models: ["Model A 80GB"]}};

test("the project's own benchmark commands are listed number by number, with both sides' figures, the spread and the verdict", () => {
  const item = byLabel(flow(delivered(commandResult, {limits: timedLimits}), 5), "Performance against the original");
  assert.match(item.value, /^3 of the project's own benchmark commands · 5 of 7 benchmarks within the allowed difference · .* · GPU measurements on Model A 80GB · /);
  assert.deepEqual(item.criteria, [
    {label: "text-speed · tokens_per_second (higher is better) · original 100.5, candidate 80.25 · 25.2% worse (allowed 10%)"
      + " · the original's repeats differ by 1.49% (a criterion may by 5%) · worse than allowed", status: "gap"},
    {label: "text-speed · first_token_ms (lower is better) · original 6.19, candidate 5.5 · 11.1% better"
      + " · the original's repeats differ by 8.89% (a criterion may by 10%) · within the allowed difference", status: "done"},
    {label: "text-speed · peak_memory (lower is better) · raised an error: the command's output does not hold the number", status: "gap"},
    {label: "text-speed · idle_ms (lower is better) · original 6, candidate 0 · the original's repeats differ by 0.5% (a criterion may by 5%)"
      + " · raised an error: the figure is not a positive number", status: "gap"},
    {label: "text-speed · vision_ms (lower is better) · original 33.75, candidate 33.1 · 1.9% better"
      + " · the original's repeats differ by 2.9% (a criterion may by 2.5%) · no criterion: its repeats on the original differ by more than is allowed for a criterion",
      status: "skipped"},
    {label: "video-speed · frames_per_second (higher is better) · original 16.4 when the contract was frozen"
      + " · the original's repeats differ by 0.7% (a criterion may by 5%) · the delivered code was not measured against it: the command runs on GPUs and none could be had",
      status: "notrun"},
    {label: "train-speed · not measured: the command fails on the original", status: "notrun"}]);
  // A line is one line of ids, names and figures: the claim's sentence is not in it.
  assert.equal(JSON.stringify(item).includes("Tokens per second of the text benchmark"), false);
  // The claims of the project's documents stand before them, where a job has both.
  const both = byLabel(flow(delivered({...commandResult, performance: {...claimedResult.performance, commands: commandClaims}}, {limits: timedLimits}), 5),
    "Performance against the original");
  assert.deepEqual([both.criteria.length, both.criteria[0].label.startsWith("parse-speed"), both.criteria[4].label.startsWith("text-speed")], [11, true, true]);
  // A record of the command claims alone, of code whose behavior has gaps, says so where it is read. It is
  // information: its status is inconclusive whatever its numbers showed, so the item is a gap and never done.
  const line = dashboard.performanceText({status: "inconclusive", criteria: 1, passed: 1, place: "slurm", behavior: "not_fully_verified"});
  assert.equal(line, "1 of 1 benchmarks within the allowed difference · on a compute node"
    + " · behavior not fully verified: only the project's own benchmark commands were measured");
  assert.equal(dashboard.performanceText({status: "passed", criteria: 1, passed: 1, behavior: "verified"}), "1 of 1 benchmarks within the allowed difference");
  const labelled = byLabel(flow(delivered({...commandResult, performance: {...commandResult.performance, status: "inconclusive",
    behavior: "not_fully_verified"}}, {limits: timedLimits}), 5), "Performance against the original");
  assert.equal(labelled.status, "gap");
  assert.match(labelled.value, / · behavior not fully verified: only the project's own benchmark commands were measured/);
  // A result is the job's own record, passed on as it is: a row or a number that has not its form is not shown.
  assert.deepEqual(dashboard.commandLines({commands: [null, "text-speed", {id: 7}, {id: "Not An Id", status: "measured"},
    {id: "odd", status: "measured", compared: true, numbers: [null, {name: "Not A Name"}, {name: "n", direction: "lower", criterion: true, status: "passed",
      original: "1", candidate: 2}]}]}),
    [{label: "odd · n (lower is better) · within the allowed difference", status: "done"}]);
  for (const none of [undefined, null, {}, {commands: "text-speed"}, {commands: []}, slowerResult.performance]) assert.deepEqual(dashboard.commandLines(none), []);
  // Every reason has words of its own in both languages.
  for (const [code, words] of Object.entries(dashboard.COMMAND_REASONS)) {
    const shown = () => dashboard.commandLines({commands: [{id: "text-speed", status: "not_measured", reason: code, numbers: []}]})[0].label;
    assert.equal(shown(), "text-speed · not measured: " + words, code);
    assert.notEqual(words, code.replaceAll("_", " "), code);
    inChinese(() => assert.equal(shown(), "text-speed · 未测量：" + dashboard.ZH[words], code));
  }
  inChinese(() => {
    const shown = byLabel(flow(delivered(commandResult, {limits: timedLimits}), 5), "与原版的性能对比");
    assert.match(shown.value, /^项目自己的测速命令 3 条 · /);
    assert.deepEqual(shown.criteria.slice(0, 3).map(row => row.label), [
      "text-speed · tokens_per_second (越大越好) · 原版 100.5，候选版本 80.25 · 差了 25.2%（允许 10%） · 原版几次结果相差 1.49%（作为标准最多允许 5%） · 比允许的更差",
      "text-speed · first_token_ms (越小越好) · 原版 6.19，候选版本 5.5 · 好了 11.1% · 原版几次结果相差 8.89%（作为标准最多允许 10%） · 在允许的差距之内",
      "text-speed · peak_memory (越小越好) · 运行出错：命令的输出里找不到这个数"]);
    assert.match(dashboard.performanceText({status: "inconclusive", criteria: 1, passed: 1, behavior: "not_fully_verified"}), /行为未完全验证：只测量了项目自己的测速命令$/);
  });
});

test("stage 06 of a job that measures what the project declares lists the project's claims, one line each", () => {
  const item = byLabel(flow(delivered(claimedResult, {limits: timedLimits}), 5), "Performance against the original");
  assert.deepEqual([item.kind, item.status], ["gate", "gap"]);
  assert.equal(item.value, "3 of 4 performance claims of the project measured on the delivered code · 1 of them on a GPU · 1 of them deciding nothing"
    + " · 1 with no benchmark · 5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node"
    + " · GPU measurements on Model A 80GB · 2/2 performance repairs used · optimizations undone because they slowed the candidate: 1");
  // The id; the device with the GPUs the measurement used (one at most) against the number the project names;
  // and how it ended, or why it was not measured. Only a claim that held is done, only one that did not is a gap.
  assert.deepEqual(item.criteria, [
    {label: "parse-speed · measured on CPU with 0 GPUs · within the allowed difference", status: "done"},
    {label: "train-speed · measured on GPU with 1 GPU (the project names 8) · slower than allowed", status: "gap"},
    {label: "tokenize · measured on CPU with 0 GPUs · decides nothing: its benchmark did not get slower when its capability was made slower",
      status: "skipped"},
    {label: "eval-speed · not measured: it runs on a GPU and none could be had", status: "notrun"}]);
  // A line is one line: nothing of a claim's source or sentence stands in it.
  for (const hidden of ["README.md", "Parses a million rows", "Parsing a large table"]) assert.equal(JSON.stringify(item).includes(hidden), false, hidden);
  inChinese(() => {
    const shown = byLabel(flow(delivered(claimedResult, {limits: timedLimits}), 5), "与原版的性能对比");
    assert.match(shown.value, /^项目的 4 条性能声明中，有 3 条在交付的代码上做了测量 · 其中 1 条用了 GPU · 其中 1 条不作判定 · 1 条没有基准 · 7 个基准中 5 个在允许的差距之内 · .* · GPU 上的测量使用 Model A 80GB · 已用 2\/2 次性能修复/);
    assert.deepEqual(shown.criteria.map(line => line.label), [
      "parse-speed · 在 CPU 上测量，用了 0 个 GPU · 在允许的差距之内",
      "train-speed · 在 GPU 上测量，用了 1 个 GPU（项目自己说的是 8 个） · 比允许的更慢",
      "tokenize · 在 CPU 上测量，用了 0 个 GPU · 不作判定：它的能力被放慢后，基准并没有随之变慢",
      "eval-speed · 未测量：它要在 GPU 上运行，而当时没有可用的 GPU"]);
  });
});

test("a benchmark file of another language than Python says its language where a comparison is read in full", () => {
  // The record's benchmarks name the language of their file where it is not Python (performance_evidence): the
  // counts by language, in the gate where a comparison is read in full and never in a table's cell.
  const spoken = {...slowerRun, languages: {node: 3, cpp: 1}}, line = dashboard.performanceText(slowerRun);
  assert.equal(dashboard.performanceText(spoken, true), line + " · benchmarks written in JavaScript or TypeScript (3), C or C++ (1)");
  assert.equal(dashboard.performanceText(spoken), line);
  assert.equal(dashboard.roundRows([timedAttempt(spoken)])[0].performance, line);
  // A job on Python source names none, and a value that has not its form is not read.
  for (const languages of [undefined, null, {}, "node", ["node"], {klingon: 2}, {node: 0}, {node: "3"}, {node: 1.5}, {constructor: 1}])
    assert.equal(dashboard.performanceText({...slowerRun, languages}, true), line, JSON.stringify(languages));
  assert.equal(dashboard.performanceText({...slowerRun, languages: {rust: 2, klingon: 1, go: 1, python: 4}}, true),
    line + " · benchmarks written in Rust (2), Go (1), Python (4)");
  inChinese(() => assert.match(dashboard.performanceText(spoken, true), / · 基准所用语言：JavaScript 或 TypeScript \(3\), C 或 C\+\+ \(1\)$/));
  // A claim's line says the language of its benchmark files after where it was measured.
  const claim = {id: "claim-1", device: "cpu", status: "measured", compared: true, gpus: 0, criteria: 1, outcome: "passed", language: "node"};
  const said = row => dashboard.claimLines({claims: [row]})[0].label;
  assert.equal(said(claim), "claim-1 · measured on CPU with 0 GPUs · benchmark in JavaScript or TypeScript · within the allowed difference");
  assert.equal(said({...claim, compared: false, outcome: undefined, language: "go"}),
    "claim-1 · benchmark frozen on CPU (timed on the original when the contract was frozen) · benchmark in Go · the delivered code was not measured against it");
  for (const language of [undefined, null, 7, "klingon", "toString", ["node"]])
    assert.equal(said({...claim, language}), "claim-1 · measured on CPU with 0 GPUs · within the allowed difference", JSON.stringify(language));
  // A claim without a benchmark has no file to speak of.
  assert.equal(said({id: "claim-1", status: "not_measured", reason: "no_node_test_runner", language: "node"}),
    "claim-1 · not measured: the job has no vitest or Jest command to run a benchmark of its capability");
  inChinese(() => assert.equal(said(claim), "claim-1 · 在 CPU 上测量，用了 0 个 GPU · 基准用 JavaScript 或 TypeScript 编写 · 在允许的差距之内"));
});

test("every way a claim of the project can end has its line", () => {
  const line = claim => dashboard.claimLines({claims: [claim]})[0];
  const timed = {id: "claim-1", device: "gpu", status: "measured", compared: true, gpus: 1, criteria: 1, claimed_gpus: 8};
  assert.deepEqual(["passed", "slower", "error", "timed_out", "inconclusive"].map(outcome => [line({...timed, outcome}).label.split(" · ").at(-1),
    line({...timed, outcome}).status]), [["within the allowed difference", "done"], ["slower than allowed", "gap"], ["raised an error", "gap"],
    ["timed out", "gap"], ["inconclusive", "gap"]]);
  // A claim without a criterion decides nothing, with or without a reason.
  assert.deepEqual(line({...timed, criteria: 0}), {label: "claim-1 · measured on GPU with 1 GPU (the project names 8) · decides nothing", status: "skipped"});
  assert.deepEqual(line({...timed, criteria: 0, reason: "too_noisy"}), {status: "skipped",
    label: "claim-1 · measured on GPU with 1 GPU (the project names 8) · decides nothing: two runs of the original differed too much on its benchmark"});
  // Not measured: with why in words, with the code's words where the page has none, or without a reason.
  assert.equal(line({id: "claim-1", status: "not_measured", reason: "beyond_max_benchmarks"}).label,
    "claim-1 · not measured: the job already had as many benchmarks as its owner allows");
  assert.equal(line({id: "claim-1", status: "not_measured", reason: "a_reason_of_tomorrow"}).label, "claim-1 · not measured: a reason of tomorrow");
  for (const reason of [undefined, null, 7, "Not A Code", "pkg/secret.py"])
    assert.deepEqual(line({id: "claim-1", status: "not_measured", reason}), {label: "claim-1 · not measured", status: "notrun"}, JSON.stringify(reason));
  // A result is the job's own record, passed on as it is: a row that names no claim is not shown, and a value
  // that has not its form (the GPUs used, the GPUs named, an outcome) is not read.
  assert.deepEqual(dashboard.claimLines({claims: [null, "claim-1", {status: "measured"}, {id: 7}, {id: "Not An Id", status: "measured"}]}), []);
  assert.deepEqual(line({...timed, gpus: 8, claimed_gpus: "8", outcome: "faster"}), {label: "claim-1 · measured on GPU with 0 GPUs", status: "skipped"});
  for (const none of [undefined, null, {}, {claims: "claim-1"}, {claims: []}, slowerResult.performance]) assert.deepEqual(dashboard.claimLines(none), []);
  // Every reason has words of its own in both languages, a few and plain: none is the code read aloud.
  for (const [code, words] of Object.entries(dashboard.CLAIM_REASONS)) {
    assert.equal(line({id: "claim-1", status: "not_measured", reason: code}).label, "claim-1 · not measured: " + words, code);
    assert.notEqual(words, code.replaceAll("_", " "), code);
    inChinese(() => assert.equal(line({id: "claim-1", status: "not_measured", reason: code}).label, "claim-1 · 未测量：" + dashboard.ZH[words], code));
  }
});

test("a claim with a frozen benchmark that the delivered code was not measured against is never said to be measured", () => {
  // The delivery's comparison ran for the claims of the processor and could get no GPU: the claim of the GPU has a
  // benchmark, timed on the original when the contract was frozen, and nothing was measured on the delivered code.
  const line = claim => dashboard.claimLines({claims: [claim]})[0];
  const {outcome, ...unmeasured} = claimed[1], left = {...unmeasured, compared: false, gpus: 0, uncompared: "no_gpu_available"};
  const frozen = "train-speed · benchmark frozen on GPU (timed on the original when the contract was frozen) · the delivered code was not measured against it";
  assert.deepEqual(line(left), {label: frozen + ": no GPU could be had", status: "notrun"});
  // Without a reason; with another reason of the list, in its words; with one the page has no words for; with none that is a code.
  assert.deepEqual(line({...left, uncompared: undefined}), {label: frozen, status: "notrun"});
  assert.equal(line({...left, uncompared: "export_unavailable"}).label, frozen + ": a tree could not be exported to measure it");
  assert.equal(line({...left, uncompared: "a_reason_of_tomorrow"}).label, frozen + ": a reason of tomorrow");
  for (const none of [null, 7, "Not A Code", "pkg/secret.py"]) assert.equal(line({...left, uncompared: none}).label, frozen, JSON.stringify(none));
  // One without a criterion decides nothing either way, and says why.
  assert.deepEqual(line({...claimed[2], compared: false, uncompared: "budget_exhausted"}), {status: "notrun",
    label: "tokenize · benchmark frozen on CPU (timed on the original when the contract was frozen) · the delivered code was not measured against it: "
      + "the job's time ran out before it was measured · decides nothing: its benchmark did not get slower when its capability was made slower"});
  // A row from before rows said whether they were compared: measured where it has an outcome, else not compared.
  const {compared: first, ...older} = claimed[1], {outcome: second, ...silent} = older, {compared: third, ...idle} = claimed[2];
  assert.deepEqual(line(older), {label: "train-speed · measured on GPU with 1 GPU (the project names 8) · slower than allowed", status: "gap"});
  assert.deepEqual(line(silent), {label: frozen, status: "notrun"});
  assert.equal(line(idle).label, "tokenize · benchmark frozen on CPU (timed on the original when the contract was frozen) · "
    + "the delivered code was not measured against it · decides nothing: its benchmark did not get slower when its capability was made slower");
  // A row that says it was not compared is not, whatever stands beside it; nor one whose `compared` is no true.
  for (const compared of [false, "yes", 1, null]) assert.deepEqual(line({...claimed[1], compared}), {label: frozen, status: "notrun"}, String(compared));
  // Nothing of it says "measured on", a number of GPUs or the number the project names: none was used.
  for (const row of [left, silent, idle, {...left, claimed_gpus: 8, gpus: 1}]) assert.doesNotMatch(line(row).label, /measured on|\d+ GPUs?|names \d|\d/);
  // The item counts the three apart: measured on the delivered code, frozen and not measured on it, no benchmark.
  const item = (claims, more = {}, label = "Performance against the original") => byLabel(flow(delivered({...claimedResult,
    performance: {...claimedResult.performance, claims, ...more}}, {limits: timedLimits}), 5), label);
  const mixed = item([claimed[0], left, claimed[2], claimed[3], silent]);
  assert.match(mixed.value, /^2 of 5 performance claims of the project measured on the delivered code · 1 of them deciding nothing · 2 with a frozen benchmark not measured on the delivered code · 1 with no benchmark · 5 of 7 benchmarks within the allowed difference · /);
  assert.deepEqual(mixed.criteria.map(entry => entry.status), ["done", "notrun", "skipped", "notrun", "notrun"]);
  assert.match(item([left, silent]).value, /^0 of 2 performance claims of the project measured on the delivered code · 2 with a frozen benchmark not measured on the delivered code · 5 of 7 /);
  // Where no comparison ran nothing was measured on the delivered code, whatever the rows say: only how many
  // claims have a frozen benchmark and how many have none.
  assert.equal(item([...claimed, left], {status: "not_measured", reason: "no_contract"}).value,
    "4 of 5 performance claims of the project with a frozen benchmark, 1 with none · not measured · no frozen performance benchmarks"
    + " · 2/2 performance repairs used · optimizations undone because they slowed the candidate: 1");
  assert.match(item([...claimed, left], {status: "no_criteria"}).value,
    /^4 of 5 performance claims of the project with a frozen benchmark, 1 with none · no benchmark became a criterion · /);
  inChinese(() => {
    assert.deepEqual(line(left), {label: "train-speed · 已冻结 GPU 基准（冻结契约时在原版上计时） · 交付的代码没有对照它测量：当时没有可用的 GPU", status: "notrun"});
    assert.equal(line(silent).label, "train-speed · 已冻结 GPU 基准（冻结契约时在原版上计时） · 交付的代码没有对照它测量");
    assert.match(item([claimed[0], left, claimed[2], claimed[3], silent], {}, "与原版的性能对比").value,
      /^项目的 5 条性能声明中，有 2 条在交付的代码上做了测量 · 其中 1 条不作判定 · 2 条有冻结的基准，但没有在交付的代码上测量 · 1 条没有基准 · /);
    assert.match(item([...claimed, left], {status: "not_measured", reason: "no_contract"}, "与原版的性能对比").value,
      /^项目的 5 条性能声明中，4 条有冻结的基准，1 条没有 · 未测量 · /);
  });
});

/* What a delivery's result says of its gap of performance (`gap`: null, or the name of one of the two gaps;
   performance_evidence.gap), and what each claim's row says of how the job measures it (`way`, with the `command`
   claim it names) and of whether it was owed no measurement (`excused`: the plan said before the job was submitted
   that it would not be measured, for a reason that excuses it). A result from before has none of these keys. */
const excusedClaims = [
  {id: "kept-claim", device: "cpu", status: "not_measured", way: "none", excused: true, gpus: 0, reason: "kept_as_original", capability: "kept"},
  {id: "left-out-claim", device: "cpu", status: "not_measured", way: "none", excused: true, gpus: 0, reason: "capability_not_selected", capability: "extra"}];
const unowedPerformance = {status: "no_criteria", gap: null, tolerance_percent: 20, repetitions: 5, benchmarks: 0, criteria: 0, scope: "declared",
  claims: excusedClaims, not_criteria: {total: 0, by_reason: {}}, leaves: {measured: 0, without_criteria: 0}, repairs: {used: 0, max: 2},
  rolled_back_optimizations: 0};
// A delivery whose every other criterion holds, so that only performance can make it one with gaps; and a job that succeeded.
const soundResult = {...gapsResult, installation: {status: "passed"}};
const succeeded = result => base({job: job("succeeded", ["queued", "refactoring", "verifying", "completed"], {result}),
  progress: {freeze: frozen, limits: timedLimits}}, {states: done(6), current: 5});
const slowerRule = "The delivered candidate was measured against the original on the frozen benchmarks; one that keeps the behavior and is "
  + "slower than the owner allows is delivered with that said, as a gap and never as a failure";

test("a delivery that owed no measurement of performance is neither done nor a gap, and says so in the report's words", () => {
  /* Before, a job that succeeded because nothing of what its project declares was owed a measurement drew its
     Performance item as a gap, under the rule of a delivery that is slower and with "no benchmark became a
     criterion": the picture of a delivery that has the gap of what was not measured. */
  const gate = view => byLabel(flow(view, 5), "Performance against the original");
  const said = "none of the project's performance claims was to be measured against the delivered code · no gap of the delivery";
  const lines = [{label: "kept-claim · not measured, said before the job was submitted: the job keeps the code of its capability as the original has it", status: "notrun"},
    {label: "left-out-claim · not measured, said before the job was submitted: its capability is not a selected leaf of this job", status: "notrun"}];
  // Nothing was measured, whichever way the record says so: no criterion, no record bound, a record that says why none.
  for (const more of [{}, {status: "not_measured"}, {status: "not_measured", reason: "no_contract"}, {status: "not_measured", reason: "behavior_acceptance_pending"}]) {
    const view = succeeded({...soundResult, performance: {...unowedPerformance, ...more}}), item = gate(view);
    assert.deepEqual(Object.keys(item), ["kind", "label", "status", "stays", "value", "rule", "criteria"], JSON.stringify(more));
    assert.deepEqual([item.kind, item.status, item.stays, item.value], ["gate", "skipped", true, said], JSON.stringify(more));
    assert.equal(item.rule, "Each claim is one the plan said before the job was submitted would not be measured, because nothing of it is to be "
      + "measured in this job or the job has no way to measure it: nothing was owed a measurement, which is neither a pass nor a gap, and the page "
      + "claims nothing about performance");
    // Each claim stands under it with its reason, and performance is no criterion of the outcome.
    assert.deepEqual(item.criteria, lines);
    assert.equal(flow(view, 5).items[0].criteria.some(line => /[Pp]erformance/.test(line.label)), false);
    assert.equal(dashboard.endNote(view), null);
    // Not the words of a delivery that was measured, is slower or has a gap.
    assert.doesNotMatch(item.value + " " + item.rule, /never as a failure|no benchmark became a criterion|frozen benchmark|slower|not measured ·/);
  }
  // So for a delivery that has another gap: its Performance item is none, and the gap it recorded is said alone.
  const other = delivered({...soundResult, performance: unowedPerformance, acceptance: {gaps: ["code_size_not_measured"]}}, {limits: timedLimits});
  assert.deepEqual([gate(other).status, gate(other).value], ["skipped", said]);
  assert.deepEqual(dashboard.endNote(other), {quiet: false, text: "Recorded by the delivery as a gap: Code size not measured."});
  // What the job spent is said beside it where it spent any.
  assert.equal(gate(succeeded({...soundResult, performance: {...unowedPerformance, repairs: {used: 1, max: 2}, rolled_back_optimizations: 2}})).value,
    said + " · 1/2 performance repairs used · optimizations undone because they slowed the candidate: 2");
  // A delivery that names the gap of what was not measured is a gap, with the counts it always had.
  const owing = gate(delivered({...soundResult, performance: {...unowedPerformance, gap: "performance_not_measured"}}, {limits: timedLimits}));
  const unmeasuredRule = "Something the project declares was to be measured against the delivered code and was not, or its measurement "
    + "decided nothing: the candidate is delivered with that said, as a gap and never as a failure";
  assert.deepEqual([owing.status, owing.stays, owing.value, owing.rule], ["gap", undefined,
    "0 of 2 performance claims of the project with a frozen benchmark, 2 with none · no benchmark became a criterion", unmeasuredRule]);
  // The rule of a candidate that is slower stays where the result names that gap, and where it names none (a
  // result from before deliveries said their gap).
  const {gap: nothingOwed, ...before} = unowedPerformance;
  assert.equal(nothingOwed, null);
  for (const performance of [{...before, gap: "performance_not_preserved"}, before])
    assert.equal(gate(delivered({...soundResult, performance}, {limits: timedLimits})).rule, slowerRule, String(performance.gap));
  inChinese(() => assert.ok(flow(delivered({...soundResult, performance: {...unowedPerformance, gap: "performance_not_measured"}}, {limits: timedLimits}), 5)
    .items.some(entry => entry.rule === "项目声明的性能中有本该在交付的代码上测量的内容，却没有测量，或者测量没能得出结论：候选版本照样交付并如实说明，算作缺口，绝不算失败")));
  /* A candidate's own comparison (a gate of the round, a row of the attempts and of the candidates) says the same of
     a job that owed nothing: the server gives such a summary the gap it leaves (run_dashboard._owed). Before, each
     of them read "gap · no benchmark became a criterion" in a job whose delivery then succeeded. */
  const unowed = "none of the project's performance claims was to be measured against this candidate";
  for (const summary of [{status: "no_criteria", gap: null}, {status: "not_measured", reason: "no_contract", gap: null}]) {
    assert.deepEqual([dashboard.performanceText(summary), dashboard.performanceText(summary, true)], [unowed, unowed]);
    inChinese(() => assert.equal(dashboard.performanceText(summary), "项目的性能声明没有一条需要在这个候选版本上测量"));
  }
  // A summary without the key, one that names a gap, and a comparison that ran read as they did.
  assert.equal(dashboard.performanceText({status: "no_criteria"}), "no benchmark became a criterion");
  assert.equal(dashboard.performanceText({status: "no_criteria", gap: "performance_not_measured"}), "no benchmark became a criterion");
  assert.equal(dashboard.performanceText({status: "not_measured", reason: "no_contract", gap: "performance_not_measured"}),
    "not measured · no frozen performance benchmarks");
  assert.equal(dashboard.performanceText({status: "passed", criteria: 1, passed: 1, gap: null}), "1 of 1 benchmarks within the allowed difference");
  // A comparison that ran is read by its status whatever stands beside it: one that failed, or decided nothing, is
  // never "nothing owed", and stays a criterion of the outcome; one that passed is done.
  const ran = {...slowerResult.performance, scope: "declared", claims: [claimed[0]], gap: null};
  for (const status of ["failed", "inconclusive"]) {
    const view = delivered({...soundResult, performance: {...ran, status}}, {limits: timedLimits});
    assert.deepEqual([gate(view).status, gate(view).rule], ["gap", slowerRule], status);
    assert.deepEqual(flow(view, 5).items[0].criteria.at(-1), {label: "Performance preserved", status: "gap"}, status);
  }
  const held = succeeded({...soundResult, performance: {...ran, status: "passed", passed: 7, slower: 0}});
  assert.deepEqual([gate(held).status, flow(held, 5).items[0].criteria.at(-1)], ["done", {label: "Performance preserved", status: "done"}]);
  // Only null says it: a gap that is absent, or anything else, does not.
  for (const gap of [undefined, false, 0, "", "none"])
    assert.equal(gate(delivered({...soundResult, performance: {...unowedPerformance, gap}}, {limits: timedLimits})).status, "gap", String(gap));
  inChinese(() => {
    const shown = byLabel(flow(succeeded({...soundResult, performance: unowedPerformance}), 5), "与原版的性能对比");
    assert.deepEqual([shown.status, shown.value], ["skipped", "项目的性能声明没有一条需要在交付的代码上测量 · 不算交付的缺口"]);
    assert.equal(shown.rule, "每条声明都是提交 job 之前计划就已说明不会测量的：要么它在这个 job 里没有需要测量的内容，要么 job 没有办法测量它；"
      + "没有哪一条欠一次测量，这既不算通过，也不算缺口，本页面也不对性能作任何断言");
    assert.deepEqual(shown.criteria.map(line => line.label), ["kept-claim · 未测量，提交 job 之前就已说明：这个 job 把它的能力的代码按原版原样保留",
      "left-out-claim · 未测量，提交 job 之前就已说明：它的能力不是这个 job 选中的叶节点"]);
    assert.equal(flow(succeeded({...soundResult, performance: unowedPerformance}), 5).items[0].criteria.some(line => /性能/.test(line.label)), false);
  });
});

test("the criterion of performance is named by the gap the delivery's result names", () => {
  /* Before, a delivery whose gap is that something was owed a measurement and got none read "Acceptance criteria not confirmed:
     Performance preserved", the words of the other gap: nothing of it ran slower. */
  const view = (performance, gaps) => delivered({...soundResult, performance, ...(gaps ? {acceptance: {gaps}} : {})}, {limits: timedLimits});
  const criterion = performance => flow(view(performance), 5).items[0].criteria.at(-1);
  for (const status of ["no_criteria", "not_measured", "inconclusive"]) {
    const unmeasured = {status, gap: "performance_not_measured"};
    assert.deepEqual(criterion(unmeasured), {label: "Performance measured", status: "gap"}, status);
    // The criterion stands for the gap the delivery recorded: the note says it once, by the criterion.
    assert.deepEqual(dashboard.endNote(view(unmeasured, ["performance_not_measured"])), {quiet: false, text: "Acceptance criteria not confirmed: Performance measured."}, status);
  }
  const slower = {status: "failed", gap: "performance_not_preserved"};
  assert.deepEqual(criterion(slower), {label: "Performance preserved", status: "gap"});
  assert.deepEqual(dashboard.endNote(view(slower, ["performance_not_preserved"])), {quiet: false, text: "Acceptance criteria not confirmed: Performance preserved."});
  assert.deepEqual(criterion({status: "passed", gap: null}), {label: "Performance preserved", status: "done"});
  // A result from before deliveries said their gap names none: the criterion reads as it always did, whatever the status.
  for (const status of ["no_criteria", "not_measured", "inconclusive", "failed"]) {
    assert.deepEqual(criterion({status}), {label: "Performance preserved", status: "gap"}, status);
    assert.deepEqual(dashboard.endNote(view({status}, ["performance_not_preserved"])), {quiet: false, text: "Acceptance criteria not confirmed: Performance preserved."}, status);
  }
  // A name that is none of the two is not read as one.
  for (const gap of ["performance", "Performance not measured", 7, true, {}])
    assert.equal(criterion({status: "no_criteria", gap}).label, "Performance preserved", JSON.stringify(gap));
  inChinese(() => {
    assert.deepEqual(criterion({status: "no_criteria", gap: "performance_not_measured"}), {label: "性能已测量", status: "gap"});
    assert.equal(dashboard.endNote(view({status: "no_criteria", gap: "performance_not_measured"}, ["performance_not_measured"])).text, "还没确认的验收条件：性能已测量。");
    assert.equal(criterion({status: "no_criteria"}).label, "性能已保持");
    // The gap's own word, where a seal or a round names it: "测量", as the page says it everywhere else.
    assert.equal(dashboard.T(dashboard.GAPS.performance_not_measured), "性能未测量");
  });
});

test("a claim's line says how the job measures it, and tells a claim that was owed no measurement from one the delivery owes", () => {
  /* Before, a claim measured by the project's own command read exactly like one measured by a designed benchmark,
     a claim whose command was not measured did not name the command, and two claims with one reason, one the plan
     left before the job was submitted and one the delivery owes, read the same. */
  const line = claim => dashboard.claimLines({claims: [claim]})[0];
  const timed = {id: "claim-1", device: "cpu", status: "measured", compared: true, gpus: 0, criteria: 1, outcome: "passed"};
  // Measured on the delivered code: by a designed benchmark, or by the command claim the row names.
  assert.deepEqual(line({...timed, way: "designed"}),
    {label: "claim-1 · measured by a designed benchmark on CPU with 0 GPUs · within the allowed difference", status: "done"});
  assert.deepEqual(line({...timed, way: "command", command: "llama-bench"}),
    {label: "claim-1 · measured by the project's command llama-bench on CPU with 0 GPUs · within the allowed difference", status: "done"});
  assert.equal(line({...timed, device: "gpu", gpus: 1, claimed_gpus: 8, way: "designed", outcome: "slower"}).label,
    "claim-1 · measured by a designed benchmark on GPU with 1 GPU (the project names 8) · slower than allowed");
  // A benchmark is frozen and the delivered code was not measured against it: what is frozen is named the same way.
  const {outcome, ...unmeasured} = timed, left = {...unmeasured, compared: false, uncompared: "no_gpu_available"};
  const against = " (timed on the original when the contract was frozen) · the delivered code was not measured against it: no GPU could be had";
  assert.deepEqual(line({...left, way: "designed"}), {label: "claim-1 · designed benchmark frozen on CPU" + against, status: "notrun"});
  assert.deepEqual(line({...left, way: "command", command: "llama-bench"}),
    {label: "claim-1 · the project's command llama-bench frozen on CPU" + against, status: "notrun"});
  // Not measured. Owed nothing: the plan said so before the job was submitted (the row's `excused`).
  const none = {id: "claim-1", device: "cpu", status: "not_measured", gpus: 0, reason: "capability_not_selected"};
  const why = ": its capability is not a selected leaf of this job";
  assert.deepEqual(line({...none, way: "none", excused: true}), {label: "claim-1 · not measured, said before the job was submitted" + why, status: "notrun"});
  // Owed: it was to be measured, by what its way names. The same reason, another claim.
  assert.deepEqual(line({...none, way: "designed"}),
    {label: "claim-1 · not measured, though it was to be measured by a designed benchmark" + why, status: "notrun"});
  // A claim whose command was not measured names the command.
  assert.deepEqual(line({...none, way: "command", command: "llama-bench", reason: "command_not_measured"}), {status: "notrun",
    label: "claim-1 · not measured, though it was to be measured by the project's command llama-bench: the command claim it names was not measured on the original"});
  // One the plan left for a reason that excuses nothing is owed as well, and names no way to measure it.
  assert.equal(line({...none, way: "none", reason: "internal_capability"}).label,
    "claim-1 · not measured, though it was to be measured: its capability is internal and reached only through others");
  // So one whose capability the job questioned: the one it names would excuse it, and its own source reaches another.
  assert.equal(line({...none, way: "none", reason: "capability_questioned"}).label,
    "claim-1 · not measured, though it was to be measured: the capability it names is not the one its own source reaches");
  // Without a reason each says its clause alone.
  assert.equal(line({...none, way: "none", excused: true, reason: undefined}).label, "claim-1 · not measured, said before the job was submitted");
  assert.equal(line({...none, way: "designed", reason: undefined}).label, "claim-1 · not measured, though it was to be measured by a designed benchmark");
  // Only the row's own `excused` excuses, and only true: the page judges no reason by itself.
  for (const excused of [undefined, false, "yes", 1, null])
    assert.equal(line({...none, way: "none", excused}).label, "claim-1 · not measured, though it was to be measured" + why, String(excused));
  assert.equal(line({...none, way: "designed", excused: true}).label, "claim-1 · not measured, said before the job was submitted" + why);
  // A way that is none of the three is not read, nor a command that has not a claim's id: the line it always was,
  // and for a claim that is not measured and says the way "command", that it was to be measured, naming nothing.
  for (const row of [{way: "elsewhere"}, {way: "command"}, {way: "command", command: "Not An Id"}, {way: "command", command: 7}, {way: "none"}, {command: "llama-bench"}])
    assert.equal(line({...timed, ...row}).label, "claim-1 · measured on CPU with 0 GPUs · within the allowed difference", JSON.stringify(row));
  assert.equal(line({...left, way: "command", command: "<b>bold</b>"}).label, "claim-1 · benchmark frozen on CPU" + against);
  assert.equal(line({...none, way: "command", command: "pkg/secret.py"}).label, "claim-1 · not measured, though it was to be measured" + why);
  assert.equal(line({...none, way: "elsewhere"}).label, "claim-1 · not measured" + why);
  inChinese(() => {
    assert.equal(line({...timed, way: "designed"}).label, "claim-1 · 由专门设计的基准在 CPU 上测量，用了 0 个 GPU · 在允许的差距之内");
    assert.equal(line({...timed, way: "command", command: "llama-bench"}).label, "claim-1 · 由项目自己的测速命令 llama-bench 在 CPU 上测量，用了 0 个 GPU · 在允许的差距之内");
    assert.equal(line({...left, way: "designed"}).label, "claim-1 · 已冻结专门设计的 CPU 基准（冻结契约时在原版上计时） · 交付的代码没有对照它测量：当时没有可用的 GPU");
    assert.equal(line({...left, way: "command", command: "llama-bench"}).label,
      "claim-1 · 已冻结项目自己的测速命令 llama-bench 的 CPU 基准（冻结契约时在原版上计时） · 交付的代码没有对照它测量：当时没有可用的 GPU");
    assert.equal(line({...none, way: "none", excused: true}).label, "claim-1 · 未测量，提交 job 之前就已说明：它的能力不是这个 job 选中的叶节点");
    assert.equal(line({...none, way: "designed"}).label, "claim-1 · 未测量，而它本该由专门设计的基准来测量：它的能力不是这个 job 选中的叶节点");
    assert.equal(line({...none, way: "command", command: "llama-bench", reason: "command_not_measured"}).label,
      "claim-1 · 未测量，而它本该由项目自己的测速命令 llama-bench 来测量：它指向的命令声明没能在原版上测量");
    assert.equal(line({...none, way: "none", reason: "internal_capability"}).label, "claim-1 · 未测量，而它本该测量：它的能力是内部能力，只能经由其他能力到达");
    assert.equal(line({...none, way: "none", reason: "capability_questioned"}).label, "claim-1 · 未测量，而它本该测量：它指明的能力，不是它自己的源文件所涉及的能力");
    // A measurement is "测量" and a criterion "验收标准" in every reason's words and every gap's, as on the rest of the page.
    for (const words of [...Object.values(dashboard.CLAIM_REASONS), ...Object.values(dashboard.GAPS)]) assert.doesNotMatch(dashboard.ZH[words], /度量|判据/, words);
  });
});

test("a delivery from before results said their gap, a claim's way or what was owed reads as it always did", () => {
  // The rows of excusedClaims and the result of unowedPerformance, as a job of an older version wrote them: without
  // `gap`, `way`, `command` and `excused`. Every word is the one the page said before there were those keys.
  const older = {...unowedPerformance, claims: excusedClaims.map(({way, excused, ...row}) => row)};
  delete older.gap;
  const view = delivered({...soundResult, performance: older, acceptance: {gaps: ["performance_not_preserved"]}}, {limits: timedLimits});
  assert.deepEqual(byLabel(flow(view, 5), "Performance against the original"), {kind: "gate", label: "Performance against the original", status: "gap",
    value: "0 of 2 performance claims of the project with a frozen benchmark, 2 with none · no benchmark became a criterion", rule: slowerRule,
    criteria: [{label: "kept-claim · not measured: the job keeps the code of its capability as the original has it", status: "notrun"},
      {label: "left-out-claim · not measured: its capability is not a selected leaf of this job", status: "notrun"}]});
  assert.deepEqual(flow(view, 5).items[0].criteria.at(-1), {label: "Performance preserved", status: "gap"});
  assert.deepEqual(dashboard.endNote(view), {quiet: false, text: "Acceptance criteria not confirmed: Performance preserved."});
  // So for claims that were measured, frozen or not measured (the rows of `claimed`, which say no way): no word of a way.
  const lines = dashboard.claimLines({claims: claimed}).map(entry => entry.label);
  assert.deepEqual(lines, ["parse-speed · measured on CPU with 0 GPUs · within the allowed difference",
    "train-speed · measured on GPU with 1 GPU (the project names 8) · slower than allowed",
    "tokenize · measured on CPU with 0 GPUs · decides nothing: its benchmark did not get slower when its capability was made slower",
    "eval-speed · not measured: it runs on a GPU and none could be had"]);
  for (const label of lines) assert.doesNotMatch(label, /designed benchmark|the project's command|said before|was to be/);
  inChinese(() => {
    const shown = byLabel(flow(view, 5), "与原版的性能对比");
    assert.deepEqual([shown.status, shown.value], ["gap", "项目的 2 条性能声明中，0 条有冻结的基准，2 条没有 · 没有基准成为验收标准"]);
    assert.deepEqual(shown.criteria.map(entry => entry.label), ["kept-claim · 未测量：这个 job 把它的能力的代码按原版原样保留",
      "left-out-claim · 未测量：它的能力不是这个 job 选中的叶节点"]);
    assert.equal(flow(view, 5).items[0].criteria.at(-1).label, "性能已保持");
  });
});

test("a job whose project declares no performance has no budget, counter or column of performance repairs, and the priorities of a job without the option", () => {
  // Such a job has the option on (limits.performance) and nothing to hold a candidate to (not_declared): no
  // candidate is measured or repaired for performance. Besides the one sentence it reads as a job without the option.
  const undeclaredLimits = {...timedLimits, performance: {...timedLimits.performance, not_declared: true}};
  const rewrite = chosen => {
    const view = rewriting();
    view.progress.limits = chosen;
    view.progress.counters = {...view.progress.counters, performance_repair_attempts: 0};
    return flow(view, 3);
  };
  const [quiet, plain, held] = [undeclaredLimits, limits, timedLimits].map(rewrite);
  // Stage 04: the budgets and the counters of a job without the option; a job that holds performance has both.
  assert.equal(byLabel(quiet, "Budgets").value, byLabel(plain, "Budgets").value);
  assert.deepEqual(quiet.chips, plain.chips);
  assert.doesNotMatch(JSON.stringify([byLabel(quiet, "Budgets"), quiet.chips]), /[Pp]erformance/);
  assert.match(byLabel(held, "Budgets").value, / · ≤ 2 performance repairs · /);
  assert.deepEqual(held.chips.at(-1), ["Performance repairs", "0/2"]);
  // No column for a comparison in the rounds' and the candidates' tables, in any stage.
  for (const index of [3, 4, 5]) {
    const view = verifyingTimed([timedAttempt()]);
    view.progress.limits = undeclaredLimits;
    assert.equal("performance" in flow(view, index), false, String(index));
    assert.equal(flow(verifyingTimed([timedAttempt()]), index).performance, true, String(index));
  }
  // Stage 05: the next action has the priorities of a job without the option, and a restore is worded as there.
  const next = (chosen, decision) => {
    const view = verifyingTimed([timedAttempt(null, decision)]);
    view.progress.limits = chosen;
    return flow(view, 4).items.find(entry => entry.key === "next-action");
  };
  const restore = {next_action: "restore", reason: "restoring_accepted_candidate"};
  assert.deepEqual(next(undeclaredLimits, restore), next(limits, restore));
  assert.equal(next(undeclaredLimits, restore).rule, "Priority: restore › repair behavior › repair delivery › simplify › finish");
  assert.equal(next(undeclaredLimits, restore).value, "Restore the saved candidate · optimization did not help");
  assert.match(next(timedLimits, restore).rule, /repair delivery › repair performance › simplify/);
  // The one sentence stays where it is: the gate of stage 05, and nothing else of the stage names performance.
  const view = verifyingTimed([timedAttempt(null, restore)]);
  view.progress.limits = undeclaredLimits;
  const named = flow(view, 4).items.filter(entry => /[Pp]erformance/.test(JSON.stringify(entry)));
  assert.deepEqual(named.map(entry => [entry.label, entry.status, entry.value]), [["Performance against the original", "skipped", undeclaredSentence]]);
  inChinese(() => {
    assert.equal(byLabel(rewrite(undeclaredLimits), "预算").value, byLabel(rewrite(limits), "预算").value);
    assert.equal(next(undeclaredLimits, restore).rule, "优先级：恢复 › 修复行为 › 修复交付 › 精简 › 结束");
  });
});

test("a project that declares no performance is told so in every place, never as a gap and never as preserved", () => {
  // One candidate's comparison (a round's row, a candidate's row): the sentence, and a step that had nothing to do.
  assert.equal(dashboard.performanceText({status: "not_declared"}), undeclaredSentence);
  assert.equal(dashboard.performanceText({status: "not_declared", criteria: 3, passed: 0, slower: 2, place: "slurm", by_processor_time: 1}, true), undeclaredSentence);
  const row = dashboard.roundRows([timedAttempt({status: "not_declared"})])[0];
  assert.deepEqual([row.performance, row.performanceStatus], [undeclaredSentence, "skipped"]);
  const candidate = dashboard.candidateRows([{id: "candidate-1", performance: {status: "not_declared"}}])[0];
  assert.deepEqual([candidate.performance, candidate.performanceStatus], [undeclaredSentence, "skipped"]);
  // Stage 05: no candidate of such a job is measured, so its gate says that and waits for nothing, running or done.
  const quiet = (attempts, phase) => {
    const view = verifyingTimed(attempts, phase);
    view.progress.limits = {...timedLimits, performance: {...timedLimits.performance, not_declared: true}};
    return byLabel(flow(view, 4), "Performance against the original");
  };
  for (const gate of [quiet([timedAttempt()]), quiet([timedAttempt()], "performance"), quiet([]),
    quiet([timedAttempt(null, {next_action: null, reason: "no_executed_failures"})])]) {
    assert.deepEqual([gate.kind, gate.status, gate.value], ["gate", "skipped", undeclaredSentence]);
    assert.match(gate.rule, /this project declares none: no benchmark is designed and no candidate is measured, which is neither a pass nor a gap$/);
  }
  // Stage 06: no criterion of the outcome, and an item that says the sentence with no count, no repair and no claim.
  const result = flow(delivered(undeclaredResult, {limits: timedLimits}), 5);
  assert.equal(result.items[0].criteria.some(line => /[Pp]erformance/.test(line.label)), false);
  assert.deepEqual(result.items[0].criteria.map(line => line.label),
    flow(delivered({...undeclaredResult, performance: undefined}), 5).items[0].criteria.map(line => line.label));
  const item = byLabel(result, "Performance against the original");
  assert.deepEqual([item.kind, item.status, item.value, "criteria" in item], ["gate", "skipped", undeclaredSentence, false]);
  assert.match(item.rule, /neither a pass nor a gap$/);
  // Whatever stands beside the status (repairs another setting allowed, claims of another record) is not read.
  const beside = byLabel(flow(delivered({...undeclaredResult, performance: {...undeclaredResult.performance, claims: claimed,
    repairs: {used: 2, max: 2}, rolled_back_optimizations: 1}}, {limits: timedLimits}), 5), "Performance against the original");
  assert.deepEqual([beside.status, beside.value, "criteria" in beside], ["skipped", undeclaredSentence, false]);
  for (const [status, text] of [[item.status, item.value], [row.performanceStatus, row.performance], [candidate.performanceStatus, candidate.performance]]) {
    assert.equal(["gap", "failed", "done", "pending", "active"].includes(status), false, status);
    assert.doesNotMatch(text, /gap|preserved|fail|\d/);
  }
  inChinese(() => {
    const shown = byLabel(flow(delivered(undeclaredResult, {limits: timedLimits}), 5), "与原版的性能对比");
    assert.deepEqual([shown.status, shown.value], ["skipped", "项目没有声明任何性能，所以没有需要保持的性能"]);
    assert.equal(flow(delivered(undeclaredResult, {limits: timedLimits}), 5).items[0].criteria.some(line => /性能/.test(line.label)), false);
  });
});

test("the one sentence of a job whose project declares no performance stands by itself, outside the fold of what is done or skipped", async () => {
  /* The stage's detail folds every item that is done or skipped into one closed line ("1 done · 2 skipped").
     Before, that took the gate of stage 05 and the item of stage 06 of such a job with it, which are skipped and
     are the one place that says why the option its owner turned on did nothing: the page as it opens said it nowhere. */
  const all = node => [node, ...(node.children || []).flatMap(all)];
  // The detail of the stage the address names (else the run's own), as it is drawn in the page's language: the
  // items that stand open, and the closed line's title with the items behind it.
  const drawn = async (view, hash = "", lang = "en") => {
    const page = fakePage(view);
    page.win.location.hash = hash;
    page.win.document.documentElement.lang = lang;
    try {
      dashboard.start(page.win);
      await settle();
    } finally { dashboard.setLocale("en"); }
    const body = page.elements["detail-main"].children.find(node => node.className === "detail-body");
    const labels = node => all(node).filter(entry => entry.className === "flow-label").map(page.text);
    const lines = node => all(node).filter(entry => /^flow-item\b/.test(entry.className || "")).map(page.text);
    const fold = body.children.find(node => node.className === "fold" && all(node.children[1]).some(entry => /^flow-item\b/.test(entry.className || "")));
    const open = body.children.filter(node => node.className === "flow");
    return {open: open.flatMap(labels), text: open.flatMap(lines).join("\n"), title: fold ? page.text(fold.children[0]) : "",
      folded: fold ? labels(fold) : [], closed: fold ? fold.open === false : null};
  };
  const undeclaredLimits = {...timedLimits, performance: {...timedLimits.performance, not_declared: true}};
  const plain = {...undeclaredResult, performance: undefined};
  /* A controller job has a ledger (run_dashboard._ledger), and the gates of its stage 05 are then set from the
     ledger's current candidate (verifyGates): the gate of a candidate that carries a comparison's record is set
     again there, and keeps its mark. */
  const ledger = performance => ({head: {candidate: "candidate-1", delivered: false, selected: {id: "candidate-1", reason: "Every check passed on it"},
      contract: "contract-1", requirements_contract: "contract-1", owner_revision: "initial", environment_revision: 0, original_environment_revision: 0},
    candidates: [{id: "candidate-1", current: true, selected: true, made: {by: "author", mode: "initial", restored_from: null, parts: [], workspaces: []},
      verification: verification(4, 0), delivery_checks: "passed", installation: "passed", accepted: true, ...(performance ? {performance} : {})}],
    rounds: [{round: 1, outcome: "applied", calls: [{tool: "compare_behavior", status: "ok"}], advice: "verify", followed: true}],
    operations: [], questions: [], revisions: []});
  const strategy = {name: "controller", rounds: 1, max_rounds: 40, calls: 1, fixed_steps: 3, decisions: []};
  const controlled = (view, performance) => ({...view, progress: {...view.progress, ledger: ledger(performance), strategy}});
  const sum = title => [...title.matchAll(/\d+/g)].reduce((total, [n]) => total + Number(n), 0);
  for (const controller of [false, true]) for (const lang of ["en", "zh-CN"]) {
    const gate = lang === "en" ? "Performance against the original" : "与原版的性能对比";
    const sentence = lang === "en" ? undeclaredSentence : "项目没有声明任何性能，所以没有需要保持的性能";
    const job = (view, undeclared) => controller ? controlled(view, undeclared ? {status: "not_declared"} : null) : view;
    const running = chosen => { const view = verifyingTimed([timedAttempt()]); view.progress.limits = chosen; return job(view, chosen === undeclaredLimits); };
    const ended = (result, chosen) => job(delivered(result, {limits: chosen, attempts: [timedAttempt(null, {next_action: null, reason: "no_executed_failures"})]}),
      chosen === undeclaredLimits);
    // Each pair: the job whose project declares none, and the same job without the option. The second's fold is the
    // first's: the sentence is not behind it and is not counted in its title, and nothing else changed its place.
    for (const [name, undeclared, without, title] of [
      ["stage 05 while the job runs", await drawn(running(undeclaredLimits), "", lang), await drawn(running(limits), "", lang), "3 done"],
      ["stage 05 of a job that ended", await drawn(ended(undeclaredResult, undeclaredLimits), "#stage-5", lang), await drawn(ended(plain, limits), "#stage-5", lang), "5 done"],
      ["stage 06", await drawn(ended(undeclaredResult, undeclaredLimits), "", lang), await drawn(ended(plain, limits), "", lang), "1 done · 1 skipped"]]) {
      const where = [name, controller ? "a controller job" : "a fixed job", lang].join(", ");
      assert.equal(undeclared.open.includes(gate), true, where);
      assert.equal(undeclared.text.includes(gate + sentence), true, where);
      assert.equal(undeclared.folded.includes(gate), false, where);
      assert.deepEqual([sum(undeclared.title), undeclared.closed], [undeclared.folded.length, true], where);
      assert.deepEqual([undeclared.title, undeclared.folded], [without.title, without.folded], where);
      assert.deepEqual(undeclared.open.filter(label => label !== gate), without.open, where);
      if (!controller && lang === "en") assert.equal(undeclared.title, title, where);
    }
    // Only those two items are marked. A comparison that ran is an item as it was, and one that passed is behind the fold.
    const marked = (view, index) => flow(view, index).items.filter(entry => entry.stays).map(entry => entry.label);
    const english = "Performance against the original";
    assert.deepEqual([marked(running(undeclaredLimits), 4), marked(ended(undeclaredResult, undeclaredLimits), 5)], [[english], [english]]);
    assert.deepEqual([marked(running(timedLimits), 4), marked(ended(slowerResult, timedLimits), 5), marked(running(limits), 4), marked(ended(plain, limits), 5)],
      [[], [], [], []]);
    const passed = await drawn(ended({...slowerResult, performance: {...slowerResult.performance, status: "passed", passed: 7, slower: 0}}, timedLimits), "", lang);
    assert.deepEqual([passed.open.includes(gate), passed.folded.includes(gate)], [false, true], lang);
  }
});

test("a delivery of a job that measures its leaves, or from before there were scopes, shows its comparison as it always did", () => {
  const item = result => byLabel(flow(delivered(result, {limits: timedLimits}), 5), "Performance against the original");
  const before = item(slowerResult);
  assert.deepEqual(Object.keys(before), ["kind", "label", "status", "value", "rule"]);
  assert.equal(before.value, "5 of 7 benchmarks within the allowed difference · 2 slower (the slowest by 43%) · 1 with a widened allowance · on a compute node"
    + " · 2/2 performance repairs used · optimizations undone because they slowed the candidate: 1");
  // A job whose owner chose "leaves" names its scope and lists no claim; GPU models beside no claim are not said.
  for (const more of [{scope: "leaves"}, {scope: "leaves", gpu_models: ["Model A 80GB"]}, {claims: []}, {claims: "claim-1"}])
    assert.deepEqual(item({...slowerResult, performance: {...slowerResult.performance, ...more}}), before, JSON.stringify(more));
  assert.deepEqual(flow(delivered(slowerResult, {limits: timedLimits}), 5).items[0].criteria.at(-1), {label: "Performance preserved", status: "gap"});
});

test("no file, function or sentence of a benchmark can reach the page from a comparison's record", () => {
  // The server reduces the owner's record to a summary. Were the whole record to arrive instead,
  // the page would still read only its status, its counts and where it ran.
  const record = {status: "failed", place: {kind: "slurm", node: {cpu: "PRIVATE-CPU"}},
    benchmarks: [{id: "perf-1", status: "slower", file: "tests/nanolize_contracts/core/bench_parse.py", function: "bench_parse_large",
      measures: "SENTENCE-OF-THE-DESIGNER", samples: {original: [0.017125]}}],
    summary: {criteria: 3, passed: 0, slower: 2}};
  // What the page draws of a stage: its sentence, items and chips, and the rows it makes of the rounds.
  const drawn = result => [result.now, result.items, result.chips, dashboard.roundRows(result.rounds || [])];
  const shown = JSON.stringify([drawn(flow(verifyingTimed([timedAttempt(record)]), 4)),
    drawn(flow(delivered({...slowerResult, performance: record}, {limits: timedLimits}), 5))]);
  assert.match(shown, /0 of 0 benchmarks within the allowed difference/);
  for (const hidden of ["bench_parse", "nanolize_contracts", "SENTENCE-OF-THE-DESIGNER", "PRIVATE-CPU", "0.017125"]) assert.equal(shown.includes(hidden), false, hidden);
});

test("a job without performance acceptance shows nothing about performance in any stage", () => {
  const attempts = [timedAttempt(null, {next_action: null, reason: "no_executed_failures"})];
  const running = base({job: job("running", ["queued", "refactoring", "verifying"]),
    progress: {freeze: frozen, limits, attempts, counters: {author_attempts: 1, repair_attempts: 0, optimization_attempts: 0}}},
    {states: {...done(4), 4: "active"}, current: 4, calls: ["initial"]});
  for (const view of [running, delivered(gapsResult, {attempts}), rewriting()]) for (const read of [run => run(), inChinese]) {
    const shown = read(() => JSON.stringify([...STAGES.keys()].map(index => flow(view, index))));
    assert.doesNotMatch(shown, /[Pp]erformance|性能|benchmark|基准/);
  }
  assert.deepEqual(Object.keys(dashboard.roundRows(attempts)[0]), ["n", "mode", "author", "suite", "suiteStatus", "install", "decision"]);
  assert.equal("performance" in flow(running, 4), false);
});

// A scope check as run_dashboard._scope_record gives it to the page: classes and counts, the sources, the switch,
// what the submission did with it and whether a reason was written. Never a file, a line, a name or the reason.
const scopeChecked = (changes = {}, classes = {}) => ({schema_version: 1, operation: "scope_check", status: "checked", index: "read", mode: "block",
  without_index: {missing: [], reduced: []}, blocking: [], reason: false,
  classes: {kept_uses_removed: {pairs: 0, sites: 0}, init_imports_removed_module: {imports: 0}, init_reexports_removed: {pairs: 0},
    runs_at_import: {imports: 0, with_registrations: 0, calls: 0}, undeclared_dependencies: {pairs: 0}, interface_gaps: {capabilities: 0, symbols: 0},
    hints: {pairs: 0, pairs_without_fact: 0}, unreachable_resources: {files: 0, named: 0, named_by_name: 0}, readiness: {status: "run", main: "ready"},
    bind_missing: {holds: false}, ...classes}, ...changes});

test("stage 02 shows the scope check: the review's before a job, the job's after, and what the submission did with it", () => {
  const waiting = scope => base({stages: {discover: {status: "done"}, scope: {status: "active"}},
    review: {review_id: "b".repeat(32), status: "ready", url: "http://127.0.0.1:9", ...(scope ? {scope_check: scope} : {})}}, {states: {0: "done", 1: "active"}, current: 1});
  const submitted = (scope, opened) => base({review: {status: "ready", ...(opened ? {scope_check: opened} : {})}, selection: {total: 4, excluded: [], retain_percent: 50},
    job: job("running", ["queued", "preparing"]), progress: scope ? {scope_check: scope} : {}}, {states: {...done(2), 2: "active"}, current: 2});
  const row = view => byLabel(flow(view, 1), "Scope check");
  // A review that asked for no check has no such line, before a job and after.
  assert.deepEqual([row(waiting(null)), row(submitted(null))], [undefined, undefined]);
  // Before a job: the review's check, of the selection it opened with. Nothing held: done.
  const clear = row(waiting(scopeChecked()));
  assert.deepEqual([clear.kind, clear.status, clear.value], ["gate", "done", "opening selection: nothing holds against this selection"]);
  // The rule says what this review's switch does; a record without a switch says what a blocking review does.
  // Every rule ends with what the check cannot say: it reads imports and references, so a selection that passes
  // it can still fail in the freeze (necessary, not sufficient).
  const asks = "What the kept part of the selection still asks of what it leaves out, from the import table and the structure index; ";
  const limit = "; the check reads imports and references only, so a selection that passes it can still fail when the job freezes its contract";
  assert.equal(clear.rule, asks + "this review holds a submission back for it until a written reason is given" + limit);
  assert.equal(row(waiting(scopeChecked({mode: "report"}))).rule, asks + "this review only reports it and refuses no submission" + limit);
  assert.equal(row(waiting(scopeChecked({mode: undefined}))).rule, asks + "a review that blocks holds a submission back until a written reason is given" + limit);
  // A check that could not be made says what the switch does and nothing of what a check cannot say.
  const unmade = row(waiting(scopeChecked({status: "unavailable"})));
  assert.deepEqual([unmade.status, unmade.value, unmade.rule], ["unknown", "could not be made", asks + "this review holds a submission back for it until a written reason is given"]);
  // A record says whether a binding is missing, never that there is one (a manifest without an index or without
  // checks needs none): nothing is said of the binding unless it is missing.
  assert.deepEqual(clear.criteria, [{label: "Pairs of a kept file and a left-out file it uses: 0, in 0 places", status: "done"}]);
  // The item stands between the submit checks and the queued job.
  assert.deepEqual(flow(waiting(scopeChecked()), 1).items.map(entry => entry.label),
    ["Selection service", "Choose capabilities", "Submit checks", "Scope check", "Job queued"]);
  // What holds a submission back comes first; each class that asks something of the owner is a line (re-exports
  // and hints are left to the review page: a hint is for information, and what a re-exported module runs is
  // counted in the line of the imports that run code, where the check read an index).
  const found = {kept_uses_removed: {pairs: 1, sites: 3}, init_imports_removed_module: {imports: 2}, init_reexports_removed: {pairs: 23},
    runs_at_import: {imports: 1, with_registrations: 1, calls: 8}, undeclared_dependencies: {pairs: 27}, interface_gaps: {capabilities: 7, symbols: 9},
    hints: {pairs: 2, pairs_without_fact: 1}, unreachable_resources: {files: 157, named: 46, named_by_name: 10}, bind_missing: {holds: true}};
  const held = row(waiting(scopeChecked({}, found)));
  assert.deepEqual([held.status, held.value], ["gap", "opening selection: uses of left-out files by kept files: 1 · manifest not bound to the index"]);
  assert.deepEqual(held.criteria, [
    {label: "Pairs of a kept file and a left-out file it uses: 1, in 3 places", status: "gap"},
    {label: "Whole-module imports of left-out modules in an __init__.py: 2", status: "gap"},
    {label: "Imports that run code when imported: 1, 8 calls", status: "gap"},
    {label: "Undeclared dependencies among kept capabilities: 27", status: "gap"},
    {label: "Symbols outside the declared interface: 9", status: "gap"},
    {label: "Files no route brings into a candidate: 157, 46 named by kept code or tests", status: "gap"},
    {label: "The manifest could be bound to the structure index and is not", status: "gap"}]);
  // The pairs whose every use is guarded (an import under TYPE_CHECKING or in a try that catches the failed
  // import) hold no submission back: the value and the first line count the pairs that can, and the guarded
  // ones are a line of their own that is no gap. Before: the page did not know the count, and said nothing of them.
  const guardedLine = n => "Pairs besides these whose every use goes through an import the kept code is written to do without (under TYPE_CHECKING, or in a try that catches the failed import), " +
    "for which no submission is held back: " + n;
  const mixed = row(waiting(scopeChecked({}, {kept_uses_removed: {pairs: 1, guarded_pairs: 2, sites: 3}})));
  assert.deepEqual([mixed.status, mixed.value], ["gap", "opening selection: uses of left-out files by kept files: 1"]);
  assert.deepEqual(mixed.criteria, [{label: "Pairs of a kept file and a left-out file it uses: 1, in 3 places", status: "gap"}, {label: guardedLine(2), status: "skipped"}]);
  // Guarded pairs alone: nothing holds, the item is done, and the line says what was found all the same.
  const guardedOnly = row(submitted(scopeChecked({decision: "clear"}, {kept_uses_removed: {pairs: 0, guarded_pairs: 4, sites: 0}})));
  assert.deepEqual([guardedOnly.status, guardedOnly.value], ["done", "nothing holds against this selection"]);
  assert.deepEqual(guardedOnly.criteria, [{label: "Pairs of a kept file and a left-out file it uses: 0, in 0 places", status: "done"}, {label: guardedLine(4), status: "skipped"}]);
  // One such pair reads as one: the line names what it counts and has no word that would have to agree with it.
  assert.equal(row(waiting(scopeChecked({}, {kept_uses_removed: {pairs: 0, guarded_pairs: 1, sites: 0}}))).criteria[1].label, guardedLine(1));
  // A record older than the count has none, and a count that is no whole number above none counts as none
  // (a view that did not come through the public view's whitelist could hold one): no such line.
  for (const odd of [undefined, 0, "2", {toString: null}, -2, 1.5, NaN, Infinity, true, [3], null])
    assert.deepEqual(row(waiting(scopeChecked({}, {kept_uses_removed: {pairs: 1, sites: 3, ...(odd === undefined ? {} : {guarded_pairs: odd})}}))).criteria.map(entry => entry.label),
      ["Pairs of a kept file and a left-out file it uses: 1, in 3 places"]);
  // After Submit the job's own check stands, of the selection that was sent, with what the submission did:
  // reported only (the event scope_check_reported), or started with a written reason (scope_check_waived).
  const reported = row(submitted(scopeChecked({decision: "reported", mode: "report"}, {kept_uses_removed: {pairs: 2, sites: 5}}), scopeChecked()));
  assert.deepEqual([reported.status, reported.value], ["gap", "uses of left-out files by kept files: 2"]);
  assert.deepEqual(reported.criteria.at(-1), {label: "Reported only: the job started as selected", status: "gap"});
  const waived = row(submitted(scopeChecked({decision: "waived", reason: true}, {bind_missing: {holds: true}})));
  assert.deepEqual([waived.status, waived.value], ["gap", "manifest not bound to the index"]);
  assert.deepEqual(waived.criteria.at(-1), {label: "Started with a written reason, which is kept with the job", status: "gap"});
  const passed = row(submitted(scopeChecked({decision: "clear"})));
  assert.deepEqual([passed.status, passed.value, passed.criteria.length], ["done", "nothing holds against this selection", 1]);
  // A job whose review made a check and that has no record of its own yet still shows the review's.
  assert.equal(row(submitted(null, scopeChecked())).value, "opening selection: nothing holds against this selection");
  // Without an index the check has less to say, and says so; a check that could not be made is no pass.
  const less = row(waiting(scopeChecked({index: "none", without_index: {missing: ["runs_at_import", "interface_gaps", "hints"], reduced: []}})));
  assert.deepEqual([less.status, less.criteria.map(entry => entry.label)], ["gap", ["Pairs of a kept file and a left-out file it uses: 0, in 0 places",
    "Made without a structure index: 3 classes not checked"]]);
  // A record is read by name and by type: a value that is no number counts as none, and nothing throws (an
  // object that cannot be made a number is what a corrupt record could hold).
  const odd = {toString: null};
  const corrupt = row(waiting({...scopeChecked({without_index: odd}), classes: {kept_uses_removed: {pairs: odd, sites: "3"}, bind_missing: odd, hints: null}}));
  assert.deepEqual([corrupt.status, corrupt.criteria.map(entry => entry.label)], ["done", ["Pairs of a kept file and a left-out file it uses: 0, in 0 places"]]);
  assert.equal(row(waiting({...scopeChecked(), classes: odd})).status, "done");
  for (const missing of [{schema_version: 1, operation: "scope_check", status: "unavailable", reason: false}, scopeChecked({decision: "unavailable"})]) {
    const unknown = row(submitted(missing));
    assert.deepEqual([unknown.status, unknown.value, unknown.criteria], ["unknown", "could not be made", undefined]);
  }
  // In Chinese.
  inChinese(() => {
    const row = view => byLabel(flow(view, 1), "范围核对");
    const zh = row(waiting(scopeChecked({}, found)));
    assert.deepEqual([zh.label, zh.value], ["范围核对", "打开时的选择：保留的文件用到被排除的文件：1 对 · manifest 没有绑定到索引"]);
    assert.deepEqual(zh.criteria.map(entry => entry.label), ["保留的文件用到被排除的文件：1 对，共 3 处", "__init__.py 里整体导入被排除的模块：2 条",
      "导入时会执行代码的导入：1 条，共 8 次调用", "保留的能力之间未声明的依赖：27 对", "不在声明接口里的符号：9 个",
      "没有途径进入候选版本的文件：157 个，其中 46 个被保留的代码或测试按名字引用", "manifest 可以绑定到结构索引，但还没有绑定"]);
    assert.match(zh.rule, /本次审阅开启了拦截，给出书面理由之前不让提交；核对只读导入和引用，所以通过核对的选择在作业冻结契约时仍可能失败$/);
    assert.match(row(waiting(scopeChecked({mode: "report"}))).rule, /本次审阅只报告，不拒绝任何提交；核对只读导入和引用，所以通过核对的选择在作业冻结契约时仍可能失败$/);
    assert.equal(row(submitted(scopeChecked({decision: "waived", reason: true}, {bind_missing: {holds: true}}))).criteria.at(-1).label, "带书面理由启动，理由保存在作业里");
    assert.equal(row(submitted(scopeChecked({decision: "reported"}, {kept_uses_removed: {pairs: 2, sites: 5}}))).criteria.at(-1).label, "只报告：作业按所选范围启动");
    assert.equal(row(submitted(scopeChecked({decision: "clear"}))).value, "核对没有发现会拦下提交的问题");
    assert.deepEqual(row(waiting(scopeChecked({}, {kept_uses_removed: {pairs: 1, guarded_pairs: 2, sites: 3}}))).criteria.map(entry => entry.label), ["保留的文件用到被排除的文件：1 对，共 3 处",
      "除此之外，每处使用都经过一条保留的代码本来就能不靠它运行的导入（写在 TYPE_CHECKING 下，或写在会捕获导入失败的 try 里）、因而不会拦下提交的：2 对"]);
    assert.equal(row(submitted({schema_version: 1, operation: "scope_check", status: "unavailable"})).value, "未能完成");
  });
});

test("the delivery stage says when files of left-out capabilities are in the delivered code again", () => {
  const delivered = result => base({job: job("completed_with_gaps", ["queued", "refactoring", "verifying", "completed"], {result}),
    progress: {freeze: frozen, limits}}, {states: done(6), current: 5, terminal: true});
  const result = {summary: "Delivered.", verification_status: "checks_passed"};
  // A delivery without drift has no such line (the key is absent from every other result).
  for (const none of [result, {...result, scope_drift: null}, {...result, scope_drift: {files: 0, capabilities: {}}}, {...result, scope_drift: "3 files"},
    {...result, scope_drift: {files: "3", capabilities: {extra: 3}}}, {...result, scope_drift: {files: {toString: null}, capabilities: {toString: null}}}])
    assert.equal(byLabel(flow(delivered(none), 5), "Scope drift"), undefined);
  const drift = byLabel(flow(delivered({...result, scope_drift: {files: 3, capabilities: {extra: 2, viz: 1}}}), 5), "Scope drift");
  assert.deepEqual([drift.kind, drift.status, drift.value], ["gate", "gap", "files of left-out capabilities in the delivered code again: 3"]);
  assert.equal(drift.rule, "Files that only left-out capabilities own, found again at the same path in the delivered commit; their names are in the job's scope-drift.json");
  assert.deepEqual(drift.criteria, [{label: "extra: 2 files", status: "gap"}, {label: "viz: 1 file", status: "gap"}]);
  // Many capabilities: the first twenty and how many more; a count that is no number is no line.
  const many = Object.fromEntries(Array.from({length: 23}, (_, position) => ["c" + String(position).padStart(2, "0"), 1]));
  const long = byLabel(flow(delivered({...result, scope_drift: {files: 23, capabilities: {...many, odd: "x", worse: {toString: null}}}}), 5), "Scope drift");
  assert.deepEqual([long.criteria.length, long.criteria.at(-1)], [21, {label: "+3 more", status: "gap"}]);
  inChinese(() => {
    const zh = byLabel(flow(delivered({...result, scope_drift: {files: 3, capabilities: {extra: 2}}}), 5), "范围漂移");
    assert.deepEqual([zh.value, zh.criteria[0].label], ["交付的代码里又出现只属于被排除能力的文件：3 个", "extra: 2 个文件"]);
    assert.match(zh.rule, /^只属于被排除能力的文件，在交付的提交里同一路径上又出现/);
  });
});

test("the delivery stage says how many retained checks were set aside for the scope: gaps, never passed checks", () => {
  // Before: a delivery whose comparison set checks aside for the scope showed every criterion of its outcome as
  // met and was completed with gaps all the same; nothing on the page said which checks, or why.
  const delivered = result => base({job: job("completed_with_gaps", ["queued", "refactoring", "verifying", "completed"], {result}),
    progress: {freeze: frozen, limits}}, {states: done(6), current: 5, terminal: true});
  const result = {summary: "Delivered.", verification_status: "checks_passed", obligations_complete: true, installation: {status: "passed"}};
  // A job's scope baseline as the run view gives it with a delivery's result (run_dashboard._job_view): counts and ids.
  const baseline = (changes = {}) => ({status: "failed", checks: 9, attributed: 9, cases_lost: 29, unread: 0, blocking: 0, violations: 1, violations_at_import: 0,
    removed_capabilities: ["config-zoo", "painting"], removed_capabilities_total: 2, violation_capabilities: ["painting"], violation_capabilities_total: 1,
    tree: {removed_source: 345, removed_resources: 140, files_changed: 6, statements_removed: 17, statements_shortened: 3}, ...changes});
  const aside = byReason => ({checks: Object.values(byReason).flat().length, by_reason: byReason});
  const row = value => byLabel(flow(delivered(value), 5), "Set aside for the scope");
  const outcome = value => byLabel(flow(delivered(value), 5), "Outcome").criteria.find(line => line.label === "No retained check set aside for the scope");
  // A delivery of a job without a scope baseline says nothing of it, in the item or among the outcome's criteria.
  for (const none of [result, {...result, not_criteria: aside({flaky_on_original: ["check-2"]})}, {...result, scope_baseline: null, not_criteria: null}])
    assert.deepEqual([row(none), outcome(none)], [undefined, undefined]);
  // Eight of the nine checks the freeze found were set aside in the delivered candidate's comparison.
  const eight = ["check-3", "check-4", "check-7", "check-8", "check-11", "check-12", "check-15", "check-16"];
  const scoped = {...result, scope_baseline: baseline(), not_criteria: aside({fails_in_scope_baseline: eight, flaky_on_original: ["check-2"]})};
  const held = row(scoped);
  assert.deepEqual([held.kind, held.status, held.value], ["gate", "gap", "8 retained checks set aside for the scope: each a gap of this delivery, never a passed check"]);
  assert.match(held.rule, /is no criterion of it: no author is asked to repair such a failure, and the delivery carries the check as a gap .*, never as a passed check, so it is completed with gaps at best$/);
  assert.deepEqual(held.criteria, [
    {label: "Set aside in the delivered candidate's comparison: " + eight.join(", "), status: "gap"},
    {label: "The scope baseline of the freeze found 9 retained checks failing for the scope, 29 cases lost (config-zoo, painting)", status: "gap"},
    {label: "Places in kept code that use a name of a removed capability: 1; failing as soon as their module is imported: 0 (painting)", status: "skipped"}]);
  // The outcome names it among its criteria, so a delivery with gaps shows which criterion is not met.
  assert.deepEqual(outcome(scoped), {label: "No retained check set aside for the scope", status: "gap"});
  // More than eight are counted and the first eight named; one alone is said in the singular.
  const twelve = Array.from({length: 12}, (_, position) => "check-" + (position + 1));
  const long = row({...result, scope_baseline: baseline(), not_criteria: aside({fails_in_scope_baseline: twelve})});
  assert.deepEqual([long.value, long.criteria[0].label], ["12 retained checks set aside for the scope: each a gap of this delivery, never a passed check",
    "Set aside in the delivered candidate's comparison: " + twelve.slice(0, 8).join(", ") + ", …"]);
  assert.equal(row({...result, not_criteria: aside({fails_in_scope_baseline: ["check-3"]})}).value, "1 retained check set aside for the scope: each a gap of this delivery, never a passed check");
  // The baseline found such checks and the delivered candidate's comparison set none aside: no gap of the scope.
  const passed = {...result, scope_baseline: baseline()};
  assert.deepEqual([row(passed).status, row(passed).value, row(passed).criteria[0]], ["done", "no retained check of the delivered candidate was set aside",
    {label: "The scope baseline of the freeze found 9 retained checks failing for the scope, 29 cases lost (config-zoo, painting)", status: "done"}]);
  assert.deepEqual(outcome(passed), {label: "No retained check set aside for the scope", status: "done"});
  // A baseline that found nothing: the criterion holds and there is no item.
  const clean = {...result, scope_baseline: baseline({status: "passed", checks: 0, attributed: 0, cases_lost: 0, violations: 0, removed_capabilities: [], violation_capabilities: []})};
  assert.deepEqual([row(clean), outcome(clean)], [undefined, {label: "No retained check set aside for the scope", status: "done"}]);
  // A tree that attributed nothing: its checks stayed criteria, and the item says so.
  const unsound = row({...result, scope_baseline: baseline({checks: 6, attributed: 0, cases_lost: 0, blocking: 2, violations: 0, removed_capabilities: [], violation_capabilities: []})});
  assert.deepEqual([unsound.status, unsound.criteria], ["done", [
    {label: "Failed in the scope baseline's tree and attributed to nothing: 6 checks; each stayed a criterion of every candidate", status: "skipped"},
    {label: "Kept files that could not be imported or read in that tree: 2; while there is one, no check is attributed to the scope", status: "skipped"}]]);
  // Files that cannot be imported and no check that failed with them: the files alone, and no line of no checks.
  assert.deepEqual(row({...result, scope_baseline: baseline({status: "passed", checks: 0, attributed: 0, cases_lost: 0, blocking: 1, unread: 1, violations: 0,
    removed_capabilities: [], violation_capabilities: []})}).criteria.map(line => line.label),
    ["Kept files that could not be imported or read in that tree: 2; while there is one, no check is attributed to the scope"]);
  // The result of a delivery made before results were reduced to counts names twenty of a kind (a result of today
  // holds whole counts, as above): such a list is counted as far as it goes, and what would have to be counted over
  // all of it (how many places fail at import, whose they are) is not said.
  assert.deepEqual(row({...result, scope_baseline: baseline({checks: 6, attributed: 0, cases_lost: 0, blocking: 20, blocking_or_more: true, violations: 20,
    violations_or_more: true, violations_at_import: undefined, removed_capabilities: [], violation_capabilities: [], violation_capabilities_total: 0})}).criteria.slice(1).map(line => line.label),
    ["Kept files that could not be imported or read in that tree: 20 or more; while there is one, no check is attributed to the scope",
      "Places in kept code that use a name of a removed capability: 20 or more"]);
  // A result is the job's own record: a list that is none is empty, an alias that is none is no check, and nothing throws.
  const odd = {toString: null};
  for (const corrupt of [{...result, not_criteria: "x"}, {...result, not_criteria: {by_reason: odd}}, {...result, not_criteria: {by_reason: {fails_in_scope_baseline: odd}}},
    {...result, not_criteria: {by_reason: {fails_in_scope_baseline: "check-1"}}}, {...result, scope_baseline: "failed"}, {...result, scope_baseline: [baseline()]}])
    assert.deepEqual([row(corrupt), outcome(corrupt)], [undefined, undefined]);
  assert.equal(row({...result, scope_baseline: {status: odd, checks: odd, removed_capabilities: odd}, not_criteria: aside({fails_in_scope_baseline: [odd, null, 7, "check-1", "no alias!"]})}).value,
    "1 retained check set aside for the scope: each a gap of this delivery, never a passed check");
  inChinese(() => {
    const zh = byLabel(flow(delivered(scoped), 5), "因范围而搁置的检查");
    assert.deepEqual([zh.value, zh.criteria[0].label, zh.criteria[1].label], ["8 项保留检查因范围而搁置：每一项都是这次交付的缺口，不算通过的检查",
      "在交付的候选版本的比较里被搁置：" + eight.join(", "), "冻结阶段的范围基线发现 9 项保留检查因范围而失败，丢失 29 个用例 (config-zoo, painting)"]);
    assert.match(zh.rule, /所以最多是“完成但有缺口”$/);
    assert.equal(byLabel(flow(delivered(scoped), 5), "结果").criteria.at(-1).label, "没有保留检查因范围而搁置");
  });
});
