// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The run page of a flexible controller job (plan S11): what run_flow.build and run_dashboard._ledger
   serve of a call's condition and its not_triggered receipt, the steps of the mainline a round
   delegated and why the delegation stopped, the deliveries require held back, the selection a
   delivery made itself, evidence reused from a candidate with the same content, every call of a
   design and why one did not run, and the budgets the controller reads (tested in
   test_flexible_run_page.py), drawn by run-flow.js and run-dashboard.js. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const ui = require("../src/nanolize/assets/run-flow.js");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const ACTORS = [["owner", "Owner", "human", "people"], ["controller", "Controller", "agent", "orchestration"],
  ["worker", "Job worker", "code", "tools"], ["author", "Author", "agent", "called"], ["verifier", "Verifier", "code", "called"]]
  .map(([id, title, kind, layer]) => ({id, title, kind, layer, does: ""}));
const TOOLS = {create_workspace: ["freeze", "worker", "Create the workspace"], capture_baseline: ["freeze", "worker", "Capture the original baseline"],
  seal_contract: ["freeze", "worker", "Seal the contract"], design_leaf_tests: ["freeze", "worker", "Design missing tests"],
  run_agent: ["rewrite", "author", "Author call"], save_candidate: ["rewrite", "worker", "Save the candidate"],
  compare_behavior: ["verify", "verifier", "Compare with the original"], flag_check: ["verify", "worker", "Flag a check", {moves: false}],
  compare_candidates: ["rewrite", "worker", "Compare two candidates", {moves: false, query: true}],
  select_candidate: ["deliver", "worker", "Select the candidate to deliver"], deliver: ["deliver", "worker", "Deliver"]};
const catalog = {schema_version: 1, stages: STAGES, actors: ACTORS, layers: [], host_steps: {},
  tools: Object.fromEntries(Object.entries(TOOLS).map(([id, [stage, actor, title, extra]]) =>
    [id, {stage, actor, title, moves: true, query: false, summary: "", ...(extra || {})}]))};
const call = (tool, extra = {}) => ({kind: "tool", tool, stage: TOOLS[tool][0], actor: TOOLS[tool][1], by: "controller",
  moves: true, status: "ok", state: "done", outcome: "done", tone: "good", round: 1, index: 0, detail: {}, ...extra});
const round = (number, tools, extra = {}) => ({kind: "round", actor: "controller", by: "controller", round: number, outcome: "applied",
  status: "ok", state: "done", tone: "neutral", tools, tokens: 110, seconds: 1, advice: null, followed: null, corrected: false, ...extra});
const number = steps => steps.map((step, n) => ({...step, n}));
function inChinese(run) {
  ui.setLocale("zh-CN"); dashboard.setLocale("zh-CN");
  try { return run(); } finally { ui.setLocale("en"); dashboard.setLocale("en"); }
}

/* A controller job that delegated its freeze (round 1), then chose a batch with conditions (round 2). */
function flexible() {
  const steps = number([
    round(1, [], {follow: {until: "freeze", max_steps: 10, steps: 3, stopped: {reason: "stage", tool: "run_agent", stage: "rewrite"}}}),
    call("create_workspace", {follow: 1, index: null, outcome: "created"}), call("capture_baseline", {follow: 2, index: null, outcome: "ready"}),
    call("seal_contract", {follow: 3, index: null}),
    round(2, ["run_agent", "save_candidate", "compare_behavior", "run_agent", "deliver"]),
    call("run_agent", {round: 2, outcome: "completed", detail: {role: "implement"}}),
    call("save_candidate", {round: 2, index: 1, made: "candidate-1"}),
    call("compare_behavior", {round: 2, index: 2, outcome: "checks_passed"}),
    call("run_agent", {round: 2, index: 3, status: "not_triggered", state: "skipped", outcome: "not_triggered", tone: "neutral",
      when: {call: 3, outcome: ["regressed", "unverified"]}, detail: {role: "repair"}}),
    call("deliver", {round: 2, index: 4, status: "blocked", state: "blocked", outcome: "blocked", tone: "warn",
      when: {call: 3, outcome: ["checks_passed"]}, detail: {require: "succeeded", status: "completed_with_gaps"}}),
  ]);
  const visit = (stage, positions, state = "done") => ({stage, lap: 0, steps: positions, state});
  const visits = [visit("freeze", [0, 1, 2, 3]), visit("rewrite", [4, 5, 6]), visit("verify", [7, 8]), visit("deliver", [9])];
  visits.forEach((item, index) => item.steps.forEach(position => { steps[position].visit = index; }));
  return {schema_version: 1, strategy: "controller", steps, omitted_steps: 0, visits, omitted_visits: 0, laps: 1,
    stages: STAGES.map(stage => ({id: stage.id, state: "done", visits: 1})), focus: {state: "active", actor: "controller", what: "choosing", round: 3},
    lanes: [], path: {}, milestones: [], budgets: {}};
}

test("a call whose condition was not met is its own look, with the condition it waited for", () => {
  const steps = flexible().steps, untriggered = steps[8], conditional = steps[9];
  assert.equal(ui.stepLook(untriggered), "untriggered");
  assert.equal(ui.stepLook({...untriggered, status: "skipped", tone: "warn"}), "warn", "a call the batch skipped after a failure");
  assert.equal(ui.stepLook({...untriggered, status: "skipped", tone: "neutral"}), "skipped");
  assert.equal(ui.conditionText(untriggered.when), "if call 3 ended regressed / unverified");
  assert.equal(ui.conditionText(null), "");
  const rows = ui.feed(flexible(), catalog);
  const row = rows.find(item => item.n === 8);
  assert.deepEqual([row.look, row.outcome, row.notes], ["untriggered", "not triggered", ["Round 2", "if call 3 ended regressed / unverified"]]);
  // A call that ran on its condition says so too, and a delivery require held back what it would have been.
  assert.deepEqual(rows.find(item => item.n === 9).notes, ["Round 2", "if call 3 ended checks_passed".replace("checks_passed", "checks passed"),
    "would be completed with gaps"]);
  assert.equal(ui.stepLabel(conditional, ui.names(catalog)), "Deliver · succeeded");
  assert.equal(ui.stepLabel({...conditional, detail: {require: "any"}}, ui.names(catalog)), "Deliver", "the default says nothing");
  inChinese(() => {
    assert.equal(ui.conditionText(untriggered.when), "仅当第 3 个调用的结果是 regressed / unverified");
    assert.equal(ui.stepLabel({...conditional, detail: {require: "best_reachable"}}, ui.names(catalog)), "交付 · 尽力可达");
  });
});

test("the steps of the mainline a round delegated stand under that round, marked as the mainline's", () => {
  const grid = ui.layout(flexible(), catalog);
  const freeze = grid.rows[0].cells.freeze;
  assert.deepEqual(freeze.batches.map(batch => [batch.round, batch.follow, batch.steps]), [[1, true, [1, 2, 3]]]);
  // A round that only delegated is no call of its own: it merges with no neighbour, and keeps its line in the steps.
  const rewrite = grid.rows[0].cells.rewrite;
  assert.deepEqual(rewrite.batches.map(batch => [batch.round, batch.follow, batch.steps]), [[2, false, [5, 6]]]);
  const name = ui.names(catalog), steps = flexible().steps;
  assert.equal(ui.chosenBy(steps[1]), "Round 1 · mainline");
  assert.equal(ui.chosenBy(steps[5]), "Round 2");
  assert.equal(ui.stepLabel(steps[0], name), "Round 1: the mainline up to Freeze contract");
  assert.equal(ui.stepLabel({...steps[4], follow: {until: "deliver", max_steps: 20, steps: 0, stopped: null}}, name),
    "Round 2: Author call, Save the candidate, Compare with the original, Author call, Deliver, then the mainline up to Deliver");
  const line = ui.feed(flexible(), catalog).find(row => row.kind === "round" && row.label.startsWith("Round 1"));
  assert.deepEqual(line.notes, ["110 tokens", "3 of at most 10 steps of the mainline",
    "stopped: the mainline's next step, Author call, is past Freeze contract"]);
  // A round of one call that also delegated keeps its own line: its delegation is no note of its call.
  const one = {...flexible(), steps: number([round(1, ["create_workspace"], {follow: {until: "freeze", max_steps: 10, steps: 1, stopped: null}}),
    call("create_workspace"), call("capture_baseline", {follow: 1, index: null})])};
  assert.deepEqual(ui.feed(one, catalog, "decisions").map(row => [row.kind, row.notes.slice(-1)[0]]), [["round", "still delegating"]]);
  // The sentence of a delegated step that runs says whose step it is.
  const running = {...flexible(), steps: number([...flexible().steps.slice(0, 3), call("seal_contract", {follow: 3, index: null, status: "running",
    state: "active", outcome: null, tone: "neutral"})]), focus: {state: "active", actor: "worker", stage: "freeze", what: "seal_contract", step: 3, by: "controller"}};
  assert.equal(ui.sentence({job: {status: "running"}}, running, catalog).sub, "the mainline's step, delegated by the controller in round 1");
  inChinese(() => {
    assert.equal(ui.chosenBy(steps[1]), "第 1 轮 · 主线");
    assert.equal(ui.stepLabel(steps[0], name), "第 1 轮：主线走到 Freeze contract");
  });
});

test("why a delegation stopped is said for every reason the records give", () => {
  const name = ui.names(catalog);
  const said = stopped => ui.stopText(stopped, "verify", name);
  assert.deepEqual([{reason: "owner"}, {reason: "resumed"}, {reason: "steps", steps: 10},
    {reason: "outcome", tool: "compare_behavior", word: "regressed"}, {reason: "stop"},
    {reason: "stage", tool: "run_agent", stage: "rewrite"}, {reason: "decision", action: "behavior_repair"}, {reason: "asked", tool: "run_agent"},
    {reason: "ended", status: "completed_with_gaps"}, {reason: "paused"}, {reason: "something_new"}].map(said), [
    "the owner acted", "the job was resumed, and a resumed job asks the controller again", "it took 10 steps, as many as it may",
    "Compare with the original ended regressed, which the mainline does not go on from", "the mainline stops here",
    "the mainline's next step, Author call, is past Verify & repair", "the advice decides behavior repair, which is the controller's to choose",
    "the controller was asked again", "the job ended (completed with gaps)", "the job waits for its owner", "something new"]);
  assert.equal(said(null), "");
  assert.deepEqual(ui.delegationNotes(null), []);
  inChinese(() => assert.equal(said({reason: "owner"}), "owner 做了操作"));
  // The owner's decision 62: a batch that did not run to its end takes no step of its follow (run_flow.cut_short).
  const cut = {reason: "cut", tool: "deliver", word: "blocked"};
  assert.equal(said(cut), "its batch did not run to its end (Deliver: blocked)");
  inChinese(() => assert.equal(said(cut), "这一批没有走到底（交付：blocked）"));
  const [cutRow] = dashboard.controllerRows([{round: 1, outcome: "applied", calls: [{tool: "create_workspace", status: "ok"},
    {tool: "deliver", status: "blocked"}], follow: {until: "deliver", max_steps: 10, taken: 0, steps: [], stopped: cut}}],
    id => (STAGES.find(item => item.id === id) || {}).title || id);
  assert.equal(cutRow.calls, "create_workspace, deliver (blocked) · then the mainline up to Deliver: no step · stopped: "
    + "its batch did not run to its end (deliver: blocked)");
  inChinese(() => assert.match(dashboard.controllerRows([{round: 1, outcome: "applied", calls: [],
    follow: {until: "deliver", max_steps: 10, taken: 0, steps: [], stopped: cut}}])[0].calls, /这一批没有走到底（deliver：/));
  // The next line was the controller's admission refusing the round: nobody was asked (run_flow.delegations).
  const refused = {reason: "not_asked", outcome: "budget_exhausted", tool: "run_agent"};
  assert.equal(said(refused), "the controller was not asked again (budget exhausted)");
  inChinese(() => assert.equal(said(refused), "没有再询问 controller（budget exhausted）"));
  const title = id => (STAGES.find(item => item.id === id) || {}).title || id;
  const [row] = dashboard.controllerRows([{round: 2, outcome: "applied", calls: [],
    follow: {until: "deliver", max_steps: 10, taken: 0, steps: [], stopped: refused}}], title);
  assert.equal(row.calls, "the mainline up to Deliver: no step · stopped: the controller was not asked again (budget exhausted)");
});

test("the page draws a not-triggered call apart, the delegated batch's tag and their legend", () => {
  const nodes = {}, element = tag => {
    const node = {tag, dataset: {}, style: {setProperty(key, value) { node.style[key] = value; }}, attrs: {}, children: [], className: "",
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); }, getAttribute: key => node.attrs[key] ?? null,
      addEventListener() {}};
    Object.defineProperty(node, "firstChild", {get: () => node.children[0]});
    Object.defineProperty(node, "lastChild", {get: () => node.children[node.children.length - 1]});
    return node;
  };
  const document = {documentElement: {lang: "en"}, getElementById: id => nodes[id] ||= element("div"), createElement: element,
    createElementNS: (_, tag) => element(tag), createTextNode: text => ({text})};
  const all = node => [node, ...(node.children || []).flatMap(all)];
  const text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(text).join("");
  ui.mount({document}, {stageTitle: title => title}).render({job: {status: "running"}, flow: flexible()}, catalog);
  const chips = all(nodes.flow).filter(node => /\bchip2\b/.test(node.className));
  const skipped = chips.find(node => /\bs-untriggered\b/.test(node.className));
  assert.match(skipped.attrs["aria-label"], /^Author call · repair \(run_agent\) · not triggered · if call 3 ended regressed \/ unverified · Round 2/);
  assert.ok(all(skipped).some(node => node.tag === "i" && /\bfdot\b.*\bs-untriggered\b/.test(node.className)));
  const tags = all(nodes.flow).filter(node => node.className === "ftag").map(text);
  assert.deepEqual(tags, ["R1 · mainline", "R2", "R2", "R2"]);
  assert.ok(all(nodes.flow).some(node => node.className === "fbatch by-controller follow"));
  assert.deepEqual(["legend-untriggered", "legend-follow", "legend-skipped", "legend-rounds"].map(id => nodes[id].hidden), [false, false, true, false]);
  // A flow without either has neither legend entry.
  ui.mount({document}).render({job: {status: "running"}, flow: {...flexible(), steps: number([round(1, ["seal_contract"]), call("seal_contract")]),
    visits: [{stage: "freeze", lap: 0, steps: [0, 1], state: "done"}]}}, catalog);
  assert.deepEqual(["legend-untriggered", "legend-follow"].map(id => nodes[id].hidden), [true, true]);
});

test("a controller job's budgets say what its controller reads of them", () => {
  // freeze: what a page file of an earlier build still holds; no row is drawn for it.
  const budgets = {author_calls: {used: 2, limit: 5, left: 3}, optimizations: {used: 1, limit: 3, left: 2}, tokens: {used: 2370, limit: 50000},
    freeze: {reserve: 0.5, reserve_seconds: 3600, deadline_epoch: 10000}};
  const rows = flowNow => Object.fromEntries(ui.budgets({budgets, focus: {state: "active"}}, flowNow).map(row => [row.label, row.value]));
  const now = rows(10000 - 3600 - 600);
  assert.equal(now["Author calls"], "2 of 5 · 3 left");
  assert.equal(now["Optimization rounds"], "1 of 3 · 2 left");
  assert.equal(now["Tokens"], "2,370 of 50,000");
  assert.deepEqual(Object.keys(now), ["Author calls", "Optimization rounds", "Tokens"]);
  // A limit that is not used up and of which the rule leaves nothing says why, not "0 left".
  const held = ui.budgets({budgets: {optimizations: {used: 0, limit: 2, left: 0, withheld: "size_only"}}, focus: {state: "active"}}, 1000);
  assert.equal(held.find(row => row.label === "Optimization rounds").value, "0 of 2 · none is made for size alone");
  assert.equal(ui.budgets({budgets: {optimizations: {used: 2, limit: 2, left: 0}}, focus: {state: "active"}}, 1000)[0].value, "2 of 2 · 0 left");
  // Once the run has ended nothing is left to spend, and a job without these numbers shows none of them.
  const ended = Object.fromEntries(ui.budgets({budgets, focus: {state: "ended"}}, 1000).map(row => [row.label, row.value]));
  assert.equal(ended["Author calls"], "2 of 5");
  assert.deepEqual(ui.budgets({budgets: {author_calls: {used: 2, limit: null}}}, 0).map(row => row.value), ["2 · no limit"]);
  inChinese(() => assert.equal(Object.fromEntries(ui.budgets({budgets, focus: {}}, 10000 - 3600 - 600).map(row => [row.label, row.value]))["优化轮数"],
    "1 / 3 · 还剩 2"));
});

/* ------------------------------ run-dashboard.js ------------------------------ */
const job = (status = "running") => ({job_id: "a".repeat(32), status, phase: "controller", branch: "codex/nanolize-x",
  events: [{phase: "controller", message: "Controller round 4", time: "2026-11-10T05:00:10+00:00"}]});
const verification = (passed, failed) => ({status: failed ? "regressed" : "checks_passed", scope: "full",
  checks: {passed, failed, unverified: 0, retired: 0, total: passed + failed}});
const candidates = [
  {id: "candidate-1", current: false, selected: false, made: {by: "author", mode: "initial", parts: [], workspaces: []},
    verification: verification(6, 0), delivery_checks: "passed", installation: null, accepted: true},
  {id: "candidate-3", current: true, selected: true, made: {by: "restore", mode: "restore", restored_from: "candidate-1", parts: [], workspaces: []},
    verification: verification(6, 0), delivery_checks: "passed", installation: null, accepted: true,
    reused_evidence: {verification: {artifact: "verification-4", candidate: "candidate-1"}, checks: {artifact: "checks-5", candidate: "candidate-1"}}}];
const held = (extra = {}) => ({id: "op-40", round: 4, caller: "strategy:controller", require: "succeeded", status: "completed_with_gaps", gaps: [
  {gap: "installation_not_passed", failed: false, closable: false},
  {gap: "owner_delivery_checks_not_passed", failed: false, closable: false, excluded: ["candidate-check-2"]},
  {gap: "original_coverage_incomplete", failed: false, closable: true, stale: "it was captured under contract initial, and contract-4 is in force"},
  {gap: "current_full_behavior_comparison_missing_or_failed", failed: true, closable: true}, {gap: "a_new_gap", failed: false, closable: null}], ...extra});
const head = {candidate: "candidate-3", delivered: false, selected: {id: "candidate-3", reason: "Its files passed", by: "deliver"},
  contract: "initial", requirements_contract: "initial", owner_revision: "initial", environment_revision: 0, original_environment_revision: 0};
const ledger = (extra = {}) => ({head, candidates, rounds: [], operations: [], questions: [], revisions: [], flagged_checks: [], held: [], ...extra});
const view = (progress = {}, current = 5, status = "running") => {
  const value = {project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null, job: job(status),
    progress: {freeze: {}, limits: {}, attempts: [], counters: {}, ...progress}};
  value.model = {stages: STAGES, current, terminal: false, event_stages: value.job.events.map(() => null), calls: [], loops: {repair: 0, optimize: 0},
    states: Array.from({length: 6}, (_, i) => i < current ? "done" : i === current ? "active" : "pending")};
  return value;
};
const stage = (value, index) => dashboard.stageFlow(value, dashboard.model(value), index);
const titled = id => (STAGES.find(item => item.id === id) || {}).title || id;

test("each round names its calls' conditions, a call not triggered, and the delegation it made", () => {
  const rows = dashboard.controllerRows([
    {round: 1, outcome: "applied", calls: [], follow: {until: "freeze", max_steps: 10, taken: 3, steps: [{tool: "create_workspace", status: "ok"},
      {tool: "capture_baseline", status: "ok"}, {tool: "seal_contract", status: "ok"}], stopped: {reason: "stage", tool: "run_agent", stage: "rewrite"}}},
    {round: 2, outcome: "applied", calls: [{tool: "compare_behavior", status: "ok"},
      {tool: "run_agent", status: "not_triggered", when: {call: 1, outcome: ["regressed"]}},
      {tool: "deliver", status: "blocked", when: {call: 1, outcome: ["checks_passed"]}}]},
    {round: 3, outcome: "applied", calls: [{tool: "run_checks", status: "ok"}],
      follow: {until: "deliver", max_steps: 20, taken: 0, steps: [], stopped: null}}], titled);
  assert.equal(rows[0].calls, "the mainline up to Freeze contract: create_workspace → capture_baseline → seal_contract · "
    + "stopped: the mainline's next step, run_agent, is past Freeze contract");
  assert.equal(rows[1].calls, "compare_behavior, run_agent (if call 1 ended regressed: not triggered), deliver (if call 1 ended checks passed: blocked)");
  assert.equal(rows[2].calls, "run_checks · then the mainline up to Deliver: no step · still delegating");
  // A round without a delegation reads as before.
  assert.equal(dashboard.controllerRows([{round: 4, outcome: "applied", calls: [{tool: "run_agent", status: "ok"}]}])[0].calls, "run_agent");
  inChinese(() => assert.equal(dashboard.controllerRows([{round: 2, outcome: "applied",
    calls: [{tool: "run_agent", status: "not_triggered", when: {call: 1, outcome: ["regressed"]}}]}])[0].calls,
    "run_agent (仅当第 1 个调用的结果是 regressed: 未触发)"));
});

test("a candidate row names the candidate its reused evidence was observed on, and a selection the delivery made", () => {
  const [first, restored] = dashboard.candidateRows(candidates, "deliver");
  assert.deepEqual([first.suite, first.delivery, first.reused], ["6 passed", "passed", false]);
  assert.deepEqual([restored.id, restored.suite, restored.delivery, restored.install, restored.reused],
    ["candidate-3 · current · selected by the delivery", "6 passed · reused from candidate-1", "passed · reused from candidate-1", "—", true]);
  assert.equal(dashboard.candidateRows(candidates)[1].id, "candidate-3 · current · selected", "a selection of the controller's own");
  // Stages 04 and 05 say who selected it; stage 06 says that the delivery did, as nothing was selected.
  const progress = {ledger: ledger()};
  for (const index of [3, 4]) {
    const out = stage(view({...progress, attempts: [{n: 1}]}, 4), index);
    assert.deepEqual(out.chips.find(([label]) => label === "Selected candidate"), ["Selected candidate", "candidate-3 · selected by the delivery · Its files passed"]);
    assert.equal(out.selectedBy, "deliver");
  }
  assert.deepEqual(stage(view(progress), 5).chips, [["Selected candidate", "candidate-3 · selected by the delivery itself, as no candidate was selected"]]);
  const own = {ledger: ledger({head: {...head, selected: {id: "candidate-3", reason: "Chosen"}}})};
  assert.equal(stage(view(own), 5).chips, null, "a selection of the controller's own adds nothing to stage 06");
  inChinese(() => assert.equal(dashboard.candidateRows(candidates, "deliver")[1].suite, "6 通过 · 复用自 candidate-1"));
});

test("stage 06 lists the deliveries require held back with what they would have been and each gap", () => {
  const out = stage(view({ledger: ledger({held: [held()]})}), 5);
  const [item] = out.items.filter(entry => entry.label.startsWith("Delivery held back"));
  assert.deepEqual([item.kind, item.label, item.status, item.value],
    ["gate", "Delivery held back: require succeeded", "gap", "would be Completed with gaps · round 4 · op-40"]);
  assert.match(item.rule, /^a succeeded delivery — Not delivered and nothing changed/);
  assert.deepEqual(item.criteria, [
    {label: "Installation not passed — no tool of the job can close it", status: "skipped"},
    {label: "Owner delivery checks not passed — no tool of the job can close it — excluded by the owner: candidate-check-2", status: "skipped"},
    {label: "Original coverage or baseline incomplete — a tool can still close it — stale baseline: it was captured under contract initial, and contract-4 is in force",
      status: "gap"},
    {label: "No passing full comparison of the current code — an observed failure", status: "failed"},
    {label: "a new gap", status: "gap"}]);
  // The newest three whole, newest first; the others counted. An owner's call is named by who made it.
  const many = stage(view({ledger: ledger({held: [1, 2, 3, 4, 5].map(n => held({id: "op-" + n, round: null, caller: "owner", require: "no_failures"}))})}), 5);
  assert.deepEqual(many.items.filter(entry => entry.label.startsWith("Delivery held back")).map(entry => entry.value),
    ["would be Completed with gaps · called by the owner · op-5", "would be Completed with gaps · called by the owner · op-4",
      "would be Completed with gaps · called by the owner · op-3"]);
  assert.deepEqual(many.items.filter(entry => entry.kind === "note").map(entry => entry.label), ["2 earlier deliveries held back"]);
  // A delivered job shows them after its outcome; a job that held back none says nothing of them.
  const delivered = view({ledger: ledger({held: [held()]})}, 5, "completed_with_gaps");
  delivered.model.terminal = true;
  delivered.job.result = {summary: "Delivered with gaps"};
  const labels = stage(delivered, 5).items.map(entry => entry.label);
  assert.ok(labels.indexOf("Delivery held back: require succeeded") > labels.findIndex(label => label.startsWith("Outcome")));
  assert.equal(stage(view({ledger: ledger()}), 5).items.length, 0);
  inChinese(() => {
    const [shown] = stage(view({ledger: ledger({held: [held()]})}), 5).items;
    assert.deepEqual([shown.label, shown.value], ["交付被拦下：require succeeded", "交付的话会是 完成但有缺口 · 第 4 轮 · op-40"]);
    assert.equal(shown.criteria[0].label, "安装检查没有通过 — job 的工具补不上");
  });
});

test("a flagged check shows the evidence the controller cited", () => {
  const flagged = [{check: "check-1", reason: "It pins the order of keys", evidence: ["verification-3", "checks-4"]},
    {check: "check-2", reason: "Too strict", evidence: []}];
  const out = stage(view({ledger: ledger({flagged_checks: flagged})}, 4), 4);
  assert.deepEqual(out.items.filter(entry => entry.label.startsWith("Flagged check")).map(entry => entry.value),
    ["It pins the order of keys · evidence verification-3, checks-4", "Too strict"]);
});

test("stage 03 names every call of a design that ran more than once, and why one did not run", () => {
  const record = (accepted, leaves, extra = {}) => ({recorded: true, accepted, leaves, pinned: 0, rejected: 0, finished: 0, lost: {}, ...extra});
  const designed = {...record(1, 1, {rejected: 2}), calls: [{...record(0, 0, {rejected: 2}), designed_for: ["extra"], designed_for_total: 1},
    {...record(1, 1), designed_for: ["extra"], designed_for_total: 1}]};
  const calls = [{outcome: "not_run", status: "ok", reason: "no_target", leaves: ["core"], round: 2},
    {outcome: "done", status: "ok", leaves: ["extra"], round: 2, record: 0}, {outcome: "done", status: "ok", leaves: null, round: 3, record: 1},
    {outcome: "blocked", status: "blocked", leaves: null, round: 4}];
  const design = (freeze, status = "running") => stage(view({freeze: {worktree: true, ...freeze}}, 2, status), 2).items.find(entry => entry.label === "Test design");
  const shown = design({designed_tests: designed, design_calls: calls});
  assert.deepEqual([shown.status, shown.value], ["done", "1 test accepted for 1 leaf · 2 rejected"]);
  assert.match(shown.rule, /Before the seal a controller job may design again/);
  assert.deepEqual(shown.criteria, [
    {label: "Call 1 · round 2 · leaves core · not run: no leaf left to design for", status: "skipped"},
    {label: "Call 2 · round 2 · designed for extra · no test accepted · 2 rejected", status: "gap"},
    {label: "Call 3 · round 3 · designed for extra · 1 test accepted for 1 leaf", status: "done"},
    {label: "Call 4 · round 4 · every open leaf · blocked", status: "gap"}]);
  // A design that ran no designer says why; one that ran once reads as before; policy-off calls add nothing.
  const none = design({designed_tests: null, design_calls: [{outcome: "not_run", status: "ok", reason: "no_test_template", leaves: null, round: 1}]});
  assert.deepEqual([none.status, none.value, none.criteria], ["skipped", "not run: no check shows how to run one test file", undefined]);
  // A design that ended for its test runner says so in words (before, the page showed the reason's code).
  for (const [reason, said] of [["test_runner_not_installed", "the test runner of the design's command is not installed"],
                                ["designed_form_not_available", "no test file is designed for the project's test runner yet"]]) {
    const ended = design({designed_tests: null, design_calls: [{outcome: "not_run", status: "ok", reason, leaves: null, round: 1}]});
    assert.equal(ended.value, "not run: " + said);
  }
  const once = design({designed_tests: record(2, 2), design_calls: [{outcome: "done", status: "ok", leaves: null, round: 1, record: 0}]});
  assert.deepEqual([once.value, once.criteria], ["2 tests accepted for 2 leaves", undefined]);
  assert.doesNotMatch(once.rule, /design again/);
  assert.equal(design({designed_tests: null, design_calls: [{outcome: "not_run", status: "ok", reason: "design_off", leaves: null, round: 1}]}), undefined);
  assert.equal(design({designed_tests: null}), undefined, "a fixed job's freeze reads as before");
  inChinese(() => {
    const zh = stage(view({freeze: {worktree: true, designed_tests: designed, design_calls: calls}}, 2), 2).items.find(entry => entry.label === "测试设计");
    assert.equal(zh.criteria[0].label, "第 1 次调用 · 第 2 轮 · 叶节点 core · 未运行：没有还需要设计测试的叶节点");
  });
});

test("stage 03 shows the capture after a design as a step of its own: owed, captured, or ended with the designs dropped", () => {
  // A design ends when its tests are committed; the baseline is captured again by the next step. Before: the
  // design captured it itself and its call's line said which baseline that was.
  const record = (accepted, leaves) => ({recorded: true, accepted, leaves, pinned: 0, rejected: 0, finished: 0, lost: {}});
  const freeze = calls => ({worktree: true, designed_tests: {...record(3, 2), calls: calls.map(() => ({...record(1, 1), designed_for: ["core"], designed_for_total: 1}))},
    design_calls: calls.map((call, index) => ({outcome: "done", status: "ok", leaves: null, round: index + 1, record: index, ...call}))});
  const items = (calls, status = "running") => stage(view({freeze: freeze(calls)}, 2, status), 2).items;
  const again = calls => items(calls).find(entry => entry.label === "Baseline with the designed tests");
  const lines = calls => items(calls).find(entry => entry.label === "Test design").criteria.map(line => line.label);
  // Owed: the design committed files and no capture ended since.
  const owed = [{committed: {tests: 2, scenarios: 1, performance: 0}, recapture_owed: true}, {committed: {tests: 1}, recapture_owed: true}];
  assert.deepEqual([again(owed).kind, again(owed).value], ["step", "to be captured"]);
  assert.notEqual(again(owed).status, "done");
  assert.match(again(owed).rule, /captured again as a step of its own before the seal$/);
  assert.deepEqual(lines(owed), ["Call 1 · round 1 · designed for core · 1 test accepted for 1 leaf · its baseline is still to be captured",
    "Call 2 · round 2 · designed for core · 1 test accepted for 1 leaf · its baseline is still to be captured"]);
  // Captured: which baseline, and what it left open.
  const captured = [{recapture_owed: true}, {baseline: "baseline-3", missing_leaves: 1}];
  assert.deepEqual([again(captured).status, again(captured).value], ["done", "captured baseline-3"]);
  assert.equal(lines(captured)[1], "Call 2 · round 2 · designed for core · 1 test accepted for 1 leaf · captured baseline-3 · 1 leaf still without a valid test");
  assert.match(lines([{baseline: "baseline-2", missing_leaves: 0}, {baseline: "baseline-3", missing_leaves: 0}])[0], / · captured baseline-2 · every leaf has a valid test$/);
  // The original changed under the capture: the designed files went, and the page says so instead of a baseline.
  const changed = "original_changed_in_baseline";
  const dropped = [{baseline: "baseline-1", missing_leaves: 2, dropped: {tests: 3, performance: 1, reason: changed}},
    {baseline: "baseline-1", missing_leaves: 2, dropped: {tests: 3, reason: changed}}];
  assert.deepEqual([again(dropped).status, again(dropped).value], ["gap", "designed tests dropped: the original changed during the capture"]);
  assert.equal(lines(dropped)[0], "Call 1 · round 1 · designed for core · 1 test accepted for 1 leaf · its files were dropped: the original changed during the capture");
  // Every designed file went for another cause: the page says that cause. Before, it said of every capture that
  // dropped a file that the original had changed, also of one whose designed files broke a check of the project.
  // (A design's calls are listed where a job made more than one: the line of the first of two that one capture paid.)
  const line = calls => lines([calls[0], calls[0]])[0];
  const whole = reason => [{baseline: "baseline-1", missing_leaves: 2, dropped: {tests: 2, performance: 0, reason}}];
  assert.deepEqual([again(whole("breaks_retained_check")).status, again(whole("breaks_retained_check")).value],
    ["gap", "designed tests dropped: they broke a check of the project"]);
  assert.match(line(whole("designed_tests_fail_baseline")), / · its files were dropped: their own checks did not pass in the capture, or not the same way in every run$/);
  // A record that names no cause (a job of before the capture said one) is given none, and a word the page does not know neither.
  for (const record of [{tests: 3, performance: 1}, {tests: 3, reason: "a_cause_of_tomorrow"}]) {
    const unnamed = [{baseline: "baseline-1", missing_leaves: 2, dropped: record}];
    assert.deepEqual([again(unnamed).status, again(unnamed).value], ["gap", "designed tests dropped after the capture"]);
    assert.match(line(unnamed), / · 1 test accepted for 1 leaf · its files were dropped after the capture$/);
  }
  // Some designed files went and others stay: the baseline was captured with those, and the design is no gap.
  // The line says which baseline, how many files went and why, how many designed tests stay, and what is open.
  const some = [{baseline: "baseline-3", missing_leaves: 1, dropped: {tests: 1, performance: 0, kept: 11, reason: "designed_tests_fail_baseline"}}];
  assert.deepEqual([again(some).status, again(some).value], ["done",
    "captured baseline-3 · 1 designed file taken out again (their own checks did not pass in the capture, or not the same way in every run) · designed tests that stay: 11"]);
  assert.equal(line(some), "Call 1 · round 1 · designed for core · 1 test accepted for 1 leaf · captured baseline-3 · 1 designed file taken out again "
    + "(their own checks did not pass in the capture, or not the same way in every run) · designed tests that stay: 11 · 1 leaf still without a valid test");
  // Files that went for more than one cause: each is said, in the order the capture gives them.
  const both = [{baseline: "baseline-4", missing_leaves: 0, dropped: {tests: 3, performance: 0, kept: 2, reason: "designed_tests_fail_baseline",
    also: ["breaks_retained_check"]}}];
  assert.equal(again(both).value, "captured baseline-4 · 3 designed files taken out again (their own checks did not pass in the capture, or not the same way in every run; "
    + "they broke a check of the project) · designed tests that stay: 2");
  assert.match(line(both), / · designed tests that stay: 2 · every leaf has a valid test$/);
  // No designed test stays where only performance files do (kept 0): that design left no test, which is the gap.
  const none = [{baseline: "baseline-3", missing_leaves: 1, dropped: {tests: 1, performance: 0, kept: 0, reason: "designed_tests_fail_baseline"}}];
  assert.deepEqual([again(none).status, again(none).value], ["gap", "designed tests dropped: their own checks did not pass in the capture, or not the same way in every run"]);
  inChinese(() => {
    assert.equal(stage(view({freeze: freeze(some)}, 2), 2).items.find(entry => entry.label === "带上设计出的测试的基线").value,
      "重新采集了 baseline-3 · 又取出了 1 个设计出的文件（它们自己的检查在这次采集中没有通过，或者各次运行的结果不一样） · 留下的设计出的测试：11");
    assert.equal(stage(view({freeze: freeze(whole("breaks_retained_check"))}, 2), 2).items.find(entry => entry.label === "带上设计出的测试的基线").value,
      "设计出的测试已被丢弃：它们让项目自己的一项检查失败了");
    // Every sentence of a capture that took files out, in Chinese: both rows for a changed original, for a record
    // without a cause, and for several files with two causes (the marks between the parts are the translation's).
    const row = (calls, label) => stage(view({freeze: freeze(calls)}, 2), 2).items.find(entry => entry.label === label);
    const zh = calls => [row(calls, "带上设计出的测试的基线").value, row([calls[0], calls[0]], "测试设计").criteria[0].label.split(" · ").slice(4).join(" · ")];
    assert.deepEqual(zh(dropped), ["设计出的测试已被丢弃：采集期间原版发生了变化", "它的文件已被丢弃：采集期间原版发生了变化"]);
    assert.deepEqual(zh([{baseline: "baseline-1", missing_leaves: 2, dropped: {tests: 3}}]),
      ["设计出的测试在采集后已被丢弃", "它的文件在采集后已被丢弃"]);
    assert.deepEqual(zh(both), [
      "重新采集了 baseline-4 · 又取出了 3 个设计出的文件（它们自己的检查在这次采集中没有通过，或者各次运行的结果不一样；它们让项目自己的一项检查失败了） · 留下的设计出的测试：2",
      "重新采集了 baseline-4 · 又取出了 3 个设计出的文件（它们自己的检查在这次采集中没有通过，或者各次运行的结果不一样；它们让项目自己的一项检查失败了） · 留下的设计出的测试：2 · 每个叶节点都有有效测试"]);
  });
  // A design that committed nothing has no such step.
  assert.equal(again([{}, {}]), undefined);
  inChinese(() => assert.equal(stage(view({freeze: freeze(owed)}, 2), 2).items.find(entry => entry.label === "带上设计出的测试的基线").value, "待采集"));
});

test("stage 03 says how far a long freeze step has come while it runs", () => {
  const during = progress => {
    const value = view({freeze: {worktree: true}}, 2);
    value.job.step_progress = progress;
    return stage(value, 2).now;
  };
  assert.equal(during({tool: "capture_baseline", stage: "checks"}), "Capturing the baseline: checks.");
  assert.equal(during({tool: "capture_baseline", stage: "knockouts", knockouts: {pairs: "declared", leaves: 40, leaves_done: 12, kills_to_confirm: 3}}),
    "Capturing the baseline: knockouts, 12 of 40 leaves.");
  assert.equal(during({tool: "capture_baseline", stage: "knockouts", knockouts: {leaves: 40}}), "Capturing the baseline: knockouts, 0 of 40 leaves.");
  // On a compute node the knockouts are one batch: only how many leaves it covers is known.
  assert.equal(during({tool: "capture_baseline", stage: "knockouts", knockouts: {place: "compute_node", leaves: 40}}),
    "Capturing the baseline: knockouts of 40 leaves on a compute node.");
  assert.equal(during({tool: "capture_baseline", stage: "knockouts"}), "Capturing the baseline: checks.", "knockouts that report nothing yet");
  // After its checks and knockouts a capture makes the job's scope baseline, which may take as long. Before: the
  // page said "Capturing the baseline: checks." of it, as of any stage of a capture it does not know.
  const scoping = "Capturing the baseline: the scope baseline (the retained checks, run on the original without what the selection removes).";
  assert.equal(during({tool: "capture_baseline", stage: "scope_baseline"}), scoping);
  assert.equal(during({tool: "capture_baseline", stage: "scope_baseline", knockouts: {leaves: 40, leaves_done: 40}}), scoping, "no knockouts are said of it");
  assert.equal(during({tool: "design_leaf_tests", stage: "scope_baseline"}), "Designing tests: scope baseline.", "the stage is a capture's");
  for (const stage of ["a_stage_of_tomorrow", "toString", "scope_baseline ", 3, null])
    assert.equal(during({tool: "capture_baseline", stage}), "Capturing the baseline: checks.", String(stage));
  inChinese(() => assert.equal(during({tool: "capture_baseline", stage: "scope_baseline"}), "正在采集基线：范围基线（在去掉被排除部分的原版上运行保留的检查）。"));
  // A design says "design" for the step as a whole, and the knockouts of a trial while its matrix runs.
  assert.equal(during({tool: "design_leaf_tests", stage: "design"}), "Designing tests.");
  assert.equal(during({tool: "design_leaf_tests"}), "Designing tests.");
  assert.equal(during({tool: "design_leaf_tests", stage: "design", round: 2}), "Designing tests, round 2.");
  assert.equal(during({tool: "design_leaf_tests", stage: "design", knockouts: {pairs: "declared", leaves: 5, leaves_done: 2}}),
    "Designing tests: knockouts, 2 of 5 leaves.");
  assert.equal(during({tool: "design_leaf_tests", stage: "trial", round: 2}), "Designing tests: trial, round 2.");
  assert.equal(during({tool: "design_leaf_tests", stage: "final_trial", round: 3, knockouts: {leaves: 5, leaves_done: 2}}),
    "Designing tests: final trial (knockouts, 2 of 5 leaves), round 3.");
  assert.equal(during({tool: "design_leaf_tests", stage: "review"}), "Designing tests: review.");
  inChinese(() => assert.equal(during({tool: "design_leaf_tests", stage: "design"}), "正在设计测试。"));
  // Without a report, or of a step the page has no words for, the line is what it was.
  const plain = during(undefined);
  assert.equal(during({tool: "seal_contract"}), plain);
  assert.equal(during({}), plain);
  assert.equal(during({tool: "design_leaf_tests", stage: "designers", round: 1}), "Designing tests: designer sessions, round 1.");
  assert.equal(during({tool: "design_leaf_tests", stage: "a_new_stage"}), "Designing tests: a new stage.", "a stage the page does not know is shown as named");
  assert.equal(during({tool: "design_leaf_tests", stage: "toString"}), "Designing tests: toString.");
  inChinese(() => assert.equal(during({tool: "capture_baseline", stage: "knockouts", knockouts: {leaves: 40, leaves_done: 12}}),
    "正在采集基线：敲除，40 个叶节点中已完成 12 个。"));
  inChinese(() => assert.equal(during({tool: "design_leaf_tests", stage: "final_trial", round: 3}), "正在设计测试：最终试跑，第 3 轮。"));
});

/* A minimal document for the browser part (as in run-dashboard-ledger.test.cjs). */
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
  page.all = node => [node, ...(node.children || []).flatMap(page.all)];
  return page;
}
const settle = () => new Promise(resolve => setImmediate(resolve));

test("the page renders the reuse note under the candidates and the delegation in the rounds table", async () => {
  const value = view({ledger: ledger({rounds: [{round: 1, outcome: "applied", calls: [],
    follow: {until: "freeze", max_steps: 10, taken: 1, steps: [{tool: "create_workspace", status: "ok"}], stopped: {reason: "owner"}}}]}),
    attempts: [{n: 1}]}, 4);
  const page = fakePage(value), handle = dashboard.start(page.win);
  await settle();
  handle.stop();
  const detail = page.elements["detail-main"], shown = page.text(detail);
  assert.match(shown, /candidate-3 · current · selected by the delivery/);
  assert.match(shown, /6 passed · reused from candidate-1/);
  assert.ok(page.all(detail).some(node => node.className === "table-note" && /^Reused: observed on another candidate/.test(page.text(node))));
  assert.match(shown, /the mainline up to Freeze contract: create_workspace · stopped: the owner acted/);
  // Without reuse there is no note.
  const plain = fakePage(view({ledger: ledger({candidates: [candidates[0]]}), attempts: [{n: 1}]}, 4)), again = dashboard.start(plain.win);
  await settle();
  again.stop();
  assert.ok(!plain.all(plain.elements["detail-main"]).some(node => node.className === "table-note"));
});

/* What the page gives the flow when it mounts it (run-dashboard.js, start: the hooks of NanolizeRunFlow.mount). */
async function hooksGiven() {
  let given = null;
  const page = fakePage(view({ledger: ledger(), attempts: [{n: 1}]}, 4));
  page.win.NanolizeRunFlow = {...ui, mount: (win, hooks) => { given = hooks; return {render() {}, tick() {}}; }};
  const handle = dashboard.start(page.win);
  await settle();
  handle.stop();
  return given;
}

/* A round's advice is named in the flow's Activity list and in why a delegation stopped (run-flow.js) and in
   the controller's table (run-dashboard.js). The flow took the advice's id for its name, so an advice to
   optimize read "task optimization" there, in English on the Chinese page too, and "Optimization" in the
   table. The page hands the flow its own names (hooks.adviceName). */
test("an advice has one name on the page, in both scripts and both languages", async () => {
  const ACTIONS = ["initial", "behavior_repair", "delivery_repair", "performance_repair", "task_optimization", "restore", "restore_best",
    "deliver", "verify", "fail", "pause"];
  const advised = action => ({...flexible(), steps: number([round(1, ["run_agent", "save_candidate"], {advice: action, followed: true}),
    call("run_agent"), call("save_candidate", {index: 1})])});
  const note = action => ui.feed(advised(action), catalog, "decisions")[0].notes[0];
  const stopped = action => ({reason: "decision", action});
  const title = id => ({verify: "Verify & repair"})[id] || id;
  const given = await hooksGiven();
  assert.equal(given.adviceName, dashboard.adviceName);
  const nodes = {}, document = {documentElement: {lang: "en"}, getElementById: id => nodes[id] ||= {dataset: {}, style: {}, attrs: {}, children: []}};
  const told = lang => { document.documentElement.lang = lang; ui.mount({document}, given); dashboard.setLocale(lang); };
  try {
    told("en");
    assert.equal(note("task_optimization"), "advice: Optimization · followed");
    assert.equal(ui.stopText(stopped("task_optimization"), "verify", ui.names(catalog)),
      "the advice decides Optimization, which is the controller's to choose");
    assert.equal(dashboard.controllerRows([{round: 1, outcome: "applied", calls: [], advice: "task_optimization", followed: true}], title)[0].advice,
      "Optimization · followed");
    for (const action of ACTIONS) {
      assert.equal(note(action), "advice: " + dashboard.adviceName(action) + " · followed");
      assert.equal(ui.stopText(stopped(action), "verify", ui.names(catalog)), dashboard.stopText(stopped(action), "verify", title));
      assert.doesNotMatch(dashboard.adviceName(action), /_/, action + " has a name of its own");
    }
    told("zh-CN");
    assert.equal(note("task_optimization"), "建议：优化 · 已采纳");
    assert.equal(ui.stopText(stopped("task_optimization"), "verify", ui.names(catalog)), "建议的下一步是 优化，这要由 controller 决定");
    for (const action of ACTIONS) {
      assert.equal(note(action), "建议：" + dashboard.adviceName(action) + " · 已采纳");
      assert.equal(ui.stopText(stopped(action), "verify", ui.names(catalog)), dashboard.stopText(stopped(action), "verify", title));
      assert.doesNotMatch(dashboard.adviceName(action), /[A-Za-z]/, action + " has a Chinese name");
    }
  } finally {
    // A flow mounted without the page's names says the advice's id in words, as before it is mounted.
    document.documentElement.lang = "en"; dashboard.setLocale("en");
    ui.mount({document});
  }
  assert.equal(note("task_optimization"), "advice: task optimization · followed");
});

/* How far a long freeze step has come is said in stage 03 (run-dashboard.js: stepText) and in the line under the
   run's sentence (run-flow.js: sentence). The flow has no words of its own for it: the page hands it its own
   (hooks.stepProgress). No test saw whether it does: the flow's own test passes a stand-in for the hook, so a
   page that handed nothing over passed every test, and the line under the sentence said nothing of the step. */
test("the page hands the flow its own words for how far a long step has come", async () => {
  const given = await hooksGiven();
  assert.equal(typeof given.stepProgress, "function");
  const far = progress => { const value = view({freeze: {worktree: true}}, 2); value.job.step_progress = progress; return value; };
  const knockouts = {tool: "capture_baseline", stage: "knockouts", knockouts: {leaves: 40, leaves_done: 12}};
  assert.equal(given.stepProgress(far({tool: "capture_baseline", stage: "checks"})), "Capturing the baseline: checks.");
  assert.equal(given.stepProgress(far(knockouts)), "Capturing the baseline: knockouts, 12 of 40 leaves.");
  inChinese(() => assert.equal(given.stepProgress(far(knockouts)), "正在采集基线：敲除，40 个叶节点中已完成 12 个。"));
  // They are what stage 03 says of the same step, in both languages.
  for (const progress of [knockouts, {tool: "design_leaf_tests", stage: "final_trial", round: 3}]) {
    assert.equal(given.stepProgress(far(progress)), stage(far(progress), 2).now);
    inChinese(() => assert.equal(given.stepProgress(far(progress)), stage(far(progress), 2).now));
  }
  // A comparison counts its checks: how many have their result, of how many, and how many may run at once.
  const comparing = checks => far({tool: "compare_behavior", stage: "checks", checks});
  assert.equal(given.stepProgress(comparing({total: 61, done: 12, at_once: 8})), "Comparing with the original: 12 of 61 checks done, up to 8 at once.");
  assert.equal(given.stepProgress(comparing({total: 61, done: 60, at_once: 1})), "Comparing with the original: 60 of 61 checks done, one at a time.");
  assert.equal(given.stepProgress(comparing({total: 61, done: 0, at_once: 6, place: "compute_node"})), "Comparing with the original: 61 checks on a compute node.");
  inChinese(() => assert.equal(given.stepProgress(comparing({total: 61, done: 12, at_once: 8})), "正在与原版比较：61 项检查已完成 12 项，最多同时 8 项。"));
  assert.equal(given.stepProgress(far({tool: "compare_behavior", stage: "checks"})), "", "before the batch has counted its checks");
  // None for a job that reports nothing, for a step the page has no words for, and before a job exists.
  assert.deepEqual([far(undefined), far({tool: "seal_contract"}), {job: null}].map(given.stepProgress), ["", "", ""]);
  // The flow puts them under the run's sentence while that step is the one that runs.
  const freezing = {...flexible(), steps: number([call("capture_baseline", {by: "policy", round: null, index: null, status: "running", state: "active",
    outcome: null, tone: "neutral"})]), focus: {state: "active", actor: "worker", stage: "freeze", what: "capture_baseline", step: 0, by: "policy"}};
  assert.equal(ui.sentence(far(knockouts), freezing, catalog, null, given.stepProgress).sub,
    "the mainline's step · Capturing the baseline: knockouts, 12 of 40 leaves.");
});

test("a screen that cleared reads as its checks passing; a call names the candidate it ran on; workspace authors are counted", () => {
  const name = ui.names(catalog);
  const screen = call("compare_behavior", {outcome: "unverified", candidate: "candidate-2", detail: {scope: "targeted", cleared: true}});
  const flow = {...flexible(), steps: number([round(1, ["compare_behavior"]), screen])};
  const [row] = ui.feed(flow, catalog).filter(item => item.kind === "tool");
  assert.deepEqual([row.outcome, row.tone], ["unverified (the named checks passed)", "good"]);
  assert.equal(ui.stepLabel(screen, name), "Compare with the original · screen");
  const parallel = call("compare_behavior", {tool: "run_workspace_agents", actor: "author", detail: {requests: 2}});
  assert.equal(ui.stepLabel(parallel, name), "run_workspace_agents · 2 authors");
  assert.equal(ui.stepLabel({...parallel, detail: {requests: 1}}, name), "run_workspace_agents · 1 author");
  const running = {...flow, steps: number([round(1, ["run_workspace_agents"]), {...parallel, status: "running", state: "active", outcome: null}]),
    focus: {state: "active", actor: "author", stage: "rewrite", what: "run_workspace_agents", step: 1, by: "controller"}};
  assert.equal(ui.sentence({job: {status: "running"}}, running, catalog).text, "2 authors are writing in parallel, each in a workspace of its own");
  inChinese(() => assert.equal(ui.feed(flow, catalog).filter(item => item.kind === "tool")[0].outcome, "unverified (所选的检查都通过了)"));
});

test("an accepting design call names the baseline it captured and the leaves it left open; stage 06 names reused evidence", () => {
  const design = stage(view({freeze: {worktree: true, designed_tests: null, design_calls: [
    {outcome: "not_run", status: "ok", reason: "no_target", leaves: null, round: 1},
    {outcome: "done", status: "ok", leaves: null, round: 2, baseline: "baseline-7", missing_leaves: 1},
    {outcome: "done", status: "ok", leaves: null, round: 3, baseline: "baseline-9", missing_leaves: 0}]}}, 2), 2)
    .items.find(entry => entry.label === "Test design");
  assert.deepEqual(design.criteria.map(line => line.label), ["Call 1 · round 1 · every open leaf · not run: no leaf left to design for",
    "Call 2 · round 2 · every open leaf · done · captured baseline-7 · 1 leaf still without a valid test",
    "Call 3 · round 3 · every open leaf · done · captured baseline-9 · every leaf has a valid test"]);
  const delivered = view({ledger: ledger()}, 5, "completed_with_gaps");
  delivered.model.terminal = true;
  delivered.job.result = {summary: "Delivered", reused_evidence: {verification: {artifact: "verification-4", candidate: "candidate-1"},
    checks: {artifact: "checks-5", candidate: "candidate-1"}}};
  const reused = stage(delivered, 5).items.find(entry => entry.label === "Evidence of the same code");
  assert.deepEqual([reused.status, reused.value], ["done",
    "the comparison observed on candidate-1 (verification-4) · the owner's delivery checks observed on candidate-1 (checks-5)"]);
  delivered.job.result = {summary: "Delivered"};
  assert.equal(stage(delivered, 5).items.find(entry => entry.label === "Evidence of the same code"), undefined);
});

test("the full suite gate of stage 05 reads a comparison reused from a candidate with the same content", () => {
  const out = stage(view({ledger: ledger(), attempts: [{n: 3}]}, 4), 4);
  const gate = out.items.find(entry => entry.key === "full-suite");
  assert.deepEqual([gate.status, gate.value], ["done", "6 passed · reused from candidate-1"]);
  const own = stage(view({ledger: ledger({candidates: [{...candidates[1], reused_evidence: undefined}]}), attempts: [{n: 3}]}, 4), 4);
  assert.equal(own.items.find(entry => entry.key === "full-suite").status, "pending", "its own record, as before: none yet");
});

/* ------------------------------ plan S7's results (part 2) ------------------------------ */
test("a step's notes say what a controller job's tool returned beyond its outcome", () => {
  const steps = number([round(1, ["compare_behavior", "run_checks", "seal_contract"]),
    call("compare_behavior", {outcome: "regressed", detail: {scope: "full", size: {total_tokens: 16, retained_percent: 4.82, status: "met",
      complete: true}, unverified: {missing_result: 2}}}),
    call("compare_behavior", {tool: "run_checks", index: 1, outcome: "passed", detail: {seconds: {"check-1": 1.25, "candidate-check-1": 0.4}}}),
    call("seal_contract", {index: 2, detail: {caps: 2}}),
    call("design_leaf_tests", {index: 3, outcome: "done", detail: {sessions: {started: 3, completed: 2, failed: {timeout: 1}}, missing_leaves: 1}}),
    call("capture_baseline", {index: 4, outcome: "ready", detail: {usable: false}})]);
  const rows = Object.fromEntries(ui.feed({...flexible(), steps}, catalog).filter(row => row.kind === "tool").map(row => [row.n, row.notes]));
  assert.deepEqual(rows[1].slice(1), ["16 tokens · 4.8% of the original · size target met", "2 unverified: missing result"]);
  assert.deepEqual(rows[2].slice(1), ["timed: check-1 1.3 s, candidate-check-1 0.4 s"]);
  assert.deepEqual(rows[3].slice(1), ["2 caps on the delivery"]);
  assert.deepEqual(rows[4].slice(1), ["3 sessions · not completed: timeout 1", "1 leaf without a valid test"]);
  assert.deepEqual(rows[5].slice(1), ["no usable oracle"]);
  inChinese(() => assert.deepEqual(ui.feed({...flexible(), steps}, catalog).find(row => row.n === 5).notes.slice(1), ["不能作为行为基准"]));
});

test("stage 03 shows the freeze's steps and policy, the baseline's usability and the seal's caps, and no step that writes test facts", () => {
  const freeze = {worktree: true, workspace: {readiness: "ready", readiness_issues: ["mixed_checks"],
      freeze_steps: ["create_workspace", "capture_baseline", "seal_contract"], leaf_test_policy: {design: false, strict: true}},
    usability: {usable: false, problems: ["selected leaf extra has no valid test"], problems_total: 2, leaves_without_valid_test: ["extra"],
      knockouts_not_evaluated: 3, docstring_example_cases: 0},
    caps: [{gap: "installation_not_passed", reason: "not_configured"}, {gap: "behavior_obligations_incomplete", reason: "no_valid_test",
      capabilities: ["extra"]}]};
  const out = stage(view({freeze, ledger: ledger()}, 2), 2);
  const chips = Object.fromEntries(out.chips);
  assert.deepEqual([chips["Readiness audit"], chips["Freeze steps"], chips["Leaf test policy"]],
    ["ready · mixed_checks", "create_workspace → capture_baseline → seal_contract", "design off · strict"]);
  // A job that an earlier version ran is named as such: its page is worded as this version words a job.
  const marked = stage(view({freeze, earlier_version: true, ledger: ledger()}, 2), 2).items[0];
  assert.deepEqual([marked.kind, marked.label, marked.status], ["note", "Run by an earlier version of nanolize", "gap"]);
  assert.match(marked.rule, /is this version's wording, not that job's$/);
  assert.equal(out.items.find(entry => entry.label === "Run by an earlier version of nanolize"), undefined);
  // Before: an item "Test facts" with every call of the fact step, and "facts on" in the policy. A record of
  // such calls (a job of an earlier version) adds no item.
  const earlier = stage(view({freeze: {...freeze, fact_calls: [{outcome: "done", status: "ok", round: 2, checks: 2, facts: 9}],
    workspace: {...freeze.workspace, leaf_test_policy: {facts: true, design: true, strict: false}}}, ledger: ledger()}, 2), 2);
  assert.equal(earlier.items.find(entry => /fact/i.test(entry.label)), undefined);
  assert.equal(Object.fromEntries(earlier.chips)["Leaf test policy"], "design on");
  assert.equal(out.items.find(entry => /fact/i.test(entry.label)), undefined);
  const usable = out.items.find(entry => entry.label === "A usable oracle");
  assert.deepEqual([usable.kind, usable.status, usable.value], ["gate", "failed", "not usable · without a valid test: extra · 3 knockouts not evaluated"]);
  assert.deepEqual(usable.criteria.map(line => line.label), ["selected leaf extra has no valid test", "+1 more"]);
  // A capture that could not measure every file of the original into its fingerprint says so, and what follows.
  const partial = stage(view({freeze: {...freeze, usability: {usable: true, problems: [], problems_total: 0, leaves_without_valid_test: [],
    unmeasured: 2, recapture_after_preparation: true}}, ledger: ledger()}, 2), 2).items.find(entry => entry.label === "A usable oracle");
  assert.equal(partial.value, "usable · 2 files of the original not measured into the fingerprint · captured again after a preparation");
  const caps = out.items.find(entry => entry.label === "Caps certain at the seal");
  assert.deepEqual([caps.status, caps.value, caps.criteria.map(line => line.label)], ["gap", "at best completed with gaps",
    ["Installation not passed — not configured", "Behavior obligations incomplete — no valid test — extra"]]);
  // "none" for a job without a policy.
  const off = stage(view({freeze: {...freeze, workspace: {...freeze.workspace, leaf_test_policy: null}}, ledger: ledger()}, 2), 2);
  assert.equal(Object.fromEntries(off.chips)["Leaf test policy"], "none: no test design");
  // A fixed job's freeze has none of these (no ledger).
  assert.equal(stage(view({freeze}, 2), 2).items.find(entry => entry.label === "A usable oracle"), undefined);
  inChinese(() => assert.equal(Object.fromEntries(stage(view({freeze, ledger: ledger()}, 2), 2).chips)["叶节点测试策略"], "不设计测试 · 严格"));
  // A cap's reason is said in the page's language too (a real run's Chinese page said "no valid test").
  inChinese(() => assert.deepEqual(stage(view({freeze, ledger: ledger()}, 2), 2).items.find(entry => entry.label === "封存时确定的状态上限").criteria.map(line => line.label),
    ["安装检查没有通过 — 未配置", "行为义务不完整 — 没有有效测试 — extra"]));
});

test("a question the controller left blocked is named as a gap that a tool can still close", () => {
  // Before: the page had no name for the gap and showed its id with spaces.
  const acceptance = {round: 5, status: "completed_with_gaps", best_reachable: false, gaps: [{gap: "unresolved_unknowns", failed: false, closable: true}]};
  const now = value => stage(value, 5).items.find(entry => entry.criteria && entry.criteria.length === 1);
  assert.deepEqual(now(view({ledger: ledger({acceptance})})).criteria, [{label: "Blocked questions not settled — a tool can still close it", status: "gap"}]);
  assert.deepEqual(stage(view({ledger: ledger({held: [held({gaps: acceptance.gaps})]})}), 5).items
    .find(entry => entry.label.startsWith("Delivery held back")).criteria, [{label: "Blocked questions not settled — a tool can still close it", status: "gap"}]);
  inChinese(() => assert.deepEqual(now(view({ledger: ledger({acceptance})})).criteria, [{label: "有标为 blocked 的问题没有了结 — 工具还能补上", status: "gap"}]));
});

test("stage 06 shows the delivery the job could make as the newest round began and the caps on it; the rounds table where each round stood", () => {
  // The newest round's context was made before its calls ran: the item says when it is from, never "now" (the
  // candidates table may already show a candidate its calls saved and compared since).
  const acceptance = {round: 4, status: "completed_with_gaps", best_reachable: true, gaps: [{gap: "installation_not_passed", failed: false, closable: false},
    {gap: "candidate_not_selected", failed: false, closable: true, by_delivery: true}]};
  const caps = [{gap: "installation_not_passed", reason: "not_configured"}];
  const out = stage(view({ledger: ledger({acceptance, caps})}), 5);
  assert.equal(out.items.find(entry => /delivery now/.test(entry.label)), undefined);
  const now = out.items.find(entry => entry.label === "A delivery as round 4 began");
  // A selection the delivery makes itself is no gap left to close beside "best reachable".
  assert.deepEqual([now.status, now.value, now.criteria], ["gap", "Completed with gaps · best reachable: yes",
    [{label: "Installation not passed — no tool of the job can close it", status: "skipped"},
     {label: "Candidate not selected — the delivery selects the current candidate itself", status: "skipped"}]]);
  inChinese(() => assert.equal(stage(view({ledger: ledger({acceptance, caps})}), 5).items
    .filter(entry => entry.label === "第 4 轮开始时的交付").length, 1));
  assert.deepEqual(out.items.find(entry => entry.label === "Caps on the delivery").criteria, [{label: "Installation not passed — not configured", status: "skipped"}]);
  const blocked = stage(view({ledger: ledger({acceptance: {round: 2, status: "blocked", reason: "No candidate to deliver", best_reachable: false, gaps: []}})}), 5);
  assert.equal(blocked.items[0].value, "nothing deliverable · best reachable: no · No candidate to deliver");
  // Without a context's caps, the seal's stand.
  assert.ok(stage(view({freeze: {caps}, ledger: ledger()}), 5).items.some(entry => entry.label === "Caps on the delivery"));
  const rows = dashboard.controllerRows([{round: 3, outcome: "applied", calls: [], acceptance: {status: "completed_with_gaps", best_reachable: false,
    gaps: 2, failed: 0, closable: 1}}, {round: 4, outcome: "applied", calls: [], acceptance: {status: "blocked", best_reachable: false, gaps: 1, failed: 0,
    closable: 1}}, {round: 5, outcome: "applied", calls: []}]);
  assert.deepEqual(rows.map(row => row.stood), ["Completed with gaps · 1 closable", "nothing deliverable · 1 closable", null]);
});

test("a candidate row names its own newer screen beside the comparison acceptance reads; a job without delivery checks says so", () => {
  const restored = {...candidates[1], reused_evidence: {verification: {artifact: "verification-3", candidate: "candidate-1"}},
    screen: {status: "regressed", scope: "targeted", checks: {passed: 0, failed: 1, unverified: 0, retired: 0, total: 1}}};
  const [row] = dashboard.candidateRows([restored]);
  assert.equal(row.suite, "6 passed · reused from candidate-1 · its own screen after it: 0 passed · 1 failed");
  assert.equal(dashboard.candidateRows([restored], null, false)[0].delivery, "not configured");
  assert.equal(dashboard.candidateRows([restored], null, true)[0].delivery, "passed");
});

test("the delivery checks gate of a job without delivery checks says none are configured, whatever a run left", () => {
  const value = view({ledger: ledger(), attempts: [{n: 3}], limits: {candidate_checks_configured: false}}, 4);
  const gate = stage(value, 4).items.find(entry => entry.key === "owner-checks");
  assert.deepEqual([gate.status, gate.value], ["skipped", "none configured"]);
  const configured = view({ledger: ledger(), attempts: [{n: 3}], limits: {candidate_checks_configured: true}}, 4);
  assert.equal(stage(configured, 4).items.find(entry => entry.key === "owner-checks").status, "done", "its candidate's checks passed");
});

// A job's scope baseline as run_dashboard._scope_baseline_shown gives it to the page: how it stands, counts and
// capability ids, and of the newest run what the page says. Never a file, a line, a name or a check.
const scopeShown = (changes = {}, run = {}) => ({status: "passed", checks: 0, attributed: 0, cases_lost: 0, unread: 0, blocking: 0, violations: 0,
  violations_at_import: 0, removed_capabilities: [], removed_capabilities_total: 0, violation_capabilities: [], violation_capabilities_total: 0,
  tree: {removed_source: 345, removed_resources: 140, files_changed: 6, statements_removed: 17, statements_shortened: 3},
  run: {batch: "original", status: "passed", not_repeated: 0, no_second_verdict: 0, not_the_scopes: 0, undecided: 0, ...run}, ...changes});

test("stage 03 shows the scope baseline of a job that has one: what fails without what the selection removes, and how its run ended", () => {
  // Before: the page showed the job's events, which say the counts in an English sentence, and no item.
  const freeze = {usability: {usable: true, problems: [], problems_total: 0, leaves_without_valid_test: []}, caps: []};
  const row = shown => stage(view({freeze: {...freeze, ...(shown === undefined ? {} : {scope_baseline: shown})}, ledger: ledger()}, 2), 2)
    .items.find(entry => entry.label === "Scope baseline");
  const labels = shown => row(shown).criteria.map(line => line.label);
  const left = "Left out of the tree: source files 345, resource files 140; import statements that only bring them in: removed 17, shortened 3, in kept files 6";
  // A job whose selection removes no source has no record and no item.
  assert.equal(row(undefined), undefined);
  // Its checks ran in the tree and nothing was found: done, with what the tree left out.
  const clean = row(scopeShown());
  assert.deepEqual([clean.kind, clean.status, clean.value], ["gate", "done", "no retained check fails without what the selection removes"]);
  assert.deepEqual(clean.criteria, [{label: left, status: "done"}]);
  assert.match(clean.rule, /Where a candidate fails a check only as the check fails there for the scope, the check is not sent to an author and is a gap of the delivery\. The job's scope-baseline\.json names the checks, the places in kept code and the kept files$/);
  // The item stands between the baseline's usability and the seal's caps.
  assert.deepEqual(stage(view({freeze: {...freeze, scope_baseline: scopeShown()}, ledger: ledger()}, 2), 2).items.map(entry => entry.label).slice(-3),
    ["A usable oracle", "Scope baseline", "Caps certain at the seal"]);
  // Checks that fail for the scope: a gap, with the cases they lose, whose capabilities have what they miss, the
  // places in kept code that use a removed name, and what the newest run did not confirm or decide, said as that run's.
  const found = row(scopeShown({status: "failed", checks: 9, attributed: 9, cases_lost: 29, removed_capabilities: ["config-zoo", "painting"],
    removed_capabilities_total: 2, violations: 1, violations_at_import: 0, violation_capabilities: ["painting"], violation_capabilities_total: 1},
    {batch: "designed", status: "failed", not_repeated: 3, no_second_verdict: 1, not_the_scopes: 1, undecided: 2}));
  assert.deepEqual([found.status, found.value], ["gap", "retained checks that fail without what the selection removes: 9 · config-zoo, painting"]);
  assert.deepEqual(found.criteria, [
    {label: "Fail on the original once the removed capabilities are taken out: 9 retained checks, 29 cases lost", status: "gap"},
    {label: "What the failing checks miss belongs to the removed capabilities: config-zoo, painting", status: "gap"},
    {label: "Places in kept code that use a name of a removed capability: 1; failing as soon as their module is imported: 0 (painting)", status: "gap"},
    {label: "In the newest run (with the designed tests), 3 checks failed in the tree once and not the same way in a second run there, so not for the scope", status: "skipped"},
    {label: "In the newest run (with the designed tests), 1 check failed in the tree once and gave no verdict in a second run there", status: "skipped"},
    {label: "In the newest run (with the designed tests), 1 check failed in the tree and no run on the unchanged original confirmed that, so not for the scope", status: "skipped"},
    {label: "In the newest run (with the designed tests), 2 checks gave no verdict in the tree", status: "skipped"},
    {label: left, status: "done"}]);
  // One of a kind is said in the singular.
  assert.equal(labels(scopeShown({status: "failed", checks: 1, attributed: 1, cases_lost: 1}))[0],
    "Fail on the original once the removed capabilities are taken out: 1 retained check, 1 case lost");
  // A tree that holds a kept file that cannot be imported attributes nothing: the checks stay their authors'. The
  // capabilities are those of the checks that fail, said after them.
  const unsound = row(scopeShown({status: "failed", checks: 6, attributed: 0, blocking: 1, violations: 1, violations_at_import: 1,
    removed_capabilities: ["painting"], removed_capabilities_total: 1}, {status: "failed"}));
  assert.deepEqual([unsound.status, unsound.value], ["gap", "checks that fail there, attributed to nothing: 6"]);
  assert.deepEqual(unsound.criteria.slice(0, 4).map(line => line.label), [
    "Fail in the tree and are attributed to nothing: 6 checks; each stays its author's to make pass",
    "What the failing checks miss belongs to the removed capabilities: painting",
    "Kept files that still import removed code where they are imported: 1; while there is one, no check is attributed to the scope",
    "Places in kept code that use a name of a removed capability: 1; failing as soon as their module is imported: 1"]);
  // Some checks attributed by an earlier run and some not: both lines, and the capabilities of all of them after.
  assert.deepEqual(labels(scopeShown({status: "failed", checks: 5, attributed: 3, cases_lost: 4, removed_capabilities: ["painting"], removed_capabilities_total: 1})).slice(0, 3), [
    "Fail on the original once the removed capabilities are taken out: 3 retained checks, 4 cases lost",
    "Fail in the tree and are attributed to nothing: 2 checks; each stays its author's to make pass",
    "What the failing checks miss belongs to the removed capabilities: painting"]);
  // Files alone, with no check that failed with them: the files are counted whole, and no line speaks of failing checks.
  const files = row(scopeShown({blocking: 23, unread: 2, removed_capabilities: ["painting"], removed_capabilities_total: 1}));
  assert.deepEqual([files.status, files.value], ["gap", "kept files that cannot be imported or read in the tree: 25"]);
  assert.deepEqual(files.criteria.map(line => line.label), [
    "Kept files that still import removed code where they are imported: 23; while there is one, no check is attributed to the scope",
    "Kept files that could not be read for what they import: 2; while there is one, no check is attributed to the scope", left]);
  // Only uses of removed names: no check fails, and it is still a finding. The record counts every place.
  const uses = row(scopeShown({violations: 137, violations_at_import: 90, violation_capabilities: ["painting"], violation_capabilities_total: 14}));
  assert.deepEqual([uses.status, uses.value, uses.criteria[0].label], ["gap", "no retained check fails there; kept code uses removed names",
    "Places in kept code that use a name of a removed capability: 137; failing as soon as their module is imported: 90 (painting +13 more)"]);
  // A run in which nothing failed for the scope, and checks failed without being confirmed or were silent in the tree, is no clean pass.
  // (A run that passed and counts a check it did not confirm is of a record older than the second run in the tree:
  // such a run is undecided now, below. One that passed beside checks that gave no verdict is as it was.)
  const loose = row(scopeShown({}, {not_the_scopes: 2, undecided: 1}));
  assert.deepEqual([loose.status, loose.value], ["gap", "no retained check is said to fail for the scope; 3 failed there without being confirmed or gave no verdict"]);
  // Of checks that gave no verdict nothing is known: the page does not say that they failed, or why they were silent.
  // Before: "... 2 failed or gave no verdict there for other reasons" of a run in which no check failed.
  const quiet = row(scopeShown({}, {undecided: 2}));
  assert.deepEqual([quiet.status, quiet.value, quiet.criteria[0].label], ["gap", "no retained check is said to fail for the scope; 2 gave no verdict there",
    "In the newest run (with the original's checks), 2 checks gave no verdict in the tree"]);
  // Every count of what a run left open is in that number, each read by its name, whatever the record's status
  // says beside it (no freeze writes a run that passed with a check it did not confirm).
  assert.equal(row(scopeShown({}, {not_repeated: 2, no_second_verdict: 1})).value, "no retained check is said to fail for the scope; 3 failed there without being confirmed or gave no verdict");
  const unlike = row(scopeShown({}, {status: "undecided", undecided: 4}));
  assert.deepEqual([unlike.status, unlike.value, unlike.criteria[0].label], ["gap", "no retained check is said to fail for the scope; 4 gave no verdict there",
    "In the newest run (with the original's checks) no check gave a verdict in the tree"]);
  // The run that found more than a job goes on with by itself says that it stopped the job: the record is shown
  // while the job waits (the capture that stopped returned no result).
  assert.equal(labels(scopeShown({status: "failed", checks: 7, attributed: 7, cases_lost: 7}, {status: "failed", stopped: true}))[1],
    "The newest run (with the original's checks) found more than a job goes on with by itself and stopped the job for its owner");
  // More capabilities than the page is given by name are counted.
  const many = Array.from({length: 20}, (_, position) => "c" + String(position).padStart(2, "0"));
  assert.match(labels(scopeShown({status: "failed", checks: 30, attributed: 30, removed_capabilities: many, removed_capabilities_total: 23}))[1], /c18, c19 \+3 more$/);
  // A run that ended without a verdict is no pass: unknown, with why in the page's own words.
  const unavailable = row(scopeShown({status: "unavailable"}, {status: "unavailable", reason: "check_node_unavailable"}));
  assert.deepEqual([unavailable.status, unavailable.value, unavailable.criteria], ["unknown", "could not be made",
    [{label: "The newest run (with the original's checks) could not be made: the compute node for its checks could not be used", status: "skipped"}, {label: left, status: "done"}]]);
  // A reason this page has no words for, or that is no code at all, is not printed.
  for (const reason of ["a_reason_of_tomorrow", "toString", "constructor", "pkg.utils.painter", {toString: null}, 3, null])
    assert.equal(labels(scopeShown({status: "unavailable"}, {status: "unavailable", reason}))[0], "The newest run (with the original's checks) could not be made", String(reason && typeof reason));
  const recipes = row(scopeShown({status: "not_prepared"}, {batch: "designed", status: "not_prepared", reason: "recipes_not_passed", recipes_not_passed: 2}));
  assert.deepEqual([recipes.status, recipes.value, recipes.criteria[0].label], ["unknown", "the tree could not be prepared: no check ran in it",
    "The newest run (with the designed tests) could not prepare its tree as a candidate is prepared: 2 recipes did not pass there, and no check ran"]);
  assert.match(labels(scopeShown({status: "not_prepared"}, {status: "not_prepared", reason: "recipes_not_passed", recipes_not_passed: 1}))[0], /: 1 recipe did not pass there, and no check ran$/);
  assert.equal(labels(scopeShown({status: "not_prepared"}, {status: "not_prepared", reason: "recipe_changed_the_tree", recipes_not_passed: 0}))[0],
    "The newest run (with the original's checks) could not prepare its tree as a candidate is prepared, and no check ran: a preparation recipe changed the tree's files");
  assert.equal(labels(scopeShown({status: "not_prepared"}, {status: "not_prepared"}))[0],
    "The newest run (with the original's checks) could not prepare its tree as a candidate is prepared, and no check ran");
  // No check gave a verdict: one line says so, and none counts the silent checks a second time.
  const undecided = row(scopeShown({status: "undecided"}, {status: "undecided", undecided: 4}));
  assert.deepEqual([undecided.status, undecided.value, undecided.criteria.map(line => line.label)], ["unknown", "no check gave a verdict in the tree",
    ["In the newest run (with the original's checks) no check gave a verdict in the tree", left]]);
  // A run is undecided too where checks passed in the tree and one that failed there was not confirmed: by its
  // second run there (it did not fail the same way again, or that run gave no verdict), or by the run on the
  // unchanged original. Before: the page said "no check gave a verdict in the tree" of each, twice, and showed
  // neither of the first two counts.
  const says = "In the newest run (with the original's checks), ";
  const open = {
    not_repeated: says + "1 check failed in the tree once and not the same way in a second run there, so not for the scope",
    no_second_verdict: says + "1 check failed in the tree once and gave no verdict in a second run there",
    not_the_scopes: says + "1 check failed in the tree and no run on the unchanged original confirmed that, so not for the scope"};
  // Such a run reports what it left open: a gap, as a run is that passed beside checks without a verdict, and not
  // "not reported".
  for (const [count, label] of Object.entries(open)) {
    const one = row(scopeShown({status: "undecided"}, {status: "undecided", [count]: 1}));
    assert.deepEqual([one.status, one.value, one.criteria.map(line => line.label)],
      ["gap", "no retained check is said to fail for the scope; 1 failed in the tree without being confirmed", [label, left]], count);
    assert.doesNotMatch(JSON.stringify(one), /no check gave a verdict/, count);
  }
  // All of them in one run, with checks that gave no verdict in the tree beside them: each count has its line, in
  // the order the run met them, and the silent checks are counted once.
  const mixed = row(scopeShown({status: "undecided"}, {batch: "designed", status: "undecided", not_repeated: 2, no_second_verdict: 1, not_the_scopes: 3, undecided: 4}));
  assert.deepEqual([mixed.status, mixed.value], ["gap", "no retained check is said to fail for the scope; 6 failed in the tree without being confirmed"]);
  assert.deepEqual(mixed.criteria.map(line => [line.label, line.status]), [
    ["In the newest run (with the designed tests), 2 checks failed in the tree once and not the same way in a second run there, so not for the scope", "skipped"],
    ["In the newest run (with the designed tests), 1 check failed in the tree once and gave no verdict in a second run there", "skipped"],
    ["In the newest run (with the designed tests), 3 checks failed in the tree and no run on the unchanged original confirmed that, so not for the scope", "skipped"],
    ["In the newest run (with the designed tests), 4 checks gave no verdict in the tree", "skipped"],
    [left, "done"]]);
  // An undecided run that counts nothing it left open (a record that could not be read for its counts) is said to
  // have ended without a result, and nothing is said of verdicts that the record does not show.
  for (const run of [{status: "undecided"}, {status: "undecided", undecided: "4", not_repeated: -1, no_second_verdict: 1.5, not_the_scopes: null}]) {
    const bare = row(scopeShown({status: "undecided"}, run));
    assert.deepEqual([bare.status, bare.value, bare.criteria.map(line => line.label)], ["unknown", "the newest run ended without a result", [left]]);
  }
  assert.equal(row({status: "undecided"}).value, "the newest run ended without a result", "a record without its newest run");
  // An earlier run's findings stand while the newest run is undecided: the record's counts, and that run's lines.
  const stands = row(scopeShown({status: "failed", checks: 2, attributed: 2, cases_lost: 2}, {batch: "designed", status: "undecided", not_repeated: 1}));
  assert.deepEqual([stands.status, stands.value, stands.criteria.map(line => line.label).slice(1)], ["gap", "retained checks that fail without what the selection removes: 2",
    ["In the newest run (with the designed tests), 1 check failed in the tree once and not the same way in a second run there, so not for the scope", left]]);
  // ... and while the newest run is undecided because no check gave a verdict in its tree: that is the run's, and
  // is said of the run whatever the record's status is.
  const quietly = row(scopeShown({status: "failed", checks: 2, attributed: 2, cases_lost: 2}, {batch: "designed", status: "undecided", undecided: 4}));
  assert.deepEqual([quietly.status, quietly.value, quietly.criteria.map(line => line.label).slice(1)], ["gap", "retained checks that fail without what the selection removes: 2",
    ["In the newest run (with the designed tests) no check gave a verdict in the tree", left]]);
  // An undecided record whose tree holds a kept file that cannot be imported or read: the value is the files', and
  // the run's lines follow them.
  const blocked = row(scopeShown({status: "undecided", blocking: 1}, {status: "undecided", not_the_scopes: 2}));
  assert.deepEqual([blocked.status, blocked.value, blocked.criteria.map(line => line.label)], ["gap", "kept files that cannot be imported or read in the tree: 1",
    ["Kept files that still import removed code where they are imported: 1; while there is one, no check is attributed to the scope",
      says + "2 checks failed in the tree and no run on the unchanged original confirmed that, so not for the scope", left]]);
  // An undecided record with places in kept code that use a removed name: a gap for them, with the run's own value.
  for (const [run, value] of [[{not_repeated: 1}, "no retained check is said to fail for the scope; 1 failed in the tree without being confirmed"],
    [{undecided: 4}, "no check gave a verdict in the tree"], [{}, "the newest run ended without a result"]]) {
    const used = row(scopeShown({status: "undecided", violations: 3, violations_at_import: 1}, {status: "undecided", ...run}));
    assert.deepEqual([used.status, used.value, used.criteria[0].label], ["gap", value, "Places in kept code that use a name of a removed capability: 3; failing as soon as their module is imported: 1"]);
  }
  inChinese(() => {
    const zh = shown => stage(view({freeze: {...freeze, scope_baseline: shown}, ledger: ledger()}, 2), 2).items.find(entry => entry.label === "范围基线");
    const all = zh(scopeShown({status: "undecided"}, {status: "undecided", not_repeated: 2, no_second_verdict: 1, not_the_scopes: 3}));
    assert.deepEqual([all.value, all.criteria.slice(0, 3).map(line => line.label)], ["没有保留检查被判定为因范围而失败；有 6 项在那棵树里失败，但没有得到确认",
      ["最近一次运行（只有原版的检查）里，2 项检查在那棵树里失败了一次，在那里再跑一次时没有以同样的方式失败，所以不算范围造成的",
        "最近一次运行（只有原版的检查）里，1 项检查在那棵树里失败了一次，在那里再跑一次时没有给出结论",
        "最近一次运行（只有原版的检查）里，3 项检查在那棵树里失败，但在未改动的原版上再跑一次没有得到确认，所以不算范围造成的"]]);
    assert.equal(zh(scopeShown({status: "undecided"}, {status: "undecided"})).value, "最近一次运行没有得出结果");
    assert.equal(zh(scopeShown({}, {undecided: 2})).value, "没有保留检查被判定为因范围而失败；另有 2 项在那里没有给出结论");
    assert.equal(zh(scopeShown({}, {not_the_scopes: 2, undecided: 1})).value, "没有保留检查被判定为因范围而失败；另有 3 项在那里失败但没有得到确认，或者没有给出结论");
    const none = zh(scopeShown({status: "undecided"}, {batch: "designed", status: "undecided", undecided: 4}));
    assert.deepEqual([none.value, none.criteria[0].label], ["没有检查在那棵树里给出结论", "最近一次运行（带设计出的测试）里，没有检查在那棵树里给出结论"]);
  });
  // An earlier run's findings stand while the newest run could not be made.
  const kept = row(scopeShown({status: "failed", checks: 2, attributed: 2, cases_lost: 2}, {batch: "designed", status: "unavailable", reason: "tree_not_built"}));
  assert.deepEqual([kept.status, kept.criteria.map(line => line.label).includes("The newest run (with the designed tests) could not be made: the tree could not be built")], ["gap", true]);
  // A value is read by its name and type: what is no count counts as none, what is no list as empty, and nothing
  // throws or prints a value it could not read (an object that cannot be made a number or a text is what a
  // corrupt record could hold).
  const odd = {toString: null};
  for (const corrupt of [{status: odd, checks: "9", attributed: odd, cases_lost: -3, unread: 1.5, blocking: odd, violations: null, violations_at_import: odd,
    removed_capabilities: odd, removed_capabilities_total: odd, violation_capabilities: [odd, 3, null], tree: odd, run: odd},
    {status: "passed", tree: [1], run: [odd], removed_capabilities: [odd]}, {status: "failed", checks: 2, attributed: 9, run: {status: odd, batch: odd, reason: odd, stopped: "yes"}},
    {status: "failed", checks: 3, attributed: 2, cases_lost: "x", blocking: 2, unread: NaN, violations: 4, violations_at_import: undefined, violations_or_more: "yes",
      tree: {removed_source: 1, removed_resources: NaN, statements_removed: undefined}, run: {status: "not_prepared", recipes_not_passed: NaN, not_the_scopes: Infinity, undecided: "2"}}]) {
    const shown = row(corrupt);
    assert.equal(typeof shown.value, "string");
    assert.doesNotMatch(JSON.stringify(shown), /\[object|undefined|NaN|null|Infinity/);
  }
  assert.deepEqual([row({status: odd}).status, row({status: odd}).value, row({status: odd}).criteria], ["unknown", "not reported", undefined]);
  assert.equal(row({status: "failed", checks: 2, attributed: 9}).value, "retained checks that fail without what the selection removes: 2", "never more than the checks there are");
  for (const none of [null, "failed", 3, [scopeShown()]]) assert.equal(row(none), undefined);
  // A fixed job makes no scope baseline, and its freeze has no such item whatever its progress holds.
  assert.equal(stage(view({freeze: {...freeze, scope_baseline: scopeShown()}}, 2), 2).items.find(entry => entry.label === "Scope baseline"), undefined);
  inChinese(() => {
    const zh = stage(view({freeze: {...freeze, scope_baseline: scopeShown({status: "failed", checks: 9, attributed: 9, cases_lost: 29,
      removed_capabilities: ["painting"], removed_capabilities_total: 1}, {batch: "designed", status: "unavailable", reason: "check_node_unavailable", stopped: true})}, ledger: ledger()}, 2), 2)
      .items.find(entry => entry.label === "范围基线");
    assert.deepEqual([zh.value, zh.criteria.slice(0, 4).map(line => line.label)], ["去掉被排除的部分后失败的保留检查：9 项 · painting",
      ["把被排除的能力从原版里去掉后失败：9 项保留检查，丢失 29 个用例", "失败的检查缺的东西属于这些被排除的能力：painting",
        "最近一次运行（带设计出的测试）发现的问题超过了作业自己继续的上限，作业停下来等 owner",
        "最近一次运行（带设计出的测试）没能完成：跑检查的计算节点用不了"]]);
    assert.match(zh.rule, /都记在作业的 scope-baseline\.json 里$/);
  });
});

test("a job that waits for its owner's word on its scope baseline says what holds and what a resume does, and the box at the top what the baseline found", () => {
  // Before: "Paused: the job waits for its owner.", and of a pair's main job only the note on its draft job as "the job's last event".
  const said = "The scope baseline found 7 new scope failures in one run (7 checks of kept capabilities fail on the original once what the selection removes is taken out, for what belongs to painting), more than the 5 a job goes on with by itself.";
  const paused = [{phase: "queued", message: "Queued", time: "t0"}, {phase: "baseline", message: "Capturing the original baseline", time: "t1"}, {phase: "paused", message: said, time: "t2"}];
  const record = scopeShown({status: "failed", checks: 7, attributed: 7, cases_lost: 7, removed_capabilities: ["painting"], removed_capabilities_total: 1}, {status: "failed", stopped: true});
  const waiting = (events, scope = record, reason = "scope_failures") => {
    const value = view({freeze: scope ? {scope_baseline: scope} : {}, ledger: ledger()}, 2);
    value.job = {...job("paused"), phase: "paused", pause: {reason, awaiting: []}, events};
    value.model.event_stages = events.map(() => null);
    value.model.states[2] = "paused";
    return value;
  };
  const value = waiting(paused), text = dashboard.pauseText(value.job);
  assert.equal(stage(value, 2).now, text);
  assert.match(text, /^Paused in its freeze: one run of the scope baseline found more than a job goes on with by itself\./);
  // A finding is a check, in either kind of tree. Before: "... or, where the baseline's tree attributes no check, a
  // kept file that still imports removed code where it is imported", which the limit no longer counts.
  assert.match(text, / Each finding is a check of a kept capability that the run newly shows failing on the original once what the selection removes is taken out, twice and the same way, and passing on the original unchanged; such a check is a finding also where the baseline's tree attributes no check\. The job has called no author since\. /);
  assert.doesNotMatch(text, /a kept file that still imports removed code/);
  assert.match(text, /Either cancel it and start a job with a corrected selection \(keep the capability, declare the dependency, move the file to a kept capability or carry it\), or resume it: it goes on with what it found\./);
  assert.match(text, /A check that a candidate then fails only as the scope baseline shows it failing is never sent to an author, and a delivery carries it as a gap;/);
  assert.match(text, /The job's events say how many findings and for which capabilities; its scope-baseline\.json names the checks with what each misses, the places in kept code that use a removed name, and the kept files that cannot be imported\.$/);
  // The record of the baseline is on the page while the job waits.
  assert.equal(stage(value, 2).items.find(entry => entry.label === "Scope baseline").status, "gap");
  // The box at the top: what the baseline found, from the job's record, and the job's last event as for every pause.
  const found = {label: "Scope baseline", text: "retained checks that fail without what the selection removes: 7 · painting"};
  assert.deepEqual(dashboard.pauseNeeds(value), [found, {label: "The job's last event", text: said}]);
  // The main job of a pair notes after its pause what became of its draft job: its last event is that note, and
  // what was found is said all the same.
  const note = "The draft job of this pair (bbbb) was asked to hold after its current step: it starts no further author call while this job waits.";
  assert.deepEqual(dashboard.pauseNeeds(waiting([...paused, {phase: "paused", message: note, time: "t3"}])), [found, {label: "The job's last event", text: note}]);
  // After a call by hand a job's record ends with what the call said and then the pause's words again: the last
  // event explains the pause, as it did before.
  const byHand = [...paused, {phase: "paused", message: "The owner is running job tools by hand.", time: "t3"}, {phase: "baseline", message: "Capturing the original baseline", time: "t4"},
    {phase: "paused", message: "Manual tool calls ended; the job still waits.", time: "t5"}, {phase: "paused", message: said, time: "t6"}];
  assert.deepEqual(dashboard.pauseNeeds(waiting(byHand)), [found, {label: "The job's last event", text: said}]);
  // A record that could not be read just now: the last event alone.
  assert.deepEqual(dashboard.pauseNeeds(waiting(paused, null)), [{label: "The job's last event", text: said}]);
  // Any other pause keeps the one line it had, whatever the job's record holds and however its events end.
  for (const reason of ["check_executor_unavailable", "original_changed", "controller_unavailable", "budget_exhausted"])
    assert.deepEqual(dashboard.pauseNeeds(waiting(byHand, record, reason)), [{label: "The job's last event", text: said}], reason);
  assert.deepEqual(dashboard.pauseNeeds(waiting(byHand, record, "owner_hold")), []);
  inChinese(() => {
    assert.match(dashboard.pauseText(value.job), /^已在冻结阶段暂停：范围基线的一次运行发现的问题，超过了作业自己继续往下跑的上限。/);
    assert.deepEqual(dashboard.pauseNeeds(value).map(need => [need.label, need.text]),
      [["范围基线", "去掉被排除的部分后失败的保留检查：7 项 · painting"], ["job 的最后一条事件", said]]);
  });
});
