// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The run page's flow (run-flow.js): the model run_flow.build serves (tested in test_run_flow.py),
   drawn as a grid of stages and laps, one sentence for where the run is, the actors in their
   layers with the hand-over in flight, the budgets and the list of steps. Nothing in the script
   names a stage, an actor, a layer or a tool: these tests also draw ones the catalog has never
   heard of. */
const assert = require("node:assert/strict"), {test} = require("node:test"), fs = require("node:fs"), path = require("node:path");
const ui = require("../src/nanolize/assets/run-flow.js");
const source = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-flow.js"), "utf8");
const python = fs.readFileSync(path.join(__dirname, "../src/nanolize/run_flow.py"), "utf8");

const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const ACTORS = [["owner", "Owner", "human", "people"], ["host", "Host agent", "agent", "entry"], ["controller", "Controller", "agent", "orchestration"],
  ["policy", "Fixed order", "code", "orchestration"], ["worker", "Job worker", "code", "tools"], ["author", "Author", "agent", "called"],
  ["verifier", "Verifier", "code", "called"]]
  .map(([id, title, kind, layer]) => ({id, title, kind, layer, does: "Runs each tool and keeps the job's records"}));
const LAYERS = [["people", "People", null], ["entry", "Entry agent", "starts a run"], ["orchestration", "Orchestration", "Submit & start creates the job"],
  ["tools", "Job tools", "tool calls, each with a receipt"], ["called", "Called by a tool", "starts a session or runs the checks"]]
  .map(([id, title, arrives]) => ({id, title, does: "Decides the job's next step", ...(arrives ? {arrives} : {})}));
const entry = (stage, actor, extra = {}) => ({stage, actor, moves: true, query: false, summary: "What it does", ...extra});
const catalog = {schema_version: 1, stages: STAGES, layers: LAYERS, actors: ACTORS, tools: {
  create_workspace: entry("freeze", "worker"), seal_contract: entry("freeze", "worker"), run_agent: entry("rewrite", "author"),
  save_candidate: entry("rewrite", "worker"), compare_behavior: entry("verify", "verifier"),
  get_feedback_history: entry("verify", "worker", {moves: false, query: true}), deliver: entry("deliver", "worker")}};

const TITLES = {create_workspace: "Create the workspace", seal_contract: "Seal the contract", run_agent: "Author call",
  save_candidate: "Save the candidate", compare_behavior: "Compare with the original", get_feedback_history: "Read the feedback history", deliver: "Deliver"};
const named = {...catalog, stages: STAGES.map(stage => ({...stage, does: stage.id === "freeze" ? "The original's behavior is recorded as the contract" : ""})),
  tools: Object.fromEntries(Object.entries(catalog.tools).map(([id, tool]) => [id, {...tool, title: TITLES[id]}])),
  host_steps: {env: "Test environment", manifest: "Capability map"}};

const call = (tool, extra = {}) => ({kind: "tool", tool, stage: catalog.tools[tool].stage, actor: catalog.tools[tool].actor, by: "controller",
  moves: catalog.tools[tool].moves, status: "ok", state: "done", outcome: "done", tone: "good", round: 1, index: 0, detail: {}, ...extra});
const round = (number, tools, extra = {}) => ({kind: "round", actor: "controller", by: "controller", round: number, outcome: "applied",
  status: "ok", state: "done", tone: "neutral", tools, tokens: 110, seconds: 1.2, advice: null, followed: null, corrected: false, ...extra});
/* A controller job in its second lap: it froze, wrote, compared (a regression), looked the failure up and is repairing. */
function repairing() {
  const steps = [
    {kind: "progress", stage: "discover", actor: "host", by: "host", name: "env", status: "done", state: "done", tone: "good"},
    {kind: "progress", stage: "scope", actor: "host", by: "host", name: "review", status: "ready", state: "done", tone: "good"},
    {kind: "owner", stage: "scope", actor: "owner", by: "owner", name: "submit", status: "done", state: "done", tone: "good"},
    {kind: "session", actor: "worker", by: "worker", name: "start", status: "done", state: "done", tone: "neutral", at: "2026-11-14T10:00:01+00:00"},
    round(1, ["create_workspace", "seal_contract"]),
    call("create_workspace", {outcome: "created"}), call("seal_contract", {index: 1}),
    round(2, ["run_agent", "save_candidate", "compare_behavior"], {advice: "initial", followed: true}),
    call("run_agent", {round: 2, outcome: "completed", detail: {role: "implement", mode: "initial"}, seconds: 62}),
    call("save_candidate", {round: 2, index: 1, made: "candidate-1"}),
    call("compare_behavior", {round: 2, index: 2, outcome: "regressed", tone: "bad", candidate: "candidate-1", detail: {scope: "full", failed_checks_total: 1}}),
    round(3, ["get_feedback_history", "run_agent", "save_candidate"], {advice: "behavior_repair", followed: false}),
    call("get_feedback_history", {round: 3, outcome: "page", tone: "neutral", candidate: "candidate-1"}),
    call("run_agent", {round: 3, index: 1, status: "running", state: "active", outcome: "running", tone: "neutral", detail: {role: "repair", capabilities: 1},
      at: "2026-11-14T10:05:00+00:00"}),
    call("save_candidate", {round: 3, index: 2, status: "pending", state: "queued", outcome: null, tone: "neutral"}),
  ].map((step, n) => ({...step, n}));
  const visit = (stage, lap, positions, state = "done") => ({stage, lap, steps: positions, state});
  const visits = [visit("discover", 0, [0]), visit("scope", 0, [1, 2]), visit("freeze", 0, [3, 4, 5, 6, 7]), visit("rewrite", 0, [8, 9]),
    visit("verify", 0, [10, 11, 12]), visit("rewrite", 1, [13, 14], "active")];
  visits.forEach((item, number) => item.steps.forEach(position => { steps[position].visit = number; }));
  const states = {discover: "done", scope: "done", freeze: "done", rewrite: "active", verify: "looped", deliver: "pending"};
  const lane = (actor, state, last, count) => ({actor, state, last, steps: count});
  return {schema_version: 1, strategy: "controller", steps, omitted_steps: 0, visits, omitted_visits: 0, laps: 2,
    stages: STAGES.map(stage => ({id: stage.id, state: states[stage.id], visits: {rewrite: 2}[stage.id] || (states[stage.id] === "done" || states[stage.id] === "looped" ? 1 : 0)})),
    focus: {state: "active", actor: "author", stage: "rewrite", what: "run_agent", step: 13, since: "2026-11-14T10:05:00+00:00", by: "controller"},
    lanes: [lane("owner", "away", 2, 1), lane("host", "idle", 1, 2), lane("controller", "waiting", 13, 3), lane("policy", "off", null, 0),
      lane("worker", "waiting", 13, 7), lane("author", "active", 13, 2), lane("verifier", "idle", 10, 1)],
    path: {direction: "down", actors: ["controller", "worker", "author"]},
    milestones: [{id: "mapped", title: "Repository mapped", reached: true}, {id: "sealed", title: "Contract sealed", reached: true},
      {id: "accepted", title: "Behavior accepted", reached: false}, {id: "delivered", title: "Delivered", reached: false, state: null}],
    budgets: {rounds: {used: 3, limit: 100}, author_calls: {used: 2, limit: null}, tokens: {used: 2370, limit: 50000},
      seconds: {limit: 7200, deadline_epoch: 5000}, tool_calls: 7}};
}
const view = (extra = {}) => ({project: "demo", job: {job_id: "a".repeat(32), status: "running", phase: "refactoring", events: []}, ...extra});
function inChinese(run) {
  ui.setLocale("zh-CN");
  try { return run(); } finally { ui.setLocale("en"); }
}
const slots = value => [...value.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();

test("the flow is a grid of the catalog's stages and one row for each lap", () => {
  const grid = ui.layout(repairing(), catalog);
  assert.deepEqual(grid.columns.map(column => column.id), STAGES.map(stage => stage.id));
  assert.deepEqual(grid.columns.map(column => column.state), ["done", "done", "done", "active", "looped", "pending"]);
  assert.equal(grid.columns[3].visits, 2);
  assert.deepEqual(grid.rows.map(row => [row.lap, row.first, row.last, row.reason]), [[0, "discover", "verify", null], [1, "rewrite", "rewrite", "repair"]]);
  assert.deepEqual(Object.keys(grid.rows[0].cells), ["discover", "scope", "freeze", "rewrite", "verify"]);
  assert.deepEqual([grid.focusStep, grid.focusStage], [13, "rewrite"]);
  // A cell's steps are grouped by who chose them; a round is the heading of its batch, a launch is not a step of the path.
  const freeze = grid.rows[0].cells.freeze;
  assert.deepEqual(freeze.batches.map(batch => [batch.by, batch.round, batch.steps]), [["controller", 1, [5, 6]]]);
  assert.deepEqual(grid.rows[0].cells.scope.batches.map(batch => [batch.by, batch.steps]), [["host", [1]], ["owner", [2]]]);
  // A lookup is counted apart and the call that waits its turn stays in its batch.
  const verify = grid.rows[0].cells.verify, repair = grid.rows[1].cells.rewrite;
  assert.deepEqual([verify.batches.map(batch => batch.steps), verify.lookups], [[[10]], [12]]);
  assert.deepEqual([repair.state, repair.batches.map(batch => [batch.round, batch.steps])], ["active", [[3, [13, 14]]]]);
});

test("a long visit says how many of its steps are folded away", () => {
  const flow = repairing(), many = Array.from({length: 30}, (_, index) => call("compare_behavior", {round: 9, index, n: 15 + index}));
  flow.steps.push(...many);
  flow.visits.push({stage: "verify", lap: 1, steps: many.map(step => step.n), state: "done"});
  const cell = ui.layout(flow, catalog).rows[1].cells.verify;
  assert.deepEqual([cell.batches[0].steps.length, cell.hidden], [30, 18]);
  assert.equal(ui.layout(flow, catalog, {maxChips: 40}).rows[1].cells.verify.hidden, 0);
});

test("a stage, an actor and a tool the catalog does not know are drawn by their ids", () => {
  const flow = repairing();
  flow.steps.push({kind: "tool", tool: "audit_licences", stage: "licences", actor: "lawyer", by: "plugin", moves: true, state: "active",
    status: "running", tone: "neutral", detail: {}, n: 15, visit: 6});
  flow.visits.push({stage: "licences", lap: 1, steps: [15], state: "active"});
  flow.stages.push({id: "licences", state: "active", visits: 1});
  flow.lanes.push({actor: "lawyer", state: "active", last: 15, steps: 1});
  flow.focus = {state: "active", actor: "lawyer", stage: "licences", what: "audit_licences", step: 15, by: "plugin"};
  const grid = ui.layout(flow, catalog);
  assert.deepEqual(grid.columns[6], {id: "licences", title: "licences", role: "other", does: "", index: 6, state: "active", visits: 1});
  assert.deepEqual(grid.rows[1].cells.licences.batches.map(batch => [batch.by, batch.steps]), [["plugin", [15]]]);
  const lane = ui.lanes(flow, catalog).find(row => row.id === "lawyer");
  assert.deepEqual([lane.title, lane.stateLabel, lane.now], ["lawyer", "working", "audit_licences"]);
  // An actor without a layer stands in a last layer of its own, which has no name and no line's words.
  const tiers = ui.hierarchy(flow, catalog).tiers;
  assert.deepEqual([tiers.length, tiers[5].title, tiers[5].nodes.map(node => node.id), tiers[5].link.label], [6, "", ["lawyer"], ""]);
  assert.equal(ui.sentence(view(), flow, catalog).text, "The job worker is working: audit_licences");
  assert.equal(ui.chosenBy(flow.steps[15]), "plugin");
  // No catalog at all (it did not load): still a grid, from the flow's own stages.
  assert.deepEqual(ui.layout(flow, null).columns.map(column => column.id).slice(-2), ["deliver", "licences"]);
  assert.equal(ui.names({stages: {not: "a list"}}).stages.length, 0);
});

test("a step is called by its tool and the word that tells its calls apart", () => {
  const steps = repairing().steps;
  assert.deepEqual([8, 13, 10, 4, 3, 2, 1, 0].map(position => ui.stepLabel(steps[position])),
    ["run_agent · implement", "run_agent · repair", "compare_behavior", "Round 1: create_workspace, seal_contract", "Worker started",
      "Submitted the scope", "Review service", "env"]);
  assert.equal(ui.stepLabel(call("compare_behavior", {detail: {check_names: 2}})), "compare_behavior · screen");
  assert.equal(ui.stepLabel(round(4, [], {outcome: "unavailable", state: "blocked"})), "Round 4: no usable answer (unavailable)");
  assert.equal(ui.stepLabel(round(5, [], {state: "active", outcome: null})), "Round 5: choosing");
  assert.equal(ui.stepLabel({kind: "progress", name: "manifest", label: "2 external, 1 internal"}), "2 external, 1 internal");
  // An author call says what it is for, in the page's language too: one that only reviews read "调用 author · reviewer".
  assert.equal(ui.stepLabel({kind: "tool", tool: "run_agent", detail: {role: "reviewer"}}), "run_agent · reviewer");
  ui.setLocale("zh-CN");
  try { assert.equal(ui.stepLabel({kind: "tool", tool: "run_agent", detail: {role: "reviewer"}}), "run_agent · 审查"); } finally { ui.setLocale("en"); }
  // The Submit of a run nobody attends is the host agent's step, made with the owner's authorization.
  assert.deepEqual([{state: "done"}, {state: "active"}].map(extra => ui.stepLabel({kind: "owner", name: "submit", actor: "host", unattended: true, ...extra})),
    ["Submitted the scope for the owner", "Submitting the scope for the owner"]);
  assert.deepEqual([{state: "done"}, {state: "active"}].map(extra => ui.stepLabel({kind: "owner", name: "submit", actor: "owner", ...extra})),
    ["Submitted the scope", "Waiting for Submit"]);
  // With the catalog's names a tool is called what the page calls it, a discovery step by its name; the id is the fallback.
  const name = ui.names(named);
  assert.deepEqual([8, 13, 10, 4, 0].map(position => ui.stepLabel(steps[position], name)),
    ["Author call · implement", "Author call · repair", "Compare with the original", "Round 1: Create the workspace, Seal the contract", "Test environment"]);
  assert.equal(ui.stepLabel({kind: "progress", name: "manifest", label: "2 external, 1 internal"}, name), "Capability map");
  assert.equal(ui.stepLabel({kind: "progress", name: "licences", label: "3 licences read"}, name), "3 licences read");
  assert.equal(ui.stepLabel({kind: "tool", tool: "tool_of_tomorrow", detail: {}}, name), "tool_of_tomorrow");
  assert.deepEqual([name.tool("compare_behavior").title, name.tool("tool_of_tomorrow").title, name.tool("constructor").title, name.hostStep("toString")],
    ["Compare with the original", "tool_of_tomorrow", "constructor", null], "an id is no property of the catalog's objects");
  inChinese(() => assert.equal(ui.stepLabel(steps[13], ui.names(named)), "调用 author · 修复"));
  assert.deepEqual([ui.chosenBy(steps[8]), ui.chosenBy(call("deliver", {by: "policy"})), ui.chosenBy(call("deliver", {by: "owner"}))],
    ["Round 2", "fixed order", "owner"]);
});

test("why a lap began is read from the step that moved the run back", () => {
  const reason = (first, extra = {}) => ui.lapReason([{kind: "round"}, {kind: "tool", moves: true, tool: first, stage: "rewrite", detail: {}, ...extra}],
    {steps: [0, 1]});
  assert.deepEqual([reason("run_agent", {detail: {role: "repair"}}), reason("run_agent", {detail: {role: "optimize"}}), reason("run_agent"),
    reason("restore_candidate"), reason("merge_candidate_parts"), reason("run_workspace_agents"), reason("capture_baseline", {stage: "freeze"}),
    reason("something_else")], ["repair", "optimize", "rewrite", "restore", "merge", "parallel authors", "re-freeze", null]);
});

test("one sentence says where the run is, who chose the step and what comes next", () => {
  const flow = repairing();
  const now = ui.sentence(view(), flow, catalog);
  assert.deepEqual([now.state, now.actor, now.stage, now.text, now.since],
    ["active", "author", "rewrite", "The author is writing: repair", "2026-11-14T10:05:00+00:00"]);
  assert.equal(now.sub, "chosen by the controller in round 3 · Next in this batch: save_candidate");
  const choosing = {...flow, focus: {state: "active", actor: "controller", stage: "verify", what: "choosing", round: 4}};
  const thinking = ui.sentence(view(), choosing, catalog);
  assert.equal(thinking.text, "The controller is choosing the calls of round 4");
  assert.equal(thinking.sub, "", "that nobody attends the job is said once, with its budgets, and not under every sentence");
  const verifying = {...flow, focus: {state: "active", actor: "verifier", stage: "verify", what: "compare_behavior", step: 10}};
  assert.equal(ui.sentence(view(), verifying, catalog).text, "The verifier is working: compare_behavior");
  // With the catalog's names: what the page calls the tool, also for the calls that wait their turn.
  assert.deepEqual([ui.sentence(view(), verifying, named).text, ui.sentence(view(), flow, named).sub],
    ["The verifier is working: Compare with the original", "chosen by the controller in round 3 · Next in this batch: Save the candidate"]);
  // No step is known to run. A fixed job between two tools: its newest event still announces the tool that ended
  // ("Comparing ..."), so the line says what was recorded last. A job that has called no tool yet: its own words.
  const between = {...flow, focus: {state: "active", actor: "worker", stage: "verify", what: "verifying"}};
  const comparing = view({job: {status: "running", phase: "verifying", events: [{phase: "verifying", message: "Comparing this candidate with the original."}]}});
  assert.deepEqual([ui.sentence(comparing, between, catalog).text, ui.sentence(comparing, between, catalog).sub],
    ["The job worker is working", "Last recorded step: get_feedback_history · page"]);
  assert.equal(ui.sentence(comparing, between, named).sub, "Last recorded step: Read the feedback history · page");
  const trying = {...flow, steps: flow.steps.slice(0, 4), focus: {state: "active", actor: "worker", stage: "freeze", what: "preparing"}};
  const trial = view({job: {status: "running", phase: "preparing", events: [{phase: "queued", message: "Queued."},
    {phase: "preparing", message: "Trying the job's runners with one small call each. Nothing is prepared before that."}]}});
  assert.deepEqual([ui.sentence(trial, trying, catalog).text, ui.sentence(trial, trying, catalog).sub],
    ["The job worker is working", "Trying the job's runners with one small call each."]);
  assert.equal(ui.sentence(view(), trying, catalog).sub, "", "a job that has said nothing yet");
  const waiting = {...flow, focus: {state: "attention", actor: "owner", stage: "scope", what: "submit"}};
  assert.equal(ui.sentence({job: null}, waiting, catalog).text, "Waiting for you: choose the scope below, then press Submit & start");
  const paused = {...flow, focus: {state: "attention", actor: "owner", stage: "verify", what: "awaiting_clarification"}};
  assert.equal(ui.sentence(view(), paused, catalog).text, "The job waits for its owner: awaiting clarification");
  assert.equal(ui.sentence(view(), paused, catalog, job => "Paused: " + job.status).text, "Paused: running", "the page's own wording of a pause");
  // A pause is said in one sentence; what else the job says about it stands under it.
  const long = ui.sentence(view(), paused, catalog, () => "Paused: a runner failed its trial (v1.2). Repair it, then resume. The last event says which.");
  assert.deepEqual([long.text, long.sub], ["Paused: a runner failed its trial (v1.2).", "Repair it, then resume. The last event says which."]);
  assert.deepEqual(ui.firstSentence("已暂停：有 runner 没有通过试调。修好后续跑。"), ["已暂停：有 runner 没有通过试调。", "修好后续跑。"]);
  assert.deepEqual([ui.firstSentence("No end"), ui.firstSentence(""), ui.firstSentence(null)], [["No end", ""], ["", ""], ["", ""]]);
  const ended = {...flow, focus: {state: "ended", actor: null, stage: "deliver", what: "completed_with_gaps"}};
  const final = ui.sentence(view({job: {status: "completed_with_gaps", result: {summary: "Delivered with gaps."}}}), ended, catalog);
  assert.deepEqual([final.text, final.sub], ["The run has ended: completed with gaps", "Delivered with gaps."]);
  // A job that ended without a result says its own error under the sentence, or what the page says of that end
  // where it has words of its own for it (run-dashboard.js endedText: a worker stopped in the freeze).
  const failed = {...flow, focus: {state: "ended", actor: null, stage: "freeze", what: "failed"}};
  const stopped = view({job: {status: "failed", error: "Execution worker is no longer running.", interrupted: "freeze"}});
  assert.deepEqual([ui.sentence(stopped, failed, catalog).text, ui.sentence(stopped, failed, catalog).sub],
    ["The run has ended: failed", "Execution worker is no longer running."]);
  assert.equal(ui.sentence(stopped, failed, catalog, null, null, null, job => "Interrupted in the " + job.interrupted + ".").sub, "Interrupted in the freeze.");
  assert.equal(ui.sentence(view({job: {status: "completed_with_gaps", result: {summary: "Delivered with gaps."}}}), ended, catalog,
    null, null, null, () => "never asked of a job with a result").sub, "Delivered with gaps.");
  const mapping = {...flow, steps: flow.steps.slice(0, 1), focus: {state: "active", actor: "host", stage: "discover", what: "env", step: 0}};
  assert.equal(ui.sentence({job: null}, mapping, catalog).text, "The host agent is mapping the repository: env");
  assert.equal(ui.sentence({job: null}, mapping, named).text, "The host agent is mapping the repository: Test environment");
  assert.equal(ui.sentence(view(), {...flow, focus: {state: "waiting", actor: "worker", what: "queued"}}, catalog).text, "The job is queued");
  inChinese(() => assert.equal(ui.sentence(view(), flow, catalog).text, "author 正在写代码：修复"));
});

test("the actors stand in their layers, and the hand-over in flight runs through the lines between them", () => {
  const tree = ui.hierarchy(repairing(), catalog);
  assert.deepEqual(tree.tiers.map(tier => [tier.title, tier.nodes.map(node => node.id)]), [["People", ["owner"]], ["Entry agent", ["host"]],
    ["Orchestration", ["controller", "policy"]], ["Job tools", ["worker"]], ["Called by a tool", ["author", "verifier"]]]);
  assert.equal(tree.tiers[0].link, null, "nothing hands work to the first layer");
  // The controller chose run_agent in round 3, the worker runs it, the author writes: two lines carry it.
  assert.deepEqual(tree.tiers.slice(1).map(tier => [tier.link.label, tier.link.live, tier.link.call]), [
    ["starts a run", null, ""], ["Submit & start creates the job", null, ""],
    ["tool calls, each with a receipt", "down", "Round 3"], ["starts a session or runs the checks", "down", "run_agent · repair"]]);
  assert.equal(tree.direction, "down");
  assert.deepEqual(tree.tiers.flatMap(tier => tier.nodes.filter(node => node.onPath).map(node => node.id)), ["controller", "worker", "author"]);
  assert.deepEqual(tree.tiers[4].nodes.map(node => [node.id, node.stateLabel, node.now]),
    [["author", "working", "run_agent · repair"], ["verifier", "idle", "compare_behavior"]]);

  const live = (focus, path, steps) => ui.hierarchy({...repairing(), ...(steps ? {steps} : {}), focus, path}, catalog).tiers.slice(1)
    .map(tier => [tier.link.live, tier.link.call]);
  // A tool the worker runs by itself: one line, which names who chose the call and the call.
  const sealing = repairing().steps.map((step, n) => n === 6 ? {...step, state: "active"} : step);
  assert.deepEqual(live({state: "active", actor: "worker", stage: "freeze", what: "seal_contract", step: 6, by: "controller"},
    {direction: "down", actors: ["controller", "worker"]}, sealing),
    [[null, ""], [null, ""], ["down", "Round 1 · seal_contract"], [null, ""]]);
  // The owner calls a tool: the call passes the layers in between, whose lines say nothing of their own.
  const owned = repairing().steps.map((step, n) => n === 10 ? {...step, by: "owner", state: "active"} : step);
  assert.deepEqual(live({state: "active", actor: "verifier", stage: "verify", what: "compare_behavior", step: 10, by: "owner"},
    {direction: "down", actors: ["owner", "worker", "verifier"]}, owned),
    [["down", ""], ["down", ""], ["down", "owner"], ["down", "compare_behavior"]]);
  // The job waits for its owner: every line from the worker up to the owner, and the last one says so.
  assert.deepEqual(live({state: "attention", actor: "owner", stage: "rewrite", what: "awaiting_owner"}, {direction: "up", actors: ["worker", "owner"]}),
    [["up", "waits for the owner"], ["up", ""], ["up", ""], [null, ""]]);
  assert.deepEqual(live({state: "attention", actor: "owner", stage: "scope", what: "submit"}, {direction: "up", actors: ["host", "owner"]}),
    [["up", "waits for Submit"], [null, ""], [null, ""], [null, ""]]);
  // One actor by itself (a controller choosing), nothing in flight, or a server that names no path: no line moves.
  for (const path of [{direction: null, actors: ["controller"]}, {direction: null, actors: []}, undefined])
    assert.deepEqual(live({state: "active", actor: "controller", what: "choosing", round: 4}, path).map(([state]) => state), [null, null, null, null]);
  // A catalog without layers: every actor in one layer without a name.
  const flat = ui.hierarchy(repairing(), {...catalog, layers: undefined}).tiers;
  assert.deepEqual([flat.length, flat[0].title, flat[0].link, flat[0].nodes.length], [1, "", null, 7]);
  inChinese(() => assert.deepEqual(ui.hierarchy(repairing(), catalog).tiers.slice(3).map(tier => [tier.title, tier.link.label, tier.link.call]),
    [["Job tools", "逐个调用工具，每个都有回执", "第 3 轮"], ["被工具调用", "启动会话或运行检查", "run_agent · 修复"]]));
});

test("each actor has a state and the step it is on", () => {
  const rows = Object.fromEntries(ui.lanes(repairing(), catalog).map(row => [row.id, row]));
  assert.deepEqual([rows.author.stateLabel, rows.author.now, rows.author.count, rows.author.kind], ["working", "run_agent · repair", "2 steps", "agent"]);
  assert.deepEqual([rows.controller.stateLabel, rows.owner.stateLabel, rows.policy.stateLabel, rows.policy.count],
    ["waiting", "away", "not in this run", "no step yet"]);
  assert.equal(rows.owner.count, "1 step");
  inChinese(() => assert.equal(ui.lanes(repairing(), catalog)[5].stateLabel, "进行中"));
});

test("the steps are listed newest first and can be narrowed to decisions, tools or people", () => {
  const all = ui.feed(repairing(), catalog);
  assert.deepEqual(all.slice(0, 3).map(row => [row.label, row.state]), [["save_candidate", "queued"], ["run_agent · repair", "active"],
    ["get_feedback_history", "done"]]);
  const compare = all.find(row => row.label === "compare_behavior");
  assert.deepEqual([compare.outcome, compare.tone, compare.actorTitle, compare.stageTitle, compare.notes],
    ["regressed", "bad", "Verifier", "Verify & repair", ["Round 2", "candidate-1"]]);
  assert.equal(all.find(row => row.label === "run_agent · repair").outcome, "", "a step that still runs has no outcome");
  const decisions = ui.feed(repairing(), catalog, "decisions");
  assert.deepEqual(decisions.map(row => row.kind), ["round", "round", "round"]);
  assert.deepEqual(decisions[0].notes, ["advice: behavior repair · not followed", "110 tokens"]);
  assert.deepEqual(ui.feed(repairing(), catalog, "tools").map(row => row.kind).filter(kind => kind !== "tool"), []);
  assert.deepEqual(ui.feed(repairing(), catalog, "people").map(row => row.label), ["Submitted the scope", "Review service", "env"]);
  assert.deepEqual(ui.feed(repairing(), catalog).find(row => row.label === "save_candidate" && row.state === "done").notes, ["Round 2", "→ candidate-1"]);
});

test("budgets say what was used of what the owner allows", () => {
  const rows = Object.fromEntries(ui.budgets(repairing(), 5000 - 1800).map(row => [row.label, row]));
  assert.deepEqual([rows["Controller rounds"].value, rows["Controller rounds"].ratio], ["3 of 100", 0.03]);
  assert.deepEqual([rows["Author calls"].value, rows["Author calls"].ratio], ["2 · no limit", null]);
  assert.equal(rows["Tokens"].value, "2,370 of 50,000");
  assert.equal(rows["Tool calls"].value, "7");
  assert.deepEqual([rows["Run time"].value, rows["Run time"].ratio], ["30 min left of 120 min", 0.75]);
  const ended = {...repairing(), focus: {state: "ended"}};
  assert.equal(ui.budgets(ended, 5000).find(row => row.label === "Run time").value, "limit 120 min · ended");
  assert.deepEqual(ui.budgets({budgets: {}}, 0), []);
  // What most readers look for is marked: the tokens and the time. The page shows those and folds the rest.
  assert.deepEqual(ui.budgets(repairing(), 5000 - 1800).filter(row => row.main).map(row => row.label), ["Tokens", "Run time"]);
});

test("the progress shows the tokens and the time, and the other counts at a click", () => {
  /* Before, rounds, author calls, optimization rounds, tool calls, the parallel mode and the concurrency stood in one
     list of equal weight beside the tokens and the time. */
  const page = fakePage();
  const mounted = ui.mount(page.win, {});
  mounted.render(view({flow: repairing()}), catalog);
  const progress = page.elements.progress;
  const list = progress.children.find(node => node.className === "bud-list"), more = progress.children.find(node => node.className === "bud-more");
  assert.deepEqual(list.children.map(item => page.text(item.children[0])), ["Tokens", "Run time"]);
  assert.equal(more.open, false);
  assert.match(page.text(more.children[0]), /^More counts and settings · \d+$/);
  assert.match(page.text(more), /Controller rounds3 of 100.*Author calls2 · no limit.*Tool calls7/);
  // Opened once, it is open in the next drawing too (the page is drawn again with every answer of the server).
  more.open = true; more.listeners.toggle();
  mounted.render(view({flow: repairing()}), catalog);
  assert.equal(page.elements.progress.children.find(node => node.className === "bud-more").open, true);
  // A job whose records count neither tokens nor time shows what it has, unfolded.
  const bare = fakePage();
  ui.mount(bare.win, {}).render(view({flow: {...repairing(), budgets: {rounds: {used: 3, limit: 100}, tool_calls: 7}}}), catalog);
  assert.deepEqual(bare.elements.progress.children.filter(node => node.className === "bud-more").length, 0);
  assert.match(bare.text(bare.elements.progress), /Controller rounds3 of 100Tool calls7/);
});

test("the host agent's steps of a stage it is through are one line that opens at a click", () => {
  /* Before, the nine steps of stage 01 stood as nine chips for the rest of the run: the tallest cell of the flow,
     hours after the last of them ended. */
  const has = (node, name) => (node.className || "").split(" ").includes(name);
  const host = (name, state = "done", tone = "neutral") => ({kind: "progress", stage: "discover", actor: "host", by: "host", name, status: state, state, tone});
  const flowOf = (first, discover = "done") => {
    const steps = [...first, {kind: "progress", stage: "scope", actor: "host", by: "host", name: "review", status: "ready", state: "active", tone: "neutral"}]
      .map((step, n) => ({...step, n, visit: step.stage === "discover" ? 0 : 1}));
    return {...repairing(), steps, visits: [{stage: "discover", lap: 0, steps: first.map((_, n) => n), state: discover, host: true},
      {stage: "scope", lap: 0, steps: [first.length], state: "active", host: true}], laps: 1,
      focus: {state: "active", actor: "host", stage: "scope", what: "review", step: first.length}};
  };
  const nine = ["environment", "evidence", "index", "map", "knowledge", "bind", "plan", "audit", "prerequisites"].map(name => host(name));
  const page = fakePage();
  const mounted = ui.mount(page.win, {});
  const draw = flow => { mounted.render(view({flow, job: null}), catalog); return page.elements.flow; };
  const folded = () => page.all(page.elements.flow).filter(node => has(node, "fsum"));
  const chips = () => page.all(page.elements.flow).filter(node => has(node, "chip2") && !has(node, "fsum")).length;
  draw(flowOf(nine));
  assert.deepEqual(folded().map(page.text), ["9 steps done"]);
  assert.equal(chips(), 1, "the step of the stage the run is in stands by itself");
  assert.match(folded()[0].title, /^.+(, .+){8}$/);  // the nine steps by name, for who points at the line
  // Opened, the nine stand as before, with a way to fold them again.
  folded()[0].listeners.click();
  assert.deepEqual([folded().length, chips()], [0, 10]);
  const fewer = page.all(page.elements.flow).find(node => has(node, "text-button") && page.text(node) === "Show fewer");
  fewer.listeners.click();
  assert.deepEqual([folded().length, chips()], [1, 1]);
  // A step the run skipped (behavior knowledge it does not use) is counted, and folds with the others.
  draw(flowOf([...nine.slice(0, 8), host("knowledge", "skipped")]));
  assert.deepEqual(folded().map(page.text), ["8 steps done · 1 skipped"]);
  // A stage the host agent is still in, one of whose steps failed or warned, or of a step or two is drawn as it was.
  for (const [label, flow] of [["running", flowOf(nine, "active")], ["failed", flowOf([...nine.slice(0, 8), host("prerequisites", "done", "bad")])],
      ["warned", flowOf([...nine.slice(0, 8), host("prerequisites", "skipped", "warn")])], ["stopped", flowOf([...nine.slice(0, 8), host("prerequisites", "failed")])],
      ["short", flowOf(nine.slice(0, 2))]]) {
    draw(flow);
    assert.equal(folded().length, 0, label);
  }
});

test("a pair's draft job says how long its step has run and how far its comparison is", () => {
  /* Before, only the run's own job did: the draft job's line named its step, and its comparison had no progress. */
  const comparing = {job_id: "d".repeat(32), status: "running", focus: 0, visits: [{stage: "verify", lap: 0, steps: [0], state: "active"}],
    steps: [{kind: "tool", id: "op-9", tool: "compare_behavior", stage: "verify", actor: "verifier", by: "controller", round: 2, state: "active",
      status: "running", tone: "neutral", at: "2026-11-23T10:00:00+00:00", detail: {}}],
    step_progress: {tool: "compare_behavior", stage: "checks", checks: {total: 10, done: 4, at_once: 8}}, used: {}};
  const seen = view({flow: repairing(), draft: comparing});
  const words = shown => shown.job.step_progress.checks.done + " of " + shown.job.step_progress.checks.total + " checks done";
  const line = ui.draftSentence(seen, catalog, words);
  assert.deepEqual([line.state, line.since], ["active", "2026-11-23T10:00:00+00:00"]);
  assert.match(line.sub, /4 of 10 checks done/);
  // The progress of another tool's step says nothing of the one that runs, and a page without words for it says none.
  assert.doesNotMatch(ui.draftSentence(view({flow: repairing(), draft: {...comparing, step_progress: {tool: "capture_baseline"}}}), catalog, words).sub, /checks done/);
  assert.doesNotMatch(ui.draftSentence(seen, catalog).sub, /checks done/);
  // On the page: the draft job's line has a timer of its own, and its comparison a line of progress under the step.
  const page = fakePage();
  page.win.NANOLIZE_CLOCK = () => Date.parse("2026-11-23T10:01:31+00:00");
  const mounted = ui.mount(page.win, {stepProgress: words});
  mounted.render(seen, catalog);
  const has = (node, name) => (node.className || "").split(" ").includes(name);
  const timers = page.all(page.elements.now).filter(node => has(node, "since"));
  assert.deepEqual(timers.map(node => [node.id, node.textContent]).at(-1), ["since-draft", "· 91 s"]);
  const bars = page.all(page.elements.flow).filter(node => has(node, "chip2-progress"));
  assert.equal(bars.length, 1);
  assert.match(page.text(bars[0]), /4 \/ 10 checks · up to 8 at once/);
});

test("the run's events are a tab of the activity, where the page has them", () => {
  /* Before, the events stood in a box of their own under the activity: two lists that told much of the same. */
  const said = [{time: "10:02:11", stage: "04", message: "An author writes.", phase: "refactoring"}, {time: "10:00:00", stage: "", message: "Queued.", phase: ""}];
  const has = (node, name) => (node.className || "").split(" ").includes(name);
  const open = page => { const show = page.all(page.elements.activity).find(node => has(node, "act-toggle")); if (show.attrs["aria-expanded"] !== "true") show.listeners.click(); };
  const page = fakePage();
  const mounted = ui.mount(page.win, {events: () => said});
  mounted.render(view({flow: repairing()}), catalog);
  open(page);
  const tabs = () => page.all(page.elements.activity).filter(node => has(node, "seg-b"));
  assert.deepEqual(tabs().map(page.text), ["All", "Decisions", "Tools", "People", "Events"]);
  tabs()[4].listeners.click();
  const rows = page.all(page.elements.activity).filter(node => has(node, "k-event"));
  assert.deepEqual(rows.map(page.text), ["10:02:1104An author writes.refactoring", "10:00:00—Queued."]);
  assert.equal(tabs()[4].attrs["aria-pressed"], "true");
  // No event yet says so; and a page without the hook has the four tabs it had, on the first of them.
  const none = fakePage();
  const empty = ui.mount(none.win, {events: () => []});
  empty.render(view({flow: repairing()}), catalog);
  open(none);
  none.all(none.elements.activity).filter(node => has(node, "seg-b"))[4].listeners.click();
  assert.match(none.text(none.elements.activity), /No events yet\./);
  const plain = fakePage();
  ui.mount(plain.win, {}).render(view({flow: repairing()}), catalog);
  open(plain);
  assert.deepEqual(plain.all(plain.elements.activity).filter(node => has(node, "seg-b")).map(plain.text), ["All", "Decisions", "Tools", "People"]);
  assert.equal(plain.all(plain.elements.activity).filter(node => has(node, "k-event")).length, 0);
});

test("the sentence of a running step ends with what bounds it, where the page has words for it", () => {
  const limit = seen => ui.sentence(view({flow: repairing()}), repairing(), catalog, null, null, seen).sub;
  assert.match(limit(() => "an author session may run 120 min at most"), /chosen by the controller in round 3 · an author session may run 120 min at most · Next in this batch/);
  assert.doesNotMatch(limit(() => ""), /at most/);
  assert.equal(limit(null), limit(() => ""));
});

/* A controller job that calls one tool a round, as one that follows the advice does; its fifth round
   gave no usable answer, so the fixed order delivered. */
function oneByOne() {
  const steps = [
    {kind: "session", actor: "worker", by: "worker", name: "start", status: "done", state: "done", tone: "neutral"},
    round(1, ["create_workspace"]), call("create_workspace", {round: 1}),
    round(2, ["seal_contract"]), call("seal_contract", {round: 2}),
    round(3, ["run_agent", "save_candidate"]), call("run_agent", {round: 3, detail: {role: "implement"}}), call("save_candidate", {round: 3, index: 1}),
    round(4, ["compare_behavior"], {advice: "verify", followed: true}), call("compare_behavior", {round: 4, outcome: "checks_passed"}),
    round(5, [], {outcome: "unavailable", status: "unavailable", state: "blocked", tone: "warn"}),
    call("deliver", {by: "policy", round: null, outcome: "succeeded"}),
  ].map((step, n) => ({...step, n}));
  const visits = [{stage: "freeze", lap: 0, steps: [0, 1, 2, 3, 4], state: "done"}, {stage: "rewrite", lap: 0, steps: [5, 6, 7], state: "done"},
    {stage: "verify", lap: 0, steps: [8, 9, 10], state: "done"}, {stage: "deliver", lap: 0, steps: [11], state: "done"}];
  return {schema_version: 1, strategy: "controller", steps, visits, stages: [], focus: {state: "ended", actor: null, stage: "deliver", what: "succeeded"},
    lanes: [], path: {direction: null, actors: []}, milestones: [], budgets: {}};
}

test("rounds of one call each stand under one heading, and a call that had nothing to do is counted apart", () => {
  const cells = ui.layout(oneByOne(), catalog).rows[0].cells;
  const headings = cell => cell.batches.map(batch => [batch.by, batch.round, batch.through, batch.steps]);
  assert.deepEqual(headings(cells.freeze), [["controller", 1, 2, [2, 4]]], "R1–2 over two steps, not a heading over each");
  assert.deepEqual(headings(cells.rewrite), [["controller", 3, 3, [6, 7]]], "a round of two calls keeps its own heading");
  assert.deepEqual(headings(cells.verify), [["controller", 4, 4, [9]]]);
  assert.deepEqual(headings(cells.deliver), [["policy", null, null, [11]]]);
  // A one-call round next to a round of several calls joins nothing: its heading names it alone.
  const mixed = oneByOne();
  mixed.steps.push({...call("compare_behavior", {round: 3, index: 2}), n: 12}, {...round(6, ["compare_behavior"]), n: 13}, {...call("compare_behavior", {round: 6}), n: 14});
  mixed.visits[2].steps.push(12, 13, 14);
  assert.deepEqual(headings(ui.layout(mixed, catalog).rows[0].cells.verify).map(([, first, last, steps]) => [first, last, steps]),
    [[4, 4, [9]], [3, 3, [12]], [6, 6, [14]]]);
  // A check nobody configured took the run nowhere (run_flow.OFF): no step of the path, a count beside the lookups.
  const flow = repairing();
  flow.steps.push({...call("compare_behavior", {round: 2, index: 3, outcome: "not_configured", tone: "warn", moves: false, off: true}), n: 15});
  flow.visits[4].steps.push(15);
  const verify = ui.layout(flow, catalog).rows[0].cells.verify;
  assert.deepEqual([verify.batches.map(batch => batch.steps), verify.lookups, verify.idle], [[[10]], [12], [15]]);
  assert.deepEqual(ui.layout(repairing(), catalog).rows[0].cells.verify.idle, []);
});

test("a round that chose one call is listed with that call, and a round of several keeps its line", () => {
  const all = ui.feed(oneByOne(), catalog);
  assert.deepEqual(all.map(row => row.label), ["deliver", "Round 5: no usable answer (unavailable)", "compare_behavior", "save_candidate",
    "run_agent · implement", "Round 3: run_agent, save_candidate", "seal_contract", "create_workspace", "Worker started"]);
  // The call's line says what its round was: the advice it saw, what it cost.
  assert.deepEqual(all[2].notes, ["Round 4", "advice: verify · followed", "110 tokens"]);
  assert.deepEqual(all[4].notes, ["Round 3"], "a call of a round of several says only which round chose it");
  assert.deepEqual(all[5].notes, ["110 tokens"]);
  assert.deepEqual([all[2].id, all[5].id, all[8].id], ["compare_behavior", "", ""], "a tool's id is its handle in the records");
  // Decisions: every round once, as its own line or as the line of its one call.
  assert.deepEqual(ui.feed(oneByOne(), catalog, "decisions").map(row => row.label),
    ["Round 5: no usable answer (unavailable)", "compare_behavior", "Round 3: run_agent, save_candidate", "seal_contract", "create_workspace"]);
  assert.deepEqual(ui.feed(oneByOne(), catalog, "tools").map(row => row.kind).filter(kind => kind !== "tool"), []);
  assert.deepEqual(ui.feed(oneByOne(), named)[4].label, "Author call · implement");
});

test("the hand-over in flight in one line: who passes work to whom, and what it is", () => {
  const short = (extra = {}, names = catalog) => { const now = ui.chain({...repairing(), ...extra}, names);
    return [now.direction, now.nodes.map(node => node.id + ":" + node.stateLabel), now.note, now.others]; };
  assert.deepEqual(short(), ["down", ["controller:waiting", "worker:waiting", "author:working"], "Round 3 · run_agent · repair", 4]);
  assert.equal(short({}, named)[2], "Round 3 · Author call · repair");
  // The fixed order's step needs no "chosen by": the fixed order is the first in the line.
  const fixed = repairing();
  fixed.steps[13] = {...fixed.steps[13], by: "policy", round: null};
  assert.equal(ui.chain({...fixed, path: {direction: "down", actors: ["policy", "worker", "author"]}}, catalog).note, "run_agent · repair");
  // The run waits for its owner; a controller chooses by itself; nobody works once the run has ended.
  assert.deepEqual(short({focus: {state: "attention", actor: "owner", stage: "verify", what: "awaiting_clarification"}, path: {direction: "up", actors: ["worker", "owner"]}}).slice(0, 3),
    ["up", ["worker:waiting", "owner:away"], "waits for the owner"]);
  assert.equal(short({focus: {state: "attention", actor: "owner", stage: "scope", what: "submit"}, path: {direction: "up", actors: ["host", "owner"]}})[2], "waits for Submit");
  const choosing = repairing();
  choosing.steps.push({...round(4, [], {state: "active", outcome: null}), n: 15});
  assert.deepEqual(short({steps: choosing.steps, focus: {state: "active", actor: "controller", stage: "rewrite", what: "choosing", step: 15, round: 4},
    path: {direction: null, actors: []}}).slice(0, 3), [null, ["controller:waiting"], "Round 4: choosing"]);
  assert.deepEqual(short({focus: {state: "ended", actor: null, stage: "deliver", what: "succeeded"}, path: {direction: null, actors: []}}), [null, [], "", 7]);
  assert.deepEqual(ui.chain({}, null), {direction: null, nodes: [], note: "", others: 0});
});

test("the page says what a waiting job needs, what a finished run delivered, and calls things what the catalog calls them", () => {
  const has = (node, name) => (node.className || "").split(" ").includes(name);
  const drawn = (flow, shown = view(), hooks = {}, names = named) => { const page = fakePage(); ui.mount(page.win, hooks).render({...shown, flow}, names); return page; };
  // Names: a tool and a discovery step by what the page calls them, the id in the tooltip; a stage says what it is for.
  const page = drawn(repairing());
  const chips = page.all(page.elements.flow).filter(node => has(node, "chip2"));
  assert.match(chips.find(node => has(node, "focus")).attrs["aria-label"], /^Author call · repair \(run_agent\) · running · Round 3 · What it does$/);
  assert.match(chips[0].attrs["aria-label"], /^Test environment \(env\) · done$/);
  assert.match(page.text(page.elements.flow), /Test environment.*Review service.*Create the workspace.*Seal the contract.*Author call · implement.*Compare with the original/);
  const stages = page.all(page.elements.flow).filter(node => has(node, "fstage"));
  assert.equal(stages[2].attrs["aria-label"], "03 Freeze contract: done · The original's behavior is recorded as the contract");
  assert.equal(stages[3].attrs["aria-label"], "04 Rewrite: active");
  assert.match(page.text(page.elements.now), /The author is writing: repair.*chosen by the controller in round 3 · Next in this batch: Save the candidate/);
  // The milestones are the run's progress: those reached, then the one the run works toward (marked), then the rest.
  const miles = shown => shown.all(shown.elements.now).filter(node => has(node, "mile")).map(node => node.className);
  assert.deepEqual(miles(page), ["mile s-done", "mile s-done", "mile s-pending next", "mile s-pending"]);
  // A run that has ended works toward nothing: a milestone it did not reach is only not reached.
  assert.deepEqual(miles(drawn({...repairing(), focus: {state: "ended", actor: null, stage: "deliver", what: "failed"}})),
    ["mile s-done", "mile s-done", "mile s-pending", "mile s-pending"]);
  assert.match(page.text(page.elements.agents), /Round 3 · Author call · repair/);
  assert.match(page.text(page.elements.activity), /^Activity15 steps · .*Author Author call · repairShow every step$/);
  page.all(page.elements.activity).find(node => has(node, "act-toggle")).listeners.click();
  assert.match(page.text(page.elements.activity), /Save the candidate.*Author call · repair.*Read the feedback history/);
  assert.equal(page.all(page.elements.activity).find(node => has(node, "act") && node.title === "run_agent") !== undefined, true);

  // A job that waits: one sentence, the rest of what the job says under it, and what it waits for in full.
  const waiting = {...repairing(), focus: {state: "attention", actor: "owner", stage: "verify", what: "awaiting_clarification"}, path: {direction: "up", actors: ["worker", "owner"]}};
  const hooks = {pauseText: () => "Paused: the controller waits for an answer (nanolize job-answer). Resume the job after answering.",
    pauseNeeds: () => [{label: "Question clarification-1", text: "Must a stored empty string be returned as it is?"}],
    resultFacts: () => [{label: "Size", value: "16 tokens · 4.8% of the original's 332"}, {label: "Local copy", value: "demo-nanolized"}]};
  const paused = drawn(waiting, view(), hooks);
  assert.match(paused.text(paused.elements.now), /^OwnerPaused: the controller waits for an answer \(nanolize job-answer\)\. Resume the job after answering\.Question clarification-1 Must a stored empty string be returned as it is\?Repository mapped/);
  assert.equal(paused.all(paused.elements.now).filter(node => has(node, "now-needs")).length, 1);
  assert.equal(paused.all(paused.elements.now).filter(node => has(node, "now-facts") || has(node, "now-jump")).length, 0, "no result and no way down while it runs");
  assert.match(paused.text(paused.elements.agents), /Job workerwaiting→Ownerawaywaits for the owner/);
  assert.equal(drawn(repairing(), view(), hooks).all(page.elements.now).filter(node => has(node, "now-needs")).length, 0, "a job that runs needs nothing");

  // An attended job has nothing to say of attendance: its budgets, and nothing else (a real page prints what it is handed).
  const attended = drawn({...repairing(), lanes: repairing().lanes.map(lane => lane.actor === "owner" ? {...lane, state: "idle"} : lane)});
  assert.equal(attended.elements.progress.children.every(child => child && typeof child === "object"), true);
  assert.doesNotMatch(attended.text(attended.elements.progress), /Nobody attends|null/);
  for (const drawnPage of [page, paused, attended]) for (const id of ["now", "flow", "agents", "progress", "activity"])
    assert.equal(drawnPage.all(drawnPage.elements[id]).every(node => node !== null && node !== undefined), true, id);

  // A run that delivered: its result where its owner looks first, and the way to the delivery.
  const ended = {...repairing(), focus: {state: "ended", actor: null, stage: "deliver", what: "completed_with_gaps"}, path: {direction: null, actors: []}};
  const final = drawn(ended, view({job: {status: "completed_with_gaps", result: {summary: "Delivered with gaps."}}}), hooks);
  assert.match(final.text(final.elements.now), /^The run has ended: completed with gaps Delivered with gaps\.Size16 tokens · 4\.8% of the original's 332Local copydemo-nanolizedDelivery details ↓/);
  assert.match(final.text(final.elements.agents), /^AgentsNobody is working nowShow all 7 agents in their layers$/);
  const seen = [];
  final.elements.detail = {scrollIntoView: options => seen.push(options)};
  final.all(final.elements.now).find(node => has(node, "now-jump")).listeners.click();
  assert.deepEqual(seen, [{behavior: "smooth", block: "start"}]);
  // A fact may be a way on (the delivery's report, opened beside the page) and may say one thing more of its value;
  // and a delivery with gaps says under its sentence whether anything failed.
  const more = drawn(ended, view({job: {status: "completed_with_gaps", result: {summary: "Delivered with gaps."}}}), {...hooks,
    resultFacts: () => [{label: "Local copy", value: "demo-nanolized", note: "a folder next to the project's own"},
      {label: "Report", value: "Open the report", href: "/report/"}],
    endNote: () => ({quiet: true, text: "Nothing failed. Not checked, because nothing is configured for it: Installation check."})});
  const [opens] = more.all(more.elements.now).filter(node => has(node, "now-fact-link"));
  assert.deepEqual([opens.href, opens.target, opens.rel, more.text(opens)], ["/report/", "_blank", "noopener noreferrer", "Open the report"]);
  assert.equal(more.text(more.all(more.elements.now).find(node => has(node, "now-fact-note"))), "a folder next to the project's own");
  const [note] = more.all(more.elements.now).filter(node => has(node, "now-note"));
  assert.deepEqual([note.className, more.text(note)], ["now-sub now-note quiet", "Nothing failed. Not checked, because nothing is configured for it: Installation check."]);
  assert.equal(final.all(final.elements.now).filter(node => has(node, "now-note") || has(node, "now-fact-link")).length, 0);
  assert.equal(drawn(ended, view({job: {status: "failed", error: "The baseline failed."}}), {...hooks, resultFacts: () => []})
    .all(final.elements.now).filter(node => has(node, "now-jump")).length, 1, "(the page drawn before is not drawn again)");

  // Before a job: the way to the selection, no budgets to show, and a legend without rounds or planned calls.
  const before = {...repairing(), strategy: null, steps: repairing().steps.slice(0, 3).map(step => step.name === "submit" ? {...step, status: "pending", state: "active"} : step),
    visits: repairing().visits.slice(0, 2), focus: {state: "attention", actor: "owner", stage: "scope", what: "submit", step: 2},
    path: {direction: "up", actors: ["host", "owner"]}, budgets: {}, lanes: repairing().lanes.map(lane => ({...lane, state: lane.actor === "owner" ? "attention" : "pending"}))};
  const fresh = drawn(before, {project: "demo", job: null}, hooks);
  assert.match(fresh.text(fresh.elements.now), /Waiting for you: choose the scope below, then press Submit & start.*Go to the selection ↓/);
  assert.equal(fresh.elements.progress.hidden, true);
  assert.deepEqual([fresh.elements["legend-rounds"].hidden, fresh.elements["legend-planned"].hidden], [true, true]);
  assert.match(fresh.text(fresh.elements.agents), /Host agentnot yet→Ownerneeds youwaits for Submit/);
  // A page served in Chinese (the document's language) names them in Chinese.
  const chinese = fakePage();
  chinese.win.document.documentElement.lang = "zh-CN";
  try {
    ui.mount(chinese.win).render(view({flow: repairing()}), named);
    assert.match(chinese.text(chinese.elements.flow), /测试环境.*创建工作区.*调用 author · 实现.*与原版比较/);
    assert.match(chinese.text(chinese.elements.agents), /第 3 轮 · 调用 author · 修复.*按层级显示全部 7 个角色/);
  } finally { ui.setLocale("en"); }
});

test("the legend explains the dots this run's steps have, and no others", () => {
  // The look of a dot, as its styles draw it: by how the step ended and how that reads.
  const look = (state, tone) => ui.stepLook({state, ...(tone ? {tone} : {})});
  assert.deepEqual([look("done", "good"), look("done", "bad"), look("failed", "bad"), look("done", "warn"), look("blocked", "warn"),
    look("interrupted", "warn"), look("skipped", "warn"), look("skipped", "neutral"), look("skipped"), look("active", "neutral"),
    look("queued", "neutral"), look("done", "neutral"), look("done"), look("unheard_of", "good")],
    ["good", "bad", "bad", "warn", "warn", "warn", "warn", "skipped", "skipped", "running", "planned", "neutral", "neutral", "neutral"]);
  const explained = flow => { const page = fakePage(); ui.mount(page.win).render(view({flow}), catalog);
    return [["steps", "good", "bad", "warn", "running", "neutral", "skipped", "planned", "rounds"].filter(key => !page.elements["legend-" + key].hidden), page]; };
  // A fixed job that skipped a discovery step, ran a check that did not run and a step nobody judges: three more
  // dots to explain, and no rounds, no failure, nothing running or planned.
  const steps = [
    {kind: "progress", stage: "discover", actor: "host", by: "host", name: "env", status: "done", state: "done", tone: "good"},
    {kind: "progress", stage: "discover", actor: "host", by: "host", name: "graph", status: "skipped", state: "skipped", tone: "neutral"},
    call("create_workspace", {by: "policy", round: null}),
    call("compare_behavior", {by: "policy", round: null, outcome: "not_run", tone: "warn"}),
    call("save_candidate", {by: "policy", round: null, outcome: "page", tone: "neutral"}),
    // drawn by no dot: a lookup, and a call that had nothing to do
    call("get_feedback_history", {by: "policy", round: null, outcome: "regressed", tone: "bad"}),
    call("deliver", {by: "policy", round: null, outcome: "not_configured", tone: "warn", moves: false, off: true}),
  ].map((step, n) => ({...step, n}));
  const flow = {steps, visits: [{stage: "discover", lap: 0, steps: [0, 1], state: "done"}, {stage: "freeze", lap: 0, steps: [2, 3, 4, 5, 6], state: "done"}],
    stages: [], focus: {state: "ended", actor: null, what: "succeeded"}, lanes: [], path: {}, milestones: [], budgets: {}};
  assert.deepEqual(explained(flow)[0], ["steps", "good", "warn", "neutral", "skipped"]);
  assert.deepEqual(explained(oneByOne())[0], ["steps", "good", "rounds"]);
  // Nothing has happened: the legend says nothing of steps.
  assert.deepEqual(explained({steps: [], visits: [], stages: [], focus: {state: "idle"}, lanes: [], path: {}, milestones: [], budgets: {}})[0], []);
});

test("the catalog calls a discovery step what stage 01 calls it", () => {
  const dashboard = require("../src/nanolize/assets/run-dashboard.js");
  const listed = Object.fromEntries([...new RegExp("^HOST_STEPS = \\{([^}]*)\\}", "m").exec(python)[1].matchAll(/"(\w+)": "([^"]+)"/g)]
    .map(found => [found[1], found[2]]));
  assert.deepEqual(listed, Object.fromEntries(dashboard.DISCOVER_STEPS.map(step => [step.id, step.label])));
});

test("a capture that took designed files out says how many went, why, and how many designed tests stay", () => {
  // The step's facts (run_flow.py: dropped, dropped_why, kept). Before, every such capture read "the original
  // changed", also one whose designed files broke a check of the project or did not pass themselves, and the
  // count held the designed tests that stayed.
  const capture = detail => ui.factsText(call("create_workspace", {detail}));
  assert.deepEqual(capture({dropped: 3, dropped_why: ["original_changed_in_baseline"]}), ["3 designed files dropped: the original changed"]);
  assert.deepEqual(capture({dropped: 1, dropped_why: ["designed_tests_fail_baseline"], kept: 11}),
    ["1 designed file dropped: their own checks did not pass in the capture, or not the same way in every run · designed tests that stay: 11"]);
  assert.deepEqual(capture({dropped: 2, dropped_why: ["designed_tests_fail_baseline", "breaks_retained_check"], kept: 1}),
    ["2 designed files dropped: their own checks did not pass in the capture, or not the same way in every run; they broke a check of the project · designed tests that stay: 1"]);
  // A record that names no cause, or one the page does not know, is given none.
  assert.deepEqual([capture({dropped: 2}), capture({dropped: 2, dropped_why: ["a_cause_of_tomorrow"]})],
    [["2 designed files dropped"], ["2 designed files dropped"]]);
  ui.setLocale("zh-CN");
  try {
    assert.deepEqual(capture({dropped: 1, dropped_why: ["breaks_retained_check"], kept: 4}),
      ["丢弃了 1 个设计出的文件：它们让项目自己的一项检查失败了 · 留下的设计出的测试：4"]);
    // Every sentence of it, in Chinese (the marks between the parts are the translation's).
    assert.deepEqual(capture({dropped: 3, dropped_why: ["original_changed_in_baseline"]}), ["丢弃了 3 个设计出的文件：原版发生了变化"]);
    assert.deepEqual(capture({dropped: 2, dropped_why: ["designed_tests_fail_baseline", "breaks_retained_check"]}),
      ["丢弃了 2 个设计出的文件：它们自己的检查在这次采集中没有通过，或者各次运行的结果不一样；它们让项目自己的一项检查失败了"]);
    assert.deepEqual(capture({dropped: 2}), ["丢弃了 2 个设计出的文件"]);
  } finally { ui.setLocale("en"); }
});

test("every string of the flow has a Chinese translation with the same slots, and none is stale", () => {
  const used = new Set([...source.matchAll(/\bT\("((?:[^"\\]|\\.)*)"/g)].map(m => JSON.parse(`"${m[1]}"`)));
  // Text the script translates from data: the catalog's actors and layers and the milestones
  // (run_flow.py), the states of lanes, steps and stages, and why a lap began.
  for (const m of python.matchAll(/"(?:title|does|arrives)": "([^"]+)"/g)) used.add(m[1]);
  // What the page calls the job's tools and the discovery steps, and what each stage is for (the catalog's, also from run_flow.py).
  for (const table of ["STAGE_DOES", "TOOL_TITLES", "HOST_STEPS"])
    for (const m of new RegExp("^" + table + " = \\{([^}]*)\\}", "m").exec(python)[1].matchAll(/: "([^"]+)"/g)) used.add(m[1]);
  // Singular and plural of a count, and the label of a budget row, are passed to T by their callers.
  for (const m of source.matchAll(/\bcount\([^,]+, "([^"]+)", "([^"]+)"\)/g)) { used.add(m[1]); used.add(m[2]); }
  for (const m of source.matchAll(/\bused\("([^"]+)"/g)) used.add(m[1]);
  for (const value of Object.values(ui.LANE_STATE)) used.add(value);
  for (const value of ["implement", "screen", "repair", "optimize", "reviewer", "restore", "merge", "re-freeze", "parallel authors", "review", "rewrite", "hand-over",
    "done", "running", "queued", "blocked", "failed", "skipped", "interrupted", "active", "pending", "looped", "paused", "gap", "notrun",
    "stopped", "unknown", "All", "Decisions", "Tools", "People", "Events",
    // what a delivery requires (deliver's require, but any), the word that tells its calls apart
    "best reachable", "no failures", "succeeded",
    // what a parallel group does with what its authors wrote (run_parallel_agents' group), the word that tells its calls apart
    "split", "speculate"]) used.add(value);
  assert.deepEqual([...used].filter(key => !Object.hasOwn(ui.ZH, key)), [], "untranslated");
  assert.deepEqual(Object.keys(ui.ZH).filter(key => !used.has(key)), [], "stale translations");
  for (const [key, value] of Object.entries(ui.ZH)) assert.deepEqual(slots(value), slots(key), key);
  assert.equal(ui.setLocale("fr"), "en");
});

/* A minimal document: enough for mount() to render into, and to find what it rendered. */
function fakePage() {
  const element = tag => {
    const node = {tag, dataset: {}, style: {setProperty(key, value) { node.style[key] = value; }}, attrs: {}, children: [], className: "",
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); }, getAttribute: key => node.attrs[key] ?? null,
      addEventListener: (type, listener) => { node.listeners = {...node.listeners, [type]: listener}; }};
    Object.defineProperty(node, "firstChild", {get: () => node.children[0]});
    return node;
  };
  const elements = {};
  const document = {documentElement: {lang: "en"}, getElementById: id => elements[id] ||= element("div"), createElement: element,
    createElementNS: (_, tag) => element(tag), createTextNode: text => ({text})};
  const all = node => [node, ...(node.children || []).flatMap(all)];
  const text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(text).join("");
  return {win: {document}, elements, all, text};
}

test("the page draws the flow, the sentence, the actors in their layers, the budgets and the steps, and opens a stage on click", () => {
  const page = fakePage(), opened = [];
  const mounted = ui.mount(page.win, {onStage: id => opened.push(id), stageTitle: title => title.toUpperCase(), selectedStage: () => "rewrite"});
  mounted.render(view({flow: repairing()}), catalog);
  const flow = page.elements.flow;
  assert.equal(flow.style["--cols"], "6");
  const stages = page.all(flow).filter(node => (node.className || "").split(" ").includes("fstage"));
  assert.deepEqual(stages.map(node => node.attrs["aria-label"]).slice(3, 5), ["04 REWRITE: active", "05 VERIFY & REPAIR: looped"]);
  assert.match(stages[3].className, /\bhere\b.*\bselected\b/);
  stages[4].listeners.click();
  assert.deepEqual(opened, ["verify"]);
  const chips = page.all(flow).filter(node => (node.className || "").split(" ").includes("chip2"));
  assert.equal(chips.length, 10, "every step but the launch, the three rounds and the lookup");
  assert.equal(chips.filter(node => /\bfocus\b/.test(node.className)).length, 1);
  assert.equal(chips.filter(node => /\bs-queued\b/.test(node.className)).length, 1);
  assert.match(page.text(flow), /Lap 2.*↩ repair/);
  assert.match(page.text(flow), /1 lookup/);
  assert.match(page.text(page.elements.now), /Author.*The author is writing: repair.*Repository mapped/);
  // The legend explains the dots this flow has (done, a regression, the call that runs, the call that waits) and
  // its rounds; no dot the flow does not have.
  const explained = drawn => ["good", "bad", "warn", "running", "neutral", "skipped", "planned", "rounds"].filter(key => !drawn.elements["legend-" + key].hidden);
  assert.deepEqual(explained(page), ["good", "bad", "running", "planned", "rounds"]);
  assert.equal(page.elements["legend-steps"].hidden, false);
  // Agents, as the page opens: the hand-over in flight in one line, and a way to every layer.
  const agents = page.elements.agents, has = (node, name) => (node.className || "").split(" ").includes(name);
  const find = (root, name) => page.all(root).filter(node => has(node, name));
  assert.equal(agents.className, "agents compact");
  assert.match(page.text(agents), /^AgentsControllerwaiting→Job workerwaiting→AuthorworkingRound 3 · run_agent · repairShow all 7 agents in their layers$/);
  assert.deepEqual(find(agents, "chain").map(node => node.className), ["chain d-down"]);
  assert.equal(find(agents, "tier").length, 0);
  const toggle = find(agents, "agents-toggle")[0];
  assert.equal(toggle.attrs["aria-expanded"], "false");
  toggle.listeners.click();
  // Every layer: a row for each, a line between two rows, the hand-over in flight on two of them.
  assert.equal(agents.className, "agents");
  assert.equal(find(agents, "agents-toggle")[0].attrs["aria-expanded"], "true");
  assert.match(page.text(agents), /Agents.*Show only who is working.*Layer 1.*People.*Owner.*away.*↓ starts a run.*Layer 3.*Orchestration.*Controller.*waiting.*Mainline.*not in this run.*↓ tool calls, each with a receipt.*Round 3.*Job worker.*↓ starts a session or runs the checks.*run_agent · repair.*Layer 5.*Called by a tool.*Author.*working.*Verifier.*idle/);
  const links = find(agents, "tlink");
  assert.deepEqual(links.map(node => node.className), ["tlink", "tlink", "tlink moving d-down", "tlink moving d-down"]);
  const cards = find(agents, "agent");
  assert.deepEqual(cards.filter(node => has(node, "on-path")).map(node => node.attrs["aria-label"].split(":")[0]), ["Controller", "Job worker", "Author"]);
  assert.match(cards[3].className, /\bst-off\b/, "an actor with no part in this run keeps its place");
  // Two actors in a layer between two others join the lines above and below; the one on the path carries the hand-over down.
  const fans = find(agents, "tier").map(node => node.className);
  assert.deepEqual(fans, ["tier", "tier", "tier fan-up fan-down", "tier", "tier fan-up"]);
  assert.deepEqual(find(agents, "tstub").map(node => node.className),
    ["tstub", "tstub moving d-down", "tstub", "tstub", "tstub moving d-down", "tstub"]);
  // Clicking an actor opens its last step, in either form: the author's call from the line, the verifier's comparison from its layer.
  const steps = [];
  const again = fakePage(), second = ui.mount(again.win, {onStep: step => steps.push([step.tool, step.stage])});
  second.render(view({flow: repairing()}), catalog);
  const within = name => again.all(again.elements.agents).filter(node => has(node, name));
  within("chain-node").find(node => /^Author/.test(node.attrs["aria-label"])).listeners.click();
  assert.deepEqual(steps, [["run_agent", "rewrite"]]);
  within("agents-toggle")[0].listeners.click();
  within("agent").find(node => /^Verifier/.test(node.attrs["aria-label"])).listeners.click();
  assert.deepEqual(steps, [["run_agent", "rewrite"], ["compare_behavior", "verify"]]);
  assert.equal(again.all(again.elements.flow).filter(node => has(node, "picked")).length, 1, "and marks it in the flow");
  within("agent").find(node => /^Mainline/.test(node.attrs["aria-label"])).listeners.click();
  assert.equal(steps.length, 2, "an actor that took no step opens nothing");
  // A viewer's choice of form is kept where the browser keeps anything, and the page works where it keeps nothing.
  const kept = {}, storing = fakePage();
  storing.win.localStorage = {getItem: key => kept[key] ?? null, setItem: (key, value) => { kept[key] = value; }};
  ui.mount(storing.win).render(view({flow: repairing()}), catalog);
  storing.all(storing.elements.agents).find(node => has(node, "agents-toggle")).listeners.click();
  assert.deepEqual(kept, {"nanolize.run.layers": "open"});
  storing.all(storing.elements.activity).find(node => has(node, "act-toggle")).listeners.click();
  assert.deepEqual(kept, {"nanolize.run.layers": "open", "nanolize.run.activity": "open"});
  const returning = fakePage();
  returning.win.localStorage = storing.win.localStorage;
  ui.mount(returning.win).render(view({flow: repairing()}), catalog);
  assert.equal(returning.elements.agents.className, "agents", "the layers are shown to a viewer who asked for them before");
  assert.equal(returning.elements.activity.className, "activity", "and so is every step");
  const refusing = fakePage();
  Object.defineProperty(refusing.win, "localStorage", {get() { throw new Error("blocked"); }});
  ui.mount(refusing.win).render(view({flow: repairing()}), catalog);
  assert.deepEqual([refusing.elements.agents.className, refusing.elements.activity.className], ["agents compact", "activity compact"]);
  // That nobody attends the job is said once, with its budgets.
  assert.match(page.text(page.elements.progress), /The controller.s questions do not pause this job/);
  assert.equal(page.elements.progress.hidden, false);
  assert.match(page.text(page.elements.progress), /Controller rounds.*3 of 100/);
  // Activity, as the page opens: one line with the number of steps and the newest that happened; every step on request.
  const activity = page.elements.activity;
  assert.equal(activity.className, "activity compact");
  assert.match(page.text(activity), /^Activity15 steps · .*Author run_agent · repairShow every step$/);
  assert.equal(find(activity, "act").length, 0);
  find(activity, "act-toggle")[0].listeners.click();
  assert.equal(activity.className, "activity");
  assert.equal(find(activity, "act-toggle")[0].attrs["aria-expanded"], "true");
  assert.match(page.text(activity), /Activity.*Hide the steps.*save_candidate.*run_agent · repair/);
  assert.equal(find(activity, "act").length, 15);
  find(activity, "act-toggle")[0].listeners.click();
  assert.equal(find(activity, "act").length, 0, "and closed again");
  // Without a flow (an older server) nothing is drawn and nothing fails.
  ui.mount(fakePage().win).render({job: null}, catalog);
});

/* ------------------------------ work at the same time ------------------------------ */
/* A pair: the main job froze its contract while its draft job wrote the first implementation in a parallel group. */
const PAIR_TOOLS = {...named.tools, capture_baseline: {...entry("freeze", "verifier"), title: "Capture the original baseline"},
  run_parallel_agents: {...entry("rewrite", "author"), title: "Run a parallel group"}, finish_draft: {...entry("rewrite", "worker"), title: "End the draft job"},
  import_draft: {...entry("rewrite", "worker"), title: "Import the draft job's code"}};
const pairCatalog = {...named, tools: PAIR_TOOLS};
const mainline = (tool, extra = {}) => ({kind: "tool", tool, stage: PAIR_TOOLS[tool].stage, actor: PAIR_TOOLS[tool].actor, by: "policy", moves: true,
  status: "ok", state: "done", outcome: "done", tone: "good", round: null, index: null, detail: {}, ...extra});
const groupStep = (authors, extra = {}) => mainline("run_parallel_agents", {id: "op-4", status: "running", state: "active", outcome: "running", tone: "neutral",
  detail: {group: "split", requests: authors.length, role: "implement", layer: {numbers: [1], of: 2}, authors}, ...extra});
const WRITING = [{scope: "scope-1", state: "ended", status: "completed"}, {scope: "scope-2", state: "running", status: null},
  {scope: null, state: "waiting", status: null}];
function pair(draft = {}) {
  const steps = [mainline("create_workspace"), mainline("capture_baseline", {state: "active", status: "running", outcome: "running", tone: "neutral"})]
    .map((step, n) => ({...step, n, visit: 0}));
  const flow = {schema_version: 1, strategy: "controller", steps, visits: [{stage: "freeze", lap: 0, steps: [0, 1], state: "active", host: false}], laps: 1,
    stages: [{id: "freeze", state: "active", visits: 1}], focus: {state: "active", actor: "verifier", stage: "freeze", what: "capture_baseline", step: 1, by: "policy"},
    lanes: [{actor: "policy", state: "waiting", last: 1, steps: 2}, {actor: "verifier", state: "active", last: 1, steps: 1}], path: {}, milestones: [], budgets: {}};
  return view({flow, draft: {job_id: "d".repeat(32), status: "running", phase: "controller", message: "",
    steps: [mainline("create_workspace"), mainline("seal_contract"), groupStep(WRITING)],
    visits: [{stage: "freeze", lap: 0, steps: [0, 1], state: "done", host: false}, {stage: "rewrite", lap: 0, steps: [2], state: "active", host: false}],
    focus: 2, ...draft}});
}
const classed = (page, node, name) => page.all(node).filter(item => (item.className || "").split(" ").includes(name));
// The columns of a row of the flow that hold a step, counted from 1 as the page numbers its stages.
const filled = row => row.children.map((cell, index) => (cell.children || []).length && index ? index : null).filter(Boolean);

test("a parallel group's authors are named one by one, each with how its session looks", () => {
  assert.deepEqual(ui.groupAuthors(groupStep(WRITING)), [{label: "scope-1", look: "good"}, {label: "scope-2", look: "running"}, {label: "request 3", look: "planned"}]);
  // A speculating group's requests are versions of one piece of work; one that failed, and one of a group that stopped before it returned.
  assert.deepEqual(ui.groupAuthors(groupStep([{scope: null, state: "ended", status: "failed"}, {scope: null, state: "unknown", status: null}],
    {detail: {group: "speculate", authors: [{scope: null, state: "ended", status: "failed"}, {scope: null, state: "unknown", status: null}]}})),
    [{label: "version 1", look: "bad"}, {label: "version 2", look: "skipped"}]);
  // A step that is no group, and a group the page was told no author of, has none.
  assert.deepEqual([ui.groupAuthors(mainline("run_agent")), ui.groupAuthors(groupStep([], {detail: {group: "split"}})), ui.groupAuthors(null)], [[], [], []]);
  assert.deepEqual(ui.groupAuthors(groupStep(WRITING)).map(author => author.label).slice(2), ["request 3"]);
  ui.setLocale("zh-CN");
  try { assert.equal(ui.groupAuthors(groupStep(WRITING))[2].label, "请求 3"); } finally { ui.setLocale("en"); }
});

/* The sessions that work at the same time inside one step: a group's authors, a test design's designers. */
const designStep = (designers, extra = {}) => ({kind: "tool", id: "op-6", tool: "design_leaf_tests", stage: "freeze", actor: "test_agents", by: "policy", moves: true,
  status: "running", state: "active", outcome: "running", tone: "neutral", round: null, index: null, at: "2026-11-14T10:00:00+00:00", seconds: null,
  detail: {designers}, ...extra});
const DESIGNING = [{leaf: "gui", round: 1, batch: 1, state: "ended", status: "completed"}, {leaf: "tk", round: 1, batch: 1, state: "ended", status: "failed"},
  {leaf: "tk", round: 2, batch: 1, state: "running", status: null}, {leaf: "cli", round: 2, batch: 2, state: "unknown", status: null}];
const WRITTEN = [{scope: "scope-1", state: "ended", status: "completed", capabilities: ["reader", "schema"]},
  {scope: "scope-2", state: "running", status: null, capabilities: ["merge"]}, {scope: null, state: "waiting", status: null}];

test("a step's sessions are rows of one kind, whoever works in them", () => {
  /* Before, only a parallel group's authors were known to the page, by scope and state. A test design, which
     runs one session a leaf at once for a quarter of an hour, was one step with nothing under it. */
  const group = groupStep(WRITTEN);
  assert.deepEqual(ui.stepSessions(group), [
    {label: "scope-1", look: "good", state: "ended", capabilities: ["reader", "schema"], round: null, work: "implement"},
    {label: "scope-2", look: "running", state: "running", capabilities: ["merge"], round: null, work: "implement"},
    {label: "request 3", look: "planned", state: "waiting", capabilities: [], round: null, work: "implement"}]);
  // A designer by the leaf it designs tests for (a further batch of a leaf says which), with its round.
  assert.deepEqual(ui.stepSessions(designStep(DESIGNING)).map(row => [row.label, row.look, row.round, row.work, row.capabilities]), [
    ["gui", "good", 1, "design", ["gui"]], ["tk", "bad", 1, "design", ["tk"]], ["tk", "running", 2, "design", ["tk"]],
    ["cli · batch 2", "skipped", 2, "design", ["cli"]]]);
  // A step with neither has none, and so has no step.
  assert.deepEqual([ui.stepSessions(mainline("run_agent")), ui.stepSessions(designStep([])), ui.stepSessions(null)], [[], [], []]);
  // What a session does, or how it ended, in a word.
  assert.deepEqual(ui.stepSessions(designStep(DESIGNING)).map(ui.sessionWord), ["completed", "not completed", "designing tests", "did not return"]);
  assert.deepEqual(ui.stepSessions(group).map(ui.sessionWord), ["completed", "writing", "not started yet"]);
  const repair = groupStep(WRITTEN.slice(1, 2), {detail: {group: "speculate", role: "repair", authors: WRITTEN.slice(1, 2)}});
  assert.equal(ui.sessionWord(ui.stepSessions(repair)[0]), "repairing");
  // No session says how long it ran: the page says who works on what (a model that still carries times shows none).
  const timed = groupStep([{...WRITTEN[0], start: 6, seconds: 300}]);
  assert.deepEqual(Object.keys(ui.stepSessions(timed)[0]), ["label", "look", "state", "capabilities", "round", "work"]);
});

test("the flow lists a step's sessions: a group's all, a design's newest round, and counts what does not fit", () => {
  assert.deepEqual(ui.listedSessions(groupStep(WRITTEN)), {rows: ui.stepSessions(groupStep(WRITTEN)), more: 0, round: null});
  // A design in its second round: that round's sessions, and which round they are.
  const design = ui.listedSessions(designStep(DESIGNING));
  assert.deepEqual([design.rows.map(row => row.label), design.more, design.round], [["tk", "cli · batch 2"], 0, 2]);
  // One round only: nothing to tell apart.
  assert.equal(ui.listedSessions(designStep(DESIGNING.slice(0, 2))).round, null);
  // More than fit: the ones that run first, in their own order, and the rest counted.
  const many = Array.from({length: 9}, (_, n) => ({leaf: "leaf" + n, round: 1, batch: 1, state: n === 7 ? "running" : "ended", status: n === 7 ? null : "completed"}));
  const listed = ui.listedSessions(designStep(many), 3);
  assert.deepEqual([listed.rows.map(row => row.label), listed.more], [["leaf7", "leaf0", "leaf1"], 6]);
  assert.deepEqual(ui.listedSessions(mainline("run_agent")), {rows: [], more: 0, round: null});
});

test("a comparison that runs says how many of its checks have their result and how many run at once", () => {
  /* Before, a comparison was one step of the page from its start to its end, whether it ran its sixty checks
     eight at once or one after another. */
  const comparing = {kind: "tool", tool: "compare_behavior", state: "active"};
  const far = checks => ui.checksProgress({tool: "compare_behavior", stage: "checks", checks}, comparing);
  assert.deepEqual(far({total: 61, done: 12, at_once: 8}), {done: 12, total: 61, ratio: 12 / 61, text: "12 / 61 checks · up to 8 at once"});
  assert.deepEqual(far({total: 61, done: 61, at_once: 1}), {done: 61, total: 61, ratio: 1, text: "61 / 61 checks · one at a time"});
  assert.equal(far({total: 5, done: 9}).text, "5 / 5 checks", "never more than there are, and no word of a number it was not given");
  // A batch a compute node runs: how far it is there is not known here.
  assert.deepEqual(far({total: 61, done: 0, at_once: 6, place: "compute_node"}),
    {done: null, total: 61, ratio: null, text: "61 checks · on a compute node · up to 6 at once"});
  // Only the step that reports, while it runs, and only where it counted checks.
  assert.equal(ui.checksProgress({tool: "compare_behavior", checks: {total: 3, done: 1}}, {...comparing, state: "done"}), null);
  assert.equal(ui.checksProgress({tool: "capture_baseline", checks: {total: 3, done: 1}}, comparing), null);
  assert.equal(ui.checksProgress({tool: "compare_behavior", stage: "checks"}, comparing), null);
  assert.equal(ui.checksProgress(null, comparing), null);
  ui.setLocale("zh-CN");
  try { assert.equal(far({total: 61, done: 12, at_once: 8}).text, "12 / 61 项检查 · 最多同时 8 项"); } finally { ui.setLocale("en"); }
});

test("the capabilities somebody works on now are named for the function graph, in either job of a pair", () => {
  /* The graph is what the scope was chosen on: a leaf a designer writes tests for, and the leaves of the scope an
     author writes, are marked there while the step runs. */
  const shown = pair({steps: [mainline("create_workspace"), groupStep(WRITTEN)]});
  shown.flow.steps = [mainline("create_workspace"), designStep(DESIGNING)].map((step, n) => ({...step, n}));
  const marks = ui.liveLeaves(shown);
  assert.deepEqual([...marks.keys()], ["gui", "tk", "cli", "reader", "schema", "merge"]);
  // Of a design in its second round a leaf's newest session counts: tk is written for again, gui is done.
  assert.deepEqual([marks.get("gui"), marks.get("tk")], [[{look: "good", work: "design", job: "main", word: "completed"}],
    [{look: "running", work: "design", job: "main", word: "designing tests"}]]);
  // The draft job's authors are named as such: both jobs may work on one capability at once.
  assert.deepEqual(marks.get("merge"), [{look: "running", work: "implement", job: "draft", word: "Draft job · writing"}]);
  // Nothing once no step with sessions runs: the graph then shows what the records say.
  shown.flow.steps[1] = designStep(DESIGNING, {state: "done", status: "ok"});
  delete shown.draft;
  assert.equal(ui.liveLeaves(shown).size, 0);
  assert.equal(ui.liveLeaves({}).size, 0);
  // A call of one author works on capabilities too (its step says which: detail.writes), and is marked while it
  // runs; before, only the sessions of a group were, and a job that wrote scope after scope marked nothing.
  const alone = (state, detail) => ({flow: {steps: [{kind: "tool", tool: "run_agent", state, detail}]}});
  assert.deepEqual([...ui.liveLeaves(alone("active", {role: "repair", scope: "scope-2", writes: ["merge", "schema", 7]}))], [
    ["merge", [{look: "running", work: "repair", job: "main", word: "repairing"}]],
    ["schema", [{look: "running", work: "repair", job: "main", word: "repairing"}]]]);
  assert.deepEqual(ui.liveLeaves(alone("active", {writes: ["merge"]})).get("merge"), [{look: "running", work: "implement", job: "main", word: "writing"}]);
  assert.equal(ui.liveLeaves(alone("done", {writes: ["merge"]})).size, 0);
  assert.equal(ui.liveLeaves(alone("active", {scope: "scope-2"})).size, 0);
  assert.equal(ui.liveLeaves({flow: {steps: [{kind: "tool", tool: "compare_behavior", state: "active", detail: {writes: ["merge"]}}]}}).size, 0);
  // In a pair the draft job's single call is marked as the draft job's.
  assert.deepEqual(ui.liveLeaves({draft: {steps: [{kind: "tool", tool: "run_agent", state: "active", detail: {writes: ["merge"]}}]}}).get("merge"),
    [{look: "running", work: "implement", job: "draft", word: "Draft job · writing"}]);
  // And a single call lists no session under its step: there is one author, and the step is it.
  assert.deepEqual(ui.stepSessions({kind: "tool", tool: "run_agent", state: "active", detail: {writes: ["merge"]}}), []);
  // What a design does while its designers work, for the run's sentence: those of its newest round.
  assert.equal(ui.designersNow(designStep(DESIGNING)), "1 of 2 designers are writing tests at once, one a leaf");
  assert.equal(ui.designersNow(designStep(DESIGNING.slice(0, 2))), "", "none runs: the step's own progress says where it is");
});

test("the page draws a step's sessions under it, and under a comparison that runs how far its checks are", () => {
  const page = fakePage();
  const mounted = ui.mount(page.win);
  const shown = pair({steps: [mainline("create_workspace"), groupStep(WRITTEN)], focus: 1});
  shown.flow.steps = [mainline("create_workspace"), designStep(DESIGNING)].map((step, n) => ({...step, n, visit: 0}));
  shown.flow.focus = {state: "active", actor: "test_agents", stage: "freeze", what: "design_leaf_tests", step: 1, by: "policy"};
  mounted.render(shown, pairCatalog);
  let rows = classed(page, page.elements.flow, "flap");
  // A design lists the sessions of its newest round, by leaf; a group its authors, by scope. No time stands beside one.
  assert.match(page.text(rows[0]), /round 2tkcli · batch 2$/);
  assert.match(page.text(rows[1]), /Run a parallel group · split · 3 authorsscope-1scope-2request 3$/);
  assert.deepEqual(classed(page, rows[0], "chip2-author").map(node => node.className), ["chip2-author l-running", "chip2-author l-skipped"]);
  assert.match(page.text(page.elements.now), /^test agents1 of 2 designers are writing tests at once, one a leaf/);
  // No panel of lanes is drawn anywhere: the page has no such place, and the flow no such part.
  assert.equal(typeof mounted.renderWork, "undefined");
  assert.equal(page.elements["detail-work"], undefined);
  // A comparison that runs: a line under its step, with a bar as wide as the share of its checks that are done.
  const comparing = {...mainline("capture_baseline"), tool: "compare_behavior", stage: "freeze", status: "running", state: "active", outcome: "running", tone: "neutral"};
  const compared = view({job: {...view().job, step_progress: {tool: "compare_behavior", stage: "checks", checks: {total: 60, done: 15, at_once: 8}}},
    flow: {...pair().flow, steps: [mainline("create_workspace"), comparing].map((step, n) => ({...step, n, visit: 0}))}});
  mounted.render(compared, pairCatalog);
  rows = classed(page, page.elements.flow, "flap");
  const line = classed(page, rows[0], "chip2-progress");
  assert.deepEqual(line.map(page.text), ["15 / 60 checks · up to 8 at once"]);
  assert.equal(classed(page, line[0], "chip2-bar")[0].children[0].style.width, "25%");
  // On a compute node the bar says nothing it does not know.
  compared.job.step_progress.checks = {total: 60, done: 0, at_once: 4, place: "compute_node"};
  mounted.render(compared, pairCatalog);
  const node = classed(page, classed(page, page.elements.flow, "flap")[0], "chip2-progress")[0];
  assert.equal(page.text(node), "60 checks · on a compute node · up to 4 at once");
  assert.match(classed(page, node, "chip2-bar")[0].className, /\bunknown\b/);
  // A step that does not report, and a draft job's step, have no such line.
  delete compared.job.step_progress;
  mounted.render(compared, pairCatalog);
  assert.equal(classed(page, page.elements.flow, "chip2-progress").length, 0);
});

test("while the run waits for its owner, the answer and what the owner can do stand under its sentence", async () => {
  /* Before, the question stood at the top and the way to answer it was a command; the job's resume stood under the
     stage's detail, a screen below the sentence that said the job waits. */
  const page = fakePage(), sent = [];
  const ask = {path: "/api/jobs/x/answer", id: "clarification-1", body: {request_id: "clarification-1"}};
  const resume = {tag: "button", className: "button", children: [], text: "Resume from the last checkpoint"};
  const mounted = ui.mount(page.win, {pauseText: () => "Paused: the controller waits for an answer.",
    pauseNeeds: () => [{label: "Question clarification-1", text: "Is zero a value?", ask}, {label: "The job's last event", text: "Waiting."}],
    nowActions: () => [resume], onAnswer: async (given, text) => { sent.push([given.path, given.id, text]); return sent.length > 1; }});
  const waiting = view({job: {...view().job, status: "paused"},
    flow: {...repairing(), focus: {state: "attention", actor: "owner", stage: "verify", what: "awaiting_clarification"}}});
  mounted.render(waiting, catalog);
  const boxes = () => classed(page, page.elements.now, "now-answer-t"), buttons = () => classed(page, page.elements.now, "now-answer-b");
  assert.equal(boxes().length, 1, "one box, under the question that can be answered");
  assert.deepEqual(classed(page, page.elements.now, "now-acts")[0].children, [resume]);
  // What is typed stays while the page is drawn again, as it is with every answer of the server.
  boxes()[0].value = "  Yes: zero is a value.  ";
  boxes()[0].listeners.input();
  mounted.render(waiting, catalog);
  assert.equal(boxes()[0].value, "  Yes: zero is a value.  ");
  // Sent trimmed, once; an answer the server refused stays in the box, one it took is gone.
  await buttons()[0].listeners.click();
  assert.deepEqual(sent, [["/api/jobs/x/answer", "clarification-1", "Yes: zero is a value."]]);
  assert.equal(buttons()[0].disabled, false);
  mounted.render(waiting, catalog);
  assert.equal(boxes()[0].value, "  Yes: zero is a value.  ");
  await buttons()[0].listeners.click();
  mounted.render(waiting, catalog);
  assert.equal(boxes()[0].value, "");
  // Nothing is sent of an empty box, and a run that waits for nobody has neither a box nor a button there.
  await buttons()[0].listeners.click();
  assert.equal(sent.length, 2);
  mounted.render(view({flow: repairing()}), catalog);
  assert.deepEqual([boxes().length, classed(page, page.elements.now, "now-acts").length], [0, 0]);
});

test("a controller job's unchosen steps are its mainline's, a fixed job's the fixed order's", () => {
  /* Before, both read "fixed order": a controller job's freeze, first implementation and first comparison
     looked like a fixed job's, though the page calls the same steps the mainline's once a round delegates them. */
  const step = mainline("create_workspace");
  assert.deepEqual([ui.chosenBy(step, "controller"), ui.chosenBy(step, "fixed"), ui.chosenBy(step)], ["mainline", "fixed order", "fixed order"]);
  const running = pair().flow;
  assert.equal(ui.sentence(view(), running, pairCatalog).sub, "the mainline's step");
  assert.equal(ui.sentence(view(), {...running, strategy: "fixed"}, pairCatalog).sub, "the fixed order's step");
  assert.deepEqual(ui.lanes(running, catalog).map(lane => lane.title), ["Mainline", "Verifier"]);
  assert.deepEqual(ui.lanes({...running, strategy: "fixed"}, catalog).map(lane => lane.title), ["Fixed order", "Verifier"]);
  assert.equal(ui.feed(running, pairCatalog)[0].notes[0], "mainline");
  const tags = (shown, names = pairCatalog) => { const page = fakePage(); ui.mount(page.win).render(shown, names); return classed(page, page.elements.flow, "ftag").map(page.text); };
  assert.deepEqual(tags(pair()), ["mainline", "mainline", "mainline"]);
  const fixed = pair(); fixed.flow.strategy = "fixed"; delete fixed.draft;
  assert.deepEqual(tags(fixed), ["fixed order"]);
});

test("what a pair's draft job does is said under the run's own sentence, until the main job takes its files", () => {
  assert.deepEqual(ui.draftSentence(pair(), pairCatalog), {state: "active", since: null,
    text: "The draft job is writing the first implementation: Run a parallel group · split · 3 authors", sub: "1 of 3 authors writing · layer 1 of 2"});
  assert.equal(ui.draftSentence(pair({focus: null}), pairCatalog).text, "The draft job is writing the first implementation");
  assert.deepEqual(ui.draftSentence(pair({status: "draft_ready", focus: null}), pairCatalog),
    {state: "done", text: "The draft job's first implementation is ready", sub: "The main job imports it once its contract is sealed"});
  assert.equal(ui.draftSentence(pair({status: "queued"}), pairCatalog).text, "The draft job is queued");
  assert.equal(ui.draftSentence(pair({status: "unavailable"}), pairCatalog).text, "The draft job's record cannot be read right now");
  assert.deepEqual(ui.draftSentence(pair({status: "failed"}), pairCatalog), {state: "stopped", text: "The draft job has stopped: failed",
    sub: "Without its files the main job writes the first implementation itself"});
  // Nothing for a single job, once the main job imported (or found no draft), and once the run ended.
  assert.equal(ui.draftSentence(view({flow: pair().flow}), pairCatalog), null);
  const taken = pair({status: "draft_ready"});
  taken.flow.steps.push(mainline("import_draft", {n: 2}));
  assert.equal(ui.draftSentence(taken, pairCatalog), null);
  const waiting = pair({status: "draft_ready"});
  waiting.flow.steps.push(mainline("import_draft", {n: 2, state: "active", status: "running"}));
  assert.equal(ui.draftSentence(waiting, pairCatalog).state, "done", "an import that still waits has taken nothing");
  const ended = pair(); ended.flow.focus = {state: "ended", what: "succeeded"};
  assert.equal(ui.draftSentence(ended, pairCatalog), null);
});

/* In parallel mode a draft job goes on after its first implementation (strategies.advice.planned): its controller
   chose one group for every scope, the mainline compared what it wrote, and a round chose a repair, which runs. */
const chosen = (tool, round, extra = {}) => mainline(tool, {by: "controller", round, ...extra});
function draftRepairs(draft = {}) {
  const shown = pair({
    steps: [mainline("create_workspace"), mainline("seal_contract"), chosen("run_parallel_agents", 1, {detail: {group: "split", requests: 2, role: "implement"}}),
      chosen("compare_behavior", 1, {follow: 1, outcome: "regressed", tone: "bad"}),
      chosen("run_agent", 2, {state: "active", status: "running", outcome: "running", tone: "neutral", detail: {role: "repair"}})],
    visits: [{stage: "freeze", lap: 0, steps: [0, 1], state: "done", host: false}, {stage: "rewrite", lap: 0, steps: [2], state: "done", host: false},
      {stage: "verify", lap: 0, steps: [3], state: "done", host: false}, {stage: "rewrite", lap: 1, steps: [4], state: "active", host: false}],
    focus: 4, used: {rounds: 2, author_calls: 2, author_tokens: 68162071, controller_tokens: 1079724}, ...draft});
  return shown;
}
const REPAIR_TOOLS = {...PAIR_TOOLS, compare_behavior: {...entry("verify", "verifier"), title: "Compare with the original"},
  run_agent: {...entry("rewrite", "author"), title: "Run the author"}, seal_contract: {...entry("freeze", "worker"), title: "Seal the contract"}};
const repairCatalog = {...named, tools: REPAIR_TOOLS};

test("a draft job that went on to compare and repair says so, and whether the main job still freezes", () => {
  /* Before, the line read "The draft job is writing the first implementation: Compare with the original": a draft
     job was taken to end with its first implementation, as it does without the parallel mode. */
  assert.equal(ui.draftCompared(pair().draft), false);
  assert.equal(ui.draftCompared(draftRepairs().draft), true);
  // A comparison a round chose that has not run yet, or that was skipped, is none.
  for (const state of ["queued", "skipped"])
    assert.equal(ui.draftCompared({steps: [chosen("compare_behavior", 1, {state})]}), false, state);
  assert.deepEqual([ui.draftCompared(null), ui.draftCompared({})], [false, false]);
  assert.deepEqual(ui.draftSentence(draftRepairs(), repairCatalog), {state: "active", since: null,
    text: "The draft job is comparing and repairing its first implementation: Run the author · repair", sub: "until the main job seals its contract"});
  assert.equal(ui.draftSentence(draftRepairs({focus: null}), repairCatalog).text, "The draft job is comparing and repairing its first implementation");
  // Once the main job has sealed, its import waits for the draft job: the step that runs is the last one.
  const sealed = draftRepairs();
  sealed.flow.steps.push(mainline("seal_contract", {n: 2}), mainline("import_draft", {n: 3, state: "active", status: "running"}));
  assert.equal(ui.draftSentence(sealed, repairCatalog).sub, "the main job has sealed its contract and waits for the draft job to end");
  // A draft job that still writes says what it said, whether or not the main job has sealed.
  const writing = pair();
  writing.flow.steps.push(mainline("seal_contract", {n: 2}));
  assert.equal(ui.draftSentence(writing, pairCatalog).sub, "1 of 3 authors writing · layer 1 of 2");
  ui.setLocale("zh-CN");
  try {
    assert.deepEqual([ui.draftSentence(draftRepairs(), repairCatalog).text, ui.draftSentence(draftRepairs(), repairCatalog).sub],
      ["草稿作业正在对比并修复它的第一版实现：Run the author · 修复", "到主作业封存契约为止"]);
    assert.equal(ui.draftSentence(sealed, repairCatalog).sub, "主作业已封存契约，正在等草稿作业结束");
  } finally { ui.setLocale("en"); }
});

test("each time the draft job went back is a row of its own that says why, and what it used is a row of the progress", () => {
  /* Before, every row of the draft job read "Draft job ∥ at the same time", and the progress had the main job's
     rounds and tokens alone: a draft job's rounds and repairs, which it holds in parallel mode, were counted nowhere. */
  const page = fakePage();
  ui.mount(page.win).render(draftRepairs(), repairCatalog);
  const rows = classed(page, page.elements.flow, "fdraft");
  assert.equal(rows.length, 2);
  assert.match(page.text(rows[0]), /^Draft jobmainlineCreate the workspaceSeal the contractR1Run a parallel group · split · 2 authorsR1 · mainlineCompare with the original$/);
  assert.match(page.text(rows[1]), /^Draft job↩ repairR2Run the author · repair$/);
  assert.match(rows[0].children[0].title, /then compares and repairs it until the main job seals \(parallel mode\)/);
  // A draft job that ends after a comparison hands over what it holds: its last row says so.
  const handed = draftRepairs({status: "draft_ready", focus: null});
  handed.draft.steps[4] = chosen("run_agent", 2, {detail: {role: "repair"}});
  handed.draft.steps.push(chosen("compare_behavior", 2, {outcome: "regressed", tone: "bad"}), mainline("finish_draft"));
  handed.draft.visits[3].state = "done";
  handed.draft.visits.push({stage: "verify", lap: 1, steps: [5], state: "done", host: false}, {stage: "rewrite", lap: 2, steps: [6], state: "done", host: false});
  const ended = fakePage();
  ui.mount(ended.win).render(handed, repairCatalog);
  assert.deepEqual(classed(ended, ended.elements.flow, "fdraft").map(row => ended.text(row.children[0])),
    ["Draft job", "Draft job↩ repair", "Draft job↩ hand-over"]);  // the first row has the rail, and no word, for "at the same time"
  // A draft job that only wrote keeps the title it had.
  const plain = fakePage();
  ui.mount(plain.win).render(pair(), pairCatalog);
  assert.equal(classed(plain, plain.elements.flow, "fdraft")[0].children[0].title, "Writes the first implementation while the main job freezes the contract");
  // The progress: a row of the draft job's own, after the run's own rows.
  const row = ui.budgets(draftRepairs().flow, 0, draftRepairs().draft).find(item => item.label === "Draft job");
  assert.deepEqual(row, {label: "Draft job", value: "2 rounds · 2 author calls · 68,162,071 author tokens · 1,079,724 controller tokens", ratio: null});
  assert.deepEqual(ui.budgets(draftRepairs().flow, 0, {used: {rounds: null, author_calls: 1, author_tokens: null, controller_tokens: null}})
    .filter(item => item.label === "Draft job").map(item => item.value), ["1 author call"]);
  // None for a single job, and for a draft job that has used nothing yet or whose page data says nothing of it.
  for (const draft of [undefined, {}, {used: {rounds: 0, author_calls: 0, author_tokens: null, controller_tokens: null}}])
    assert.equal(ui.budgets(draftRepairs().flow, 0, draft).some(item => item.label === "Draft job"), false);
  ui.setLocale("zh-CN");
  try {
    assert.equal(ui.budgets(draftRepairs().flow, 0, draftRepairs().draft).find(item => item.label === "草稿作业").value,
      "2 轮 · 2 次 author 调用 · author 用了 68,162,071 token · controller 用了 1,079,724 token");
    const chinese = fakePage();
    chinese.win.document.documentElement.lang = "zh-CN";
    ui.mount(chinese.win).render(handed, repairCatalog);
    assert.deepEqual(classed(chinese, chinese.elements.flow, "fdraft").map(row => chinese.text(row.children[0])),
      ["草稿作业", "草稿作业↩ 修复", "草稿作业↩ 交出草稿"]);
  } finally { ui.setLocale("en"); }
});

test("a draft job that compares and repairs stands in the columns 04 and 05 of the six its main job has", () => {
  /* The draft job's rows are drawn in the main job's columns, and a cell is found by its stage's id: nothing counts
     the columns or knows a stage by its number. So with the six stages a run has, what a draft job writes and
     repairs stands under Rewrite (04) and what it compares under Verify & repair (05). */
  const page = fakePage();
  ui.mount(page.win).render(draftRepairs(), repairCatalog);
  const flow = page.elements.flow;
  assert.equal(flow.style["--cols"], "6");
  assert.deepEqual(classed(page, flow, "fstage").map(node => node.attrs["aria-label"].split(":")[0]),
    ["01 Discover", "02 Select scope", "03 Freeze contract", "04 Rewrite", "05 Verify & repair", "06 Deliver"]);
  const rows = classed(page, flow, "flap");
  // The two jobs' rows are one band (fpair): they work at the same time.
  assert.deepEqual(rows.map(row => row.className), ["frow flap fpair", "frow flap fdraft fpair", "frow flap fdraft fpair"]);
  // Under the first lap: it sealed (03), a group wrote every scope (04), the mainline compared (05); then it went back to repair (04).
  assert.deepEqual(rows.map(filled), [[3], [3, 4, 5], [4]]);
  assert.deepEqual(rows.map(row => row.children.length), [7, 7, 7], "the gutter and six cells in every row");
  assert.match(page.text(rows[1].children[4]), /Run a parallel group · split · 2 authors$/);
  assert.match(page.text(rows[1].children[5]), /Compare with the original$/);
  assert.match(page.text(rows[2].children[4]), /Run the author · repair$/);
});

test("the page draws the draft job as a row under the first lap and a group's authors one under the other", () => {
  const page = fakePage(), opened = [];
  const mounted = ui.mount(page.win, {onStep: step => opened.push(step.tool)});
  mounted.render(pair(), pairCatalog);
  const flow = page.elements.flow, rows = classed(page, flow, "flap");
  assert.deepEqual(rows.map(row => row.className), ["frow flap fpair", "frow flap fdraft fpair"]);
  // The run's own row says which of the two jobs it is, as the draft job's does.
  assert.match(page.text(rows[0]), /^Lap 1Main jobmainlineCreate the workspaceCapture the original baseline$/);
  assert.match(page.text(rows[1]), /^Draft jobmainlineCreate the workspaceSeal the contractmainlineRun a parallel group · split · 3 authorsscope-1scope-2request 3$/);
  // The draft job's cells stand in the columns of the stages they belong to: freeze (third), rewrite (fourth).
  assert.deepEqual([filled(rows[0]), filled(rows[1])], [[3], [3, 4]]);
  const group = classed(page, rows[1], "chip2").find(node => /\bgroup\b/.test(node.className));
  assert.match(group.className, /\bs-active\b.*\bgroup\b.*\bfocus\b/);
  assert.deepEqual(classed(page, group, "chip2-author").map(node => node.children[0].className),
    ["fdot s-done t-good", "fdot s-active t-neutral", "fdot s-queued t-neutral"]);
  assert.match(page.text(page.elements.now), /The verifier is working: Capture the original baseline.*the mainline's stepDraft jobThe draft job is writing the first implementation: Run a parallel group · split · 3 authors1 of 3 authors writing · layer 1 of 2/);
  // A draft job that is not writing works beside nothing: its line says what it says, and no more.
  const ready = fakePage();
  ui.mount(ready.win).render(pair({status: "draft_ready", focus: null}), pairCatalog);
  assert.match(ready.text(ready.elements.now), /Draft jobThe draft job's first implementation is readyThe main job imports it once its contract is sealed$/);
  // The legend says what standing one under the other means only where the flow has it.
  assert.equal(page.elements["legend-together"].hidden, false);
  // A click on a step of the draft job marks that step alone, not the main job's step of the same number.
  classed(page, rows[1], "chip2")[0].listeners.click();
  assert.deepEqual(opened, ["create_workspace"]);
  const picked = classed(page, page.elements.flow, "chip2").filter(node => /\bpicked\b/.test(node.className));
  assert.equal(picked.length, 1);
  assert.equal(classed(page, classed(page, page.elements.flow, "fdraft")[0], "picked").length, 1);
  // A single job has neither the row nor the line, and its legend says nothing about it.
  const single = fakePage();
  ui.mount(single.win).render(view({flow: pair().flow}), pairCatalog);
  assert.equal(classed(single, single.elements.flow, "fdraft").length, 0);
  assert.doesNotMatch(single.text(single.elements.now), /Draft job/);
  assert.equal(single.elements["legend-together"].hidden, true);
  ui.setLocale("zh-CN");
  try {
    const chinese = fakePage();
    chinese.win.document.documentElement.lang = "zh-CN";
    ui.mount(chinese.win).render(pair(), pairCatalog);
    assert.match(chinese.text(chinese.elements.flow), /草稿作业主线/);
    assert.match(chinese.text(chinese.elements.now), /草稿作业正在写第一版实现：.*3 个 author 中 1 个正在写 · 第 1 层/);
  } finally { ui.setLocale("en"); }
});

test("the line under the sentence says how far the running step has come", () => {
  /* Before, it said who chose the step and nothing of its progress: the layer an implementation call writes and
     how far a long freeze step had come were in the stage's detail only. */
  const writing = pair().flow;
  writing.steps.push({...groupStep(WRITING, {n: 2, visit: 1})});
  writing.focus = {state: "active", actor: "author", stage: "rewrite", what: "run_parallel_agents", step: 2, by: "policy"};
  assert.equal(ui.sentence(view(), writing, pairCatalog).sub, "the mainline's step · layer 1 of 2");
  // A long freeze step reports of itself (job.step_progress): the page's words for it, only while that step is the one that runs.
  const freezing = pair().flow, far = shown => "Capturing the baseline: knockouts, 3 of 12 leaves.";
  const job = progress => view({job: {...view().job, step_progress: progress}});
  assert.equal(ui.sentence(job({tool: "capture_baseline"}), freezing, pairCatalog, null, far).sub,
    "the mainline's step · Capturing the baseline: knockouts, 3 of 12 leaves.");
  assert.equal(ui.sentence(job({tool: "design_leaf_tests"}), freezing, pairCatalog, null, far).sub, "the mainline's step");
  assert.equal(ui.sentence(job(undefined), freezing, pairCatalog, null, far).sub, "the mainline's step");
  assert.equal(ui.sentence(job({tool: "capture_baseline"}), freezing, pairCatalog).sub, "the mainline's step", "a page without those words says none");
});
