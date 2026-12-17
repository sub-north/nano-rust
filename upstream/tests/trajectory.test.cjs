// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The trajectory page (trajectory.js): what nanolize.trajectory recorded of a run (tested in
   test_trajectory.py), drawn as numbers, a timeline, the steps round by round, the candidates and
   the model sessions. The script names no stage, actor or tool of its own: a trajectory's catalog
   names them. These tests hold its pure functions: where a time stands on the line (and how idle
   hours are folded), which bars share a row, how the steps become blocks, what one line says of a
   call, what a filter shows, the numbers at the top, and that every word has its Chinese; and the
   run at a moment: what ran then, the function graph as it stood then (which the run page's graph
   panel draws on this page), who worked on which capability, where the moment steps to, and a
   record of the job as one line. */
const assert = require("node:assert/strict"), {test} = require("node:test"), fs = require("node:fs"), path = require("node:path");
const ui = require("../src/nanolize/assets/trajectory.js");
const source = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/trajectory.js"), "utf8");
const style = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/trajectory.css"), "utf8");

const at = (minute, second = 0) => Date.parse("2026-11-17T13:00:00+00:00") + (minute * 60 + second) * 1000;
const iso = (minute, second = 0) => new Date(at(minute, second)).toISOString().replace(".000Z", "+00:00");
const catalog = {
  stages: [["discover", "Discover"], ["scope", "Select scope"], ["freeze", "Freeze contract"], ["rewrite", "Rewrite"], ["verify", "Verify & repair"], ["deliver", "Deliver"]]
    .map(([id, title]) => ({id, title, does: ""})),
  tools: {run_agent: {title: "Author call", stage: "rewrite", actor: "author"}, compare_behavior: {title: "Compare with the original", stage: "verify", actor: "verifier"},
    save_candidate: {title: "Save the candidate", stage: "rewrite", actor: "worker"}, deliver: {title: "Deliver", stage: "deliver", actor: "worker"}},
  host_steps: {env: "Test environment"}};
const call = (id, tool, minute, seconds, extra = {}) => ({kind: "call", id, n: 1, tool, stage: catalog.tools[tool] ? catalog.tools[tool].stage : null,
  actor: catalog.tools[tool] ? catalog.tools[tool].actor : "worker", by: "controller", round: 1, index: 0, started_at: iso(minute), seconds,
  status: "ok", outcome: "done", tone: "good", detail: {}, records: {}, artifacts: [], ...extra});
const round = (number, minute, extra = {}) => ({kind: "round", id: "round-" + number, round: number, started_at: iso(minute), seconds: 30, ended_at: iso(minute, 30),
  outcome: "applied", calls: [{tool: "run_agent"}], reason: "Because the comparison regressed.", ...extra});

test("formats: counts, durations, clocks and money read at a glance", () => {
  ui.setLanguage("en");
  assert.deepEqual([ui.count(1234567), ui.count(null), ui.compact(999), ui.compact(41234567), ui.compact(484000), ui.compact(12345)],
    ["1,234,567", "–", "999", "41.2M", "484K", "12.3K"]);
  assert.deepEqual([0.02, 0.4, 6, 96, 587, 2040, 13440].map(ui.duration), ["0 s", "0.4 s", "6 s", "96 s", "9.8 min", "34 min", "3 h 44 min"]);
  assert.deepEqual([4.2, 45, 96, 2040, 23280, null].map(ui.brief), ["4.2s", "45s", "1.6m", "34m", "6h 28m", "–"]);
  assert.deepEqual([ui.clock(iso(4, 28)), ui.clock(iso(4, 28), false), ui.day(iso(4)), ui.clock("no time")], ["13:04:28", "13:04", "2026-11-17", "–"]);
  assert.deepEqual([ui.money(172.076), ui.money(0.59), ui.money(null), ui.percent(49.37), ui.percent(50, 0)], ["$172.08", "$0.59", "–", "49.4%", "50%"]);
  assert.equal(ui.words("completed_with_gaps"), "completed with gaps");
  assert.ok(ui.textWidth("冻结契约") > ui.textWidth("abcd"));  // a Han character takes twice a Latin one
  ui.setLanguage("zh-CN");
  assert.equal(ui.duration(13440), "3 小时 44 分钟");
  ui.setLanguage("en");
});

test("the time scale puts times on the line in order and folds a long idle stretch", () => {
  const spans = [[at(0), at(10)], [at(10), at(30)], [at(420), at(430)]];  // forty minutes of work, six and a half idle hours between
  const folded = ui.timeScale(spans, 1000, {});
  assert.equal(Math.round(folded.width), 1000);
  assert.equal(folded.folds.length, 1);
  assert.deepEqual([folded.folds[0].from, folded.folds[0].to], [at(30), at(420)]);
  const xs = [at(0), at(5), at(10), at(30), at(200), at(420), at(430)].map(folded.x);
  assert.deepEqual(xs, xs.slice().sort((a, b) => a - b));  // never backwards
  assert.equal(xs[0], 0);
  assert.ok(Math.abs(xs[6] - 1000) < 1e-6);
  assert.ok(Math.abs((xs[5] - xs[3]) - folded.folds[0].width) < 1e-6);  // the idle hours take the fold's width, whatever they last
  assert.ok(xs[2] - xs[0] > 200);  // ten minutes of work keep their share of the line
  const plain = ui.timeScale(spans, 1000, {compress: false});
  assert.equal(plain.folds.length, 0);
  assert.ok(plain.x(at(30)) < 80);  // unfolded, the work is a sliver at each end
  assert.equal(ui.timeScale([], 1000, {}), null);
  assert.equal(ui.timeScale([[at(3), at(3)]], 600, {}).x(at(3)), 0);  // one moment still has a place
  // A pause shorter than ten minutes is no fold, and ticks stand apart at whole steps of time.
  const short = ui.timeScale([[at(0), at(10)], [at(18), at(60)]], 1000, {});
  assert.equal(short.folds.length, 0);
  assert.ok(short.ticks.length >= 4);
  for (let index = 1; index < short.ticks.length; index++) assert.ok(short.ticks[index].x - short.ticks[index - 1].x >= 58);
  assert.ok(short.ticks.every((tick) => /^\d\d:\d\d$/.test(tick.label)));
});

test("bars that ran one after the other share a row; bars that ran at once take further rows", () => {
  const after = [{t0: at(0), t1: at(5)}, {t0: at(5), t1: at(6)}, {t0: at(6), t1: at(6)}, {t0: at(6), t1: at(9)}];
  assert.equal(ui.pack(after), 1);
  assert.deepEqual(after.map((bar) => bar.row), [0, 0, 0, 0]);
  const together = [{t0: at(0), t1: at(5)}, {t0: at(0), t1: at(4)}, {t0: at(1), t1: at(2)}, {t0: at(4, 30), t1: at(8)}];
  assert.equal(ui.pack(together), 3);
  assert.deepEqual(together.map((bar) => bar.row), [1, 0, 2, 0]);  // the shorter of two that began together stands first
  const many = Array.from({length: 30}, () => ({t0: at(0), t1: at(5)}));
  assert.equal(ui.pack(many, 6), 6);  // no lane grows without end
  assert.equal(ui.pack([]), 1);
});

test("the steps become blocks: a round with its calls, the calls no round chose, and the markers between", () => {
  const steps = [{kind: "session", id: "session-1", reason: "start", at: iso(0)},
    call("op-2", "save_candidate", 1, 2, {by: "policy", round: null}), call("op-3", "save_candidate", 2, 2, {by: "policy", round: null}),
    round(1, 3), call("op-5", "run_agent", 4, 600), call("op-6", "compare_behavior", 15, 40, {index: 1}),
    call("op-7", "deliver", 16, 1, {follow: 1, by: "controller"}),
    {kind: "session", id: "session-2", reason: "resume", at: iso(20)},
    call("op-9", "save_candidate", 21, 1, {index: 2}),  // a call of round 1 that ran after the resume
    {kind: "owner", id: "op-10", name: "authorize", at: iso(22)},
    call("op-11", "deliver", 23, 1, {by: "owner", round: null}), call("op-12", "deliver", 24, 1, {round: 7})];  // a round whose decision line is missing
  const blocks = ui.blocks(steps);
  assert.deepEqual(blocks.map((block) => block.kind), ["marker", "plain", "round", "marker", "marker", "plain", "round"]);
  assert.deepEqual(blocks[1].calls.map((step) => step.id), ["op-2", "op-3"]);
  assert.deepEqual([blocks[2].number, blocks[2].round.id, blocks[2].calls.map((step) => step.id)], [1, "round-1", ["op-5", "op-6", "op-7", "op-9"]]);
  assert.deepEqual([blocks[5].by, blocks[5].calls.length], ["owner", 1]);
  assert.deepEqual([blocks[6].number, blocks[6].round, blocks[6].calls.length], [7, null, 1]);
  assert.deepEqual(ui.blocks([]), []);
});

test("one line says what a call was about and what came of it", () => {
  ui.setLanguage("en");
  const compared = call("op-9", "compare_behavior", 5, 40, {tone: "bad", outcome: "regressed", detail: {scope: "full", failed_checks_total: 6},
    records: {"verification-7": {kind: "verification", scope: "full", checks: {passed: 30, total: 36}, size: {total_tokens: 32040, retained_percent: 48.26}}}});
  assert.equal(ui.callLine(compared), "full comparison · 30 of 36 checks passed · 32,040 tokens (48.3% of the original)");
  assert.equal(ui.callLine(call("op-1", "compare_behavior", 5, 4, {detail: {scope: "targeted", failed_checks_total: 2, check_names: 6}})),
    "screen · 2 checks failed · 6 checks named");
  const author = call("op-7", "run_agent", 5, 600, {detail: {role: "implement", scope: "scope-1", mode: "initial"},
    records: {"agent-2": {kind: "agent", changes: {added: 43, modified: 0, removed: 0}}}});
  assert.equal(ui.callLine(author), "implement · scope-1 · initial · +43 ~0 −0 files");
  assert.equal(ui.callLine(call("op-8", "save_candidate", 6, 1, {made: "candidate-3"})), "made candidate-3");
  assert.equal(ui.callLine(call("op-8", "save_candidate", 6, 1, {tone: "bad", outcome: "rejected", detail: {reason: "reproduces_original"}})), "reproduces original");
  assert.equal(ui.callLine(call("op-9", "deliver", 7, 1, {detail: {require: "best_reachable"}, when: {call: 3, outcome: ["checks_passed", "passed"]}})),
    "requires best reachable · if call 3 ended checks_passed / passed");
  assert.equal(ui.callLine(call("op-9", "run_parallel_agents", 7, 1, {detail: {group: "split", requests: 4, role: "repair"}, made: "candidate-7",
    records: {"agent-4": {kind: "agent", changes: {added: 1, modified: 2}}, "agent-5": {kind: "agent", changes: {modified: 3, removed: 1}}, "candidate-7": {kind: "candidate"}}})),
    "repair · split · 4 requests · +1 ~5 −1 files · made candidate-7");  // a group's authors, added up
  assert.equal(ui.callLine(call("op-2", "seal_contract", 1, 1)), "");
});

test("a filter and a search choose the calls that are shown", () => {
  const author = call("op-7", "run_agent", 5, 600, {params: {instructions: "Keep a stored zero as it is."}, detail: {role: "repair"}});
  const failed = call("op-9", "compare_behavior", 16, 40, {tone: "bad", outcome: "regressed", records: {"verification-7": {kind: "verification", not_passed: [{name: "contract-cli-help"}]}}});
  const blocked = call("op-10", "deliver", 17, 1, {tone: "warn", status: "blocked", outcome: "blocked"});
  const shown = (filter, query) => [author, failed, blocked].filter((step) => ui.matches(step, filter, query)).map((step) => step.id);
  assert.deepEqual(shown("all", ""), ["op-7", "op-9", "op-10"]);
  assert.deepEqual(shown("problems", ""), ["op-9", "op-10"]);
  assert.deepEqual(shown("authors", ""), ["op-7"]);
  assert.deepEqual(shown("comparisons", ""), ["op-9"]);
  assert.deepEqual(shown("all", "stored ZERO"), ["op-7"]);  // every word, in any case, anywhere in what the call holds
  assert.deepEqual(shown("all", "cli-help"), ["op-9"]);
  assert.deepEqual(shown("problems", "blocked"), ["op-10"]);
  assert.deepEqual(shown("all", "nothing-like-this"), []);
});

test("the lanes of the timeline: the host agent, the owner and the worker, the rounds, the calls, and each role's sessions", () => {
  ui.setLanguage("en");
  const parts = {job: {created_at: iso(4)}, steps: [{kind: "session", id: "session-1", reason: "start", at: iso(4)},
    round(1, 5), call("op-5", "run_agent", 6, 600), call("op-6", "compare_behavior", 17, 40, {tone: "bad", outcome: "regressed"}),
    call("op-7", "deliver", 18, null, {status: "not_triggered", started_at: null}), {kind: "owner", id: "op-8", name: "authorize", at: iso(19)}],
    owner: {questions: [{question: "Must zero stay?", answer: "Yes.", asked_at: iso(18), answered_at: iso(18, 30)}]},
    sessions: [{id: "s1", role: "controller", started_at: iso(5), ended_at: iso(5, 30), seconds: 30, exit_code: 0},
      {id: "s2", role: "author", started_at: iso(6), ended_at: iso(16), seconds: 598, exit_code: 0, tokens: {output: 195759}, cost_usd: 17.03, step: "op-5"},
      {id: "s3", role: "test_designer", ended_at: iso(5, 20), seconds: 20, exit_code: 1, step: "op-4"}]};
  const run = {created_at: iso(0), stages: {discover: {status: "done", updated_at: iso(3), summary: "Mapped."}, scope: {status: "done", updated_at: iso(4)}}};
  const lanes = ui.lanes(parts, run, catalog);
  assert.deepEqual(lanes.map((lane) => [lane.id, lane.bars.length, lane.marks.length]),
    [["host", 2, 0], ["owner", 0, 4], ["controller", 1, 0], ["tools", 2, 0], ["role-author", 1, 0], ["role-test_designer", 1, 0]]);
  const [host, owner, controller, tools, authors, designers] = lanes;
  assert.deepEqual(host.bars.map((bar) => [bar.title, bar.t0, bar.t1, bar.tone]), [["Discover", at(0), at(3), "good"], ["Select scope", at(3), at(4), "good"]]);
  // A run that was never submitted shows its selection as the host agent last reported it; a submitted one has chosen.
  const open = {...run, stages: {...run.stages, scope: {status: "active", updated_at: iso(4)}}};
  assert.equal(ui.lanes({steps: [], sessions: []}, open, catalog)[0].bars[1].tone, "run");
  assert.equal(ui.lanes({job: {job_id: "a", created_at: iso(4)}, steps: [], sessions: []}, open, catalog)[0].bars[1].tone, "good");
  assert.deepEqual(owner.marks.map((mark) => [mark.title, mark.tone]),
    [["Worker started", "neutral"], ["Owner: authorize", "run"], ["The controller asked the owner", "warn"], ["The owner answered", "good"]]);
  assert.deepEqual([controller.bars[0].title, controller.bars[0].step], ["Round 1", "round-1"]);
  assert.deepEqual(tools.bars.map((bar) => [bar.title, bar.tone, bar.step, bar.t1 - bar.t0]),
    [["Author call", "good", "op-5", 600000], ["Compare with the original", "bad", "op-6", 40000]]);  // a call that never ran has no bar
  assert.deepEqual([authors.title, authors.bars[0].step, authors.bars[0].lines[1]], ["Author", "op-5", "196K output · $17.03"]);
  assert.deepEqual([designers.bars[0].tone, designers.bars[0].t0, designers.bars[0].t1], ["bad", at(5, 20), at(5, 20)]);  // only its end is known
  assert.deepEqual(ui.lanes({steps: [], sessions: []}, null, catalog), []);
});

test("the numbers at the top are the trajectory's sums", () => {
  ui.setLanguage("en");
  const parts = {job: {strategy: "controller"}, comparisons: [{scope: "full", checks: {passed: 30, total: 36}}, {scope: "targeted", checks: {passed: 4, total: 6}},
    {scope: "full", checks: {passed: 36, total: 36}}],
    totals: {wall_seconds: 13462, active_seconds: 13000, rounds: {recorded: 11, seconds: 1182}, calls: {recorded: 37, by_status: {ok: 28, not_triggered: 8, blocked: 1}},
      sessions: {recorded: 78, seconds: 19554, tokens: 56112086, cost_usd: 172.08, cost_complete: false, by_role: {author: {output_tokens: 1034028}, controller: {output_tokens: 108383}}},
      candidates: 15, comparisons: {recorded: 8, full: 5}, size: {retained_percent: 49.4, total_tokens: 32779, target_tokens: 33195}}};
  assert.deepEqual(ui.tiles(parts).map((tile) => [tile.label, tile.value, tile.note]), [
    ["Run time", "3h 44m", "3 h 37 min active"], ["Controller rounds", "11", "20 min deciding"], ["Tool calls", "37", "9 did not end ok"],
    ["Model sessions", "78", "5 h 26 min of model time"], ["Tokens", "56.1M", "1.1M output"], ["Cost", "$172.08", "a lower bound"],
    ["Candidates", "15", "8 comparisons"], ["Checks passed", "36 / 36", "in the last full comparison"], ["Size", "49.4%", "32.8K tokens, target 33.2K"]]);
  // The last full comparison's record was too large to read (trajectory._unread_comparison): the tile says so and
  // shows no earlier comparison's count.
  const unread = {...parts, comparisons: [...parts.comparisons, {scope: "full", status: "checks_passed", unreadable: {reason: "too_large", bytes: 301234567}}]};
  assert.deepEqual(ui.tiles(unread).map((tile) => [tile.label, tile.value, tile.note])[7], ["Checks passed", "–", "record too large (301,234,567 bytes)"]);
  ui.setLanguage("zh-CN");
  assert.equal(ui.tiles(unread)[7].note, "记录过大（301,234,567 字节）");
  ui.setLanguage("en");
  assert.equal(ui.lastFull(parts).checks.passed, 36);
  // A fixed job has no rounds, and a job that reported no cost shows none.
  const fixed = ui.tiles({job: {strategy: "fixed"}, totals: {calls: {recorded: 18, by_status: {ok: 18}}, sessions: {recorded: 2, seconds: 5}}});
  assert.deepEqual(fixed.map((tile) => tile.label), ["Run time", "Tool calls", "Model sessions", "Candidates"]);
  assert.equal(fixed[1].note, "all ended ok");
  assert.deepEqual(["succeeded", "completed_with_gaps", "blocked", "failed", "running", undefined].map(ui.statusTone), ["good", "warn", "warn", "bad", "run", "neutral"]);
  assert.deepEqual([{exit_code: 0}, {exit_code: 124}, {status: "reported"}, {}].map(ui.sessionTone), ["good", "bad", "good", "neutral"]);
});

// A job that planned at minute 2, captured its baseline at 4, designed tests until 9, sealed at 10, wrote two
// candidates and compared each: the first regressed (results at 21), the second passed (results at 31).
const moving = () => {
  const steps = [
    call("op-1", "create_workspace", 1, 60), call("op-2", "capture_baseline", 2, 120), call("op-3", "design_leaf_tests", 5, 240),
    call("op-4", "seal_contract", 9, 60), round(1, 10, {seconds: 30}),
    call("op-5", "run_agent", 11, 480, {detail: {role: "implement"}}), call("op-6", "compare_behavior", 19, 120),
    round(2, 21, {seconds: 30}), call("op-7", "run_agent", 22, 420, {detail: {role: "repair"}}), call("op-8", "compare_behavior", 29, 120),
    call("op-9", "deliver", 31, 60)].map((step) => ({...step, ended_at: step.ended_at || iso(0, Date.parse(step.started_at) / 1000 - at(0) / 1000 + step.seconds)}));
  const session = (id, role, step, from, to, extra = {}) => ({id, role, step, started_at: iso(from), ended_at: to === null ? null : iso(to), status: "completed",
    tokens: {total: 1000}, cost_usd: 0.5, ...extra});
  return {
    job: {job_id: "a".repeat(32), status: "completed_with_gaps", phase: "completed", ended_at: iso(32)}, totals: {started_at: iso(1)}, steps,
    visits: [{stage: "freeze", lap: 0, started_at: iso(1)}, {stage: "rewrite", lap: 0, started_at: iso(11)}, {stage: "verify", lap: 0, started_at: iso(19)},
      {stage: "rewrite", lap: 1, started_at: iso(22)}, {stage: "verify", lap: 1, started_at: iso(29)}, {stage: "deliver", lap: 0, started_at: iso(31)}],
    sessions: [
      session("s1", "test_designer", "op-3", 5, 7, {capabilities: ["core"], round: 1}),
      session("s2", "test_designer", "op-3", 5, 8, {capabilities: ["io"], round: 1, status: "failed"}),
      session("s3", "test_designer", "op-3", 8, 9, {capabilities: ["io"], round: 2}),
      session("s4", "controller", "round-1", 10, 10.5), session("s5", "author", "op-5", 11, 19, {capabilities: ["core", "io"]}),
      session("s6", "controller", "round-2", 21, 21.5), session("s7", "author", "op-7", 22, 29, {capabilities: ["io"]})],
    candidates: [{id: "candidate-1", saved_at: iso(19)}, {id: "candidate-2", saved_at: iso(29)}],
    comparisons: [{id: "verification-1", at: iso(19), seconds: 120, status: "regressed", checks: {passed: 1, total: 3}},
      {id: "verification-2", at: iso(29), seconds: 120, status: "checks_passed", checks: {passed: 3, total: 3}}],
    events: [{time: iso(1), phase: "queued", message: "Queued."}, {time: iso(1, 30), phase: "controller", message: "Started."},
      {time: iso(32), phase: "completed", message: "Delivered with gaps."}],
    samples: [{at: iso(19, 30), status: "running", phase: "verifying", step_progress: {tool: "compare_behavior", checks: {total: 3, done: 1}}},
      {at: iso(20, 30), status: "running", phase: "verifying", step_progress: {tool: "compare_behavior", checks: {total: 3, done: 2}}}],
    graph: {
      nodes: [{id: "app", parent: null, label: "App"}, {id: "core", parent: "app", label: "Core"}, {id: "io", parent: "app", label: "IO"}],
      checks: [{name: "core-contract", capabilities: ["core"], baseline: "passed", baseline_status: "passed", baseline_failed_tests: [], designed: false},
        {name: "io-contract", capabilities: ["io"], baseline: "failed", baseline_status: "failed", baseline_failed_tests: ["t::a"], designed: false},
        {name: "io-designed", capabilities: ["io"], baseline: "passed", baseline_status: "passed", baseline_failed_tests: [], designed: true}],
      rounds: [{n: 1, mode: "initial", complete: true, status: "regressed", decision: null, rejected: false, at: iso(21), candidate: "candidate-1",
        checks: {"core-contract": {status: "passed"}, "io-contract": {status: "failed"}}},
        {n: 2, mode: "behavior_repair", complete: true, status: "checks_passed", decision: null, rejected: false, at: iso(31), candidate: "candidate-2",
          checks: {"core-contract": {status: "passed"}, "io-contract": {status: "passed"}}}],
      truncated: false, provisional: false, planned_at: iso(2), baselined_at: iso(4), designed_at: iso(9), scopes: {"scope-1": ["core", "io"]}}};
};

test("the run at a moment: its status and stage, what runs, who works, and what was used by then", () => {
  const run = moving(), seen = (minute, second) => ui.momentAt(run, at(minute, second));
  const brief = (moment) => [moment.status, moment.stage, moment.lap, moment.calls.map((step) => step.id).join(","), moment.sessions.map((item) => item.id).join(","),
    moment.ended, moment.candidate, moment.comparison && moment.comparison.id];
  assert.deepEqual(brief(seen(0, 30)), [null, null, null, "", "", 0, null, null], "before the job there is none");
  assert.deepEqual(brief(seen(1, 10)), ["running", "freeze", 0, "op-1", "", 0, null, null], "a job whose call began after it was queued runs");
  assert.deepEqual(brief(seen(6)), ["running", "freeze", 0, "op-3", "s1,s2", 0, null, null]);
  assert.deepEqual(brief(seen(8, 30)), ["running", "freeze", 0, "op-3", "s3", 2, null, null]);
  assert.deepEqual(brief(seen(15)), ["running", "rewrite", 0, "op-5", "s5", 4, null, null]);
  // A comparison's result is there when the comparison has ended, its candidate when it was saved.
  assert.deepEqual(brief(seen(20)), ["running", "verify", 0, "op-6", "", 5, "candidate-1", null]);
  assert.deepEqual(brief(seen(25)), ["running", "rewrite", 1, "op-7", "s7", 6, "candidate-1", "verification-1"]);
  assert.deepEqual(brief(seen(40)), ["completed_with_gaps", "deliver", 0, "", "", 7, "candidate-2", "verification-2"], "after its end, the status it ended with");
  // Between two calls the controller chooses: the round that runs then.
  assert.deepEqual(seen(10, 10).rounds.map((step) => step.id), ["round-1"]);
  assert.deepEqual([seen(10, 10).calls.length, seen(25).rounds.length], [0, 0]);
  // What the sessions that ended by then used, and the last event by then.
  assert.deepEqual([seen(25).tokens, seen(25).cost, seen(25).event.message], [6000, 3, "Started."]);
  // How far a long step was: the newest sample by then, while the call it speaks of still runs.
  assert.equal(seen(19, 10).progress, null, "no sample yet");
  assert.deepEqual(seen(19, 45).progress.checks, {total: 3, done: 1});
  assert.deepEqual(seen(20, 45).progress.checks, {total: 3, done: 2});
  assert.equal(seen(25).progress, null, "another call runs: the sample is past");
  // A job that paused is paused until a call begins again; one that never ended runs on.
  const paused = {...run, job: {...run.job, ended_at: null, status: "paused"}, events: [...run.events.slice(0, 2), {time: iso(21, 40), phase: "paused", message: "Asked its owner."}]};
  assert.deepEqual([ui.momentAt(paused, at(21, 50)).status, ui.momentAt(paused, at(23)).status, ui.momentAt(paused, at(50)).status], ["paused", "running", "running"]);
  assert.deepEqual(ui.momentAt({job: {}, steps: []}, at(5)).status, null);
  // A call whose condition was not met has the time it was passed over and no end: it never ran (a real run's replay
  // said "check installation is running" for the rest of the job). A call without an end runs only where the record says so.
  const passed = {...run, job: {...run.job, ended_at: iso(60)}, steps: [...run.steps,
    call("op-10", "check_installation", 32, null, {status: "not_triggered", outcome: "not_triggered", ended_at: null}),
    call("op-11", "deliver", 33, null, {status: "running", ended_at: null})]};
  assert.deepEqual(ui.momentAt(passed, at(40)).calls.map((step) => step.id), ["op-11"]);
});

test("the function graph at a moment: none before the plan, the original's results from the baseline, a round's when its comparison ended", () => {
  const run = moving(), seen = (minute, status = "running") => ui.graphAt(run, at(minute), status);
  const brief = (graph) => [graph.available, graph.stage, (graph.checks || []).map((check) => check.name + "=" + check.baseline).join(","),
    (graph.rounds || []).map((item) => item.n + ":" + item.status + ":" + Object.keys(item.checks).length).join(",")];
  assert.deepEqual(brief(seen(1)), [false, undefined, "", ""], "no plan yet");
  assert.deepEqual(seen(1), {schema_version: 1, available: false, version: "none"});
  // The plan without results, then the original's; the designed check joins when the design ended.
  assert.deepEqual(brief(seen(3)), [true, "freeze", "core-contract=null,io-contract=null", ""]);
  assert.deepEqual(seen(3).checks[1].baseline_failed_tests, []);
  assert.deepEqual(brief(seen(5)), [true, "freeze", "core-contract=passed,io-contract=failed", ""]);
  assert.deepEqual(seen(5).checks[1].baseline_failed_tests, ["t::a"]);
  assert.deepEqual(brief(seen(9, "running")), [true, "freeze", "core-contract=passed,io-contract=failed,io-designed=passed", ""]);
  // Sealed: the first round is at work and has no result; the graph still shows what was assigned.
  assert.deepEqual(brief(seen(15)), [true, "freeze", "core-contract=passed,io-contract=failed,io-designed=passed", "1:null:0"]);
  assert.deepEqual([seen(15).rounds[0].complete, seen(15).job.attempt], [false, 1]);
  // Its results came: the graph shows results by round, and the next round is at work.
  assert.deepEqual(brief(seen(25)), [true, "verify", "core-contract=passed,io-contract=failed,io-designed=passed", "1:regressed:2,2:null:0"]);
  assert.deepEqual(brief(seen(31, "running")), [true, "verify", "core-contract=passed,io-contract=failed,io-designed=passed", "1:regressed:2,2:checks_passed:2"]);
  assert.deepEqual(seen(40, "completed_with_gaps").job, {status: "completed_with_gaps", phase: "completed", attempt: 2});
  // A job that stopped has no round at work, and a round is never invented past the ones recorded.
  assert.equal(brief(seen(15, "paused"))[3], "");
  assert.equal(brief(seen(40, "running"))[3], "1:regressed:2,2:checks_passed:2");
  // Each state has its own version, so the panel draws again when the moment crosses one, and only then.
  const versions = [1, 3, 5, 9, 15, 25, 31].map((minute) => seen(minute).version);
  assert.equal(new Set(versions).size, versions.length);
  assert.equal(seen(26).version, seen(25).version);
  assert.notEqual(seen(40, "completed_with_gaps").version, seen(40, "running").version);
  // The graph recorded is not changed, and a trajectory without one has none at any moment.
  assert.equal(run.graph.checks[1].baseline, "failed");
  assert.deepEqual(run.graph.rounds.map((item) => Object.keys(item.checks).length), [2, 2]);
  assert.equal(ui.graphAt({job: {}, steps: []}, at(40), "running").available, false);
  assert.equal(ui.graphAt({...run, graph: {...run.graph, nodes: []}}, at(40), "running").available, false);
  // With the time of the seal the graph shows results by round from then on, as the run page does: before any
  // round has its results the first one is at work.
  const sealed = {...run, graph: {...run.graph, sealed_at: iso(10)}}, later = (minute, status = "running") => ui.graphAt(sealed, at(minute), status);
  assert.deepEqual([later(9, "running").stage, later(15).stage, later(15).rounds.map((item) => item.n + ":" + item.complete)], ["freeze", "verify", ["1:false"]]);
  // The designed checks' results on the original come with the baseline captured again after the design.
  const again = {...run, graph: {...run.graph, rebaselined_at: iso(9, 40)}};
  const designed = (minute, second = 0) => ui.graphAt(again, at(minute, second), "running").checks.filter((check) => check.designed).map((check) => check.baseline);
  assert.deepEqual([designed(8), designed(9, 20), designed(9, 50), designed(25)], [[], [null], ["passed"], ["passed"]]);
  // Which leaves have no valid test of their own. A run recorded once has its last state, shown from the last
  // capture of the baseline on; a run that was followed has the state of each recording.
  const leaves = (document_, minute, second = 0) => ui.graphAt(document_, at(minute, second), "running").nodes.map((node) => node.id + ":" + (node.leaf_test || "-")).join(" ");
  const once = {...run, graph: {...run.graph, nodes: run.graph.nodes.map((node) => node.id === "io" ? {...node, leaf_test: "missing", leaf_test_problems: ["no_valid_test"]} : node)}};
  assert.deepEqual([leaves(once, 3), leaves(once, 5), leaves(once, 25)], ["app:- core:- io:-", "app:- core:- io:missing", "app:- core:- io:missing"]);
  const onceAgain = {...once, graph: {...once.graph, rebaselined_at: iso(9, 40)}};
  assert.deepEqual([leaves(onceAgain, 5), leaves(onceAgain, 9, 30), leaves(onceAgain, 9, 50)], ["app:- core:- io:-", "app:- core:- io:-", "app:- core:- io:missing"]);
  const followed = {...once, graph: {...once.graph, history: [{at: iso(2, 30), leaf_test: {}}, {at: iso(4, 30), leaf_test: {core: "missing", io: "missing"}}, {at: iso(9, 45), leaf_test: {io: "missing"}}]}};
  assert.deepEqual([leaves(followed, 2), leaves(followed, 3), leaves(followed, 5), leaves(followed, 20)],
    ["app:- core:- io:-", "app:- core:- io:-", "app:- core:missing io:missing", "app:- core:- io:missing"]);
  // The panel draws again when the moment passes to another state of the leaves, and only then.
  assert.equal(ui.graphAt(followed, at(5), "running").version, ui.graphAt(followed, at(8), "running").version);
  assert.notEqual(ui.graphAt(followed, at(3), "running").version, ui.graphAt(followed, at(5), "running").version);
  assert.equal(once.graph.nodes[2].leaf_test, "missing");  // the record is not changed
  // The parts the panel draws a part of a plan by.
  assert.deepEqual([seen(25).truncated, seen(25).provisional, seen(25).nodes.length, seen(25).job_id], [false, false, 3, "a".repeat(32)]);
});

test("who works on which capability at a moment, for the graph's frames", () => {
  ui.setLanguage("en");
  const run = moving(), marks = (minute, which = "main") => Object.fromEntries(ui.marksAt(run, at(minute), which).map(([id, found]) =>
    [id, found.map((mark) => mark.look + "/" + mark.work + "/" + mark.word).join(" + ")]));
  assert.deepEqual(marks(4), {});
  assert.deepEqual(marks(6), {core: "running/design/designing tests", io: "running/design/designing tests"});
  // A session that ended keeps its capability marked while its call runs: done, or not completed.
  assert.deepEqual(marks(7, "main"), {core: "good/design/completed", io: "running/design/designing tests"});
  // The leaf's later session says how it stands: the failed first round is past once the second runs or has ended.
  assert.deepEqual(marks(8, "main").io, "running/design/designing tests");
  assert.deepEqual(marks(8, "main").core, "good/design/completed");
  assert.deepEqual(marks(9, "main"), {}, "the call ended: nothing is at work on the graph");
  assert.deepEqual(marks(15), {core: "running/implement/writing", io: "running/implement/writing"});
  assert.deepEqual(marks(25), {io: "running/repair/repairing"});
  assert.deepEqual(marks(40), {});
  // An author that only reviews, or optimizes, is said to do that.
  const roles = (role) => ui.marksAt({job: {}, steps: [call("op-1", "run_agent", 30, 600, {detail: {role}, ended_at: iso(40)})],
    sessions: [{id: "s", role: "author", step: "op-1", started_at: iso(31), ended_at: iso(39), capabilities: ["core"]}]}, at(35), "main")[0][1][0].word;
  assert.deepEqual(["reviewer", "optimize", "repair", "implement", undefined].map(roles), ["reviewing", "optimizing", "repairing", "writing", "writing"]);
  // The draft job of a pair says whose mark it is.
  assert.deepEqual(marks(15, "draft").core, "running/implement/Draft job · writing");
  // A session whose records name no capability marks none.
  assert.deepEqual(ui.marksAt({job: {}, steps: run.steps, sessions: [{id: "s", role: "author", step: "op-5", started_at: iso(11), ended_at: null}]}, at(15), "main"), []);
});

test("where the moment steps to, and the time a place on the line stands for", () => {
  const run = moving(), all = ui.boundaries(run, {events: [{time: iso(0, 20), stage: "discover"}]});
  assert.equal(all[0], at(0, 20), "the host agent's first event is before the job");
  assert.equal(all[all.length - 1], at(32));
  assert.deepEqual(all, [...new Set(all)].sort((a, b) => a - b));
  for (const minute of [1, 2, 4, 9, 11, 19, 21, 31]) assert.ok(all.includes(at(minute)), "minute " + minute);
  assert.ok(all.includes(at(7)) && all.includes(at(8)) && all.includes(at(10, 30)), "where a session begins or ends");
  assert.deepEqual(ui.boundaries({steps: []}, null), []);
  // A run that still goes ends, for now, where its record was last written, and each sample of a long step is a moment.
  const going = {...run, recorder: {complete: false, recorded_at: iso(45)}, samples: [{at: iso(19, 30)}, {at: iso(40)}]};
  assert.equal(ui.recordEnd(going), at(45));
  assert.equal(ui.recordEnd(run), null);
  assert.equal(ui.recordEnd({recorder: {complete: true, recorded_at: iso(45)}}), null);
  const more = ui.boundaries(going, null);
  assert.equal(more[more.length - 1], at(45));
  assert.ok(more.includes(at(19, 30)) && more.includes(at(40)));
  // What runs when such a record was written is drawn up to it: a call and a session without an end.
  const live = {job: {job_id: "a".repeat(32)}, steps: [call("op-1", "run_agent", 30, null, {status: "running", ended_at: null})],
    sessions: [{id: "s", role: "author", step: "op-1", started_at: iso(31), ended_at: null, seconds: null}]};
  const bars = (until) => Object.fromEntries(ui.lanes(live, null, catalog, until).map((lane) => [lane.id, lane.bars.map((bar) => [bar.t0 - at(0), bar.t1 - at(0)])]));
  assert.deepEqual(bars(at(45)), {tools: [[30 * 60000, 45 * 60000]], "role-author": [[31 * 60000, 45 * 60000]]});
  assert.deepEqual(bars(null), {tools: [[30 * 60000, 30 * 60000]], "role-author": [[31 * 60000, 31 * 60000]]});
  // The time under a place of the line is the one the scale puts there, also where idle hours are folded.
  const spans = [[at(0), at(10)], [at(300), at(320)]];
  for (const options of [{compress: false}, {}]) {
    const scale = ui.timeScale(spans, 900, options);
    for (const time of [at(0), at(4), at(10), at(305), at(320)]) {
      const back = ui.timeAt(scale, scale.x(time));
      assert.ok(Math.abs(back - time) <= 2000, JSON.stringify([options, time - at(0), back - at(0)]));
    }
    assert.ok(ui.timeAt(scale, -50) <= scale.start + 1000 && ui.timeAt(scale, 5000) >= scale.end - 1000);
  }
});

test("a record of the job is one line: each name with its number or state, a list of records apart", () => {
  ui.setLanguage("en");
  assert.equal(ui.facts({status: "ready", checks: {passed: 61, failed: 0}, total: 61}), "status ready · checks (passed 61 · failed 0) · total 61");
  assert.equal(ui.facts({job_timeout: 43200, runner_timeout: 7200.0, max_attempts: null, publish_remote: false}), "job timeout 12 h 0 min · runner timeout 2 h 0 min · publish remote no");
  assert.equal(ui.facts({created_at: "2026-11-23T14:55:12.440991+00:00", name: "tqdm-nanolized", percent: 73.94}), "created at 2026-11-23 14:55:12 · name tqdm-nanolized · percent 73.94");
  assert.equal(ui.facts({missing_ids: ["tk", "gui"], caps: [{gap: "g"}], lost: {}}), "missing ids tk, gui · caps 1 entries · lost (–)");
  assert.equal(ui.facts([{a: 1}]), null, "a list of records is a table, not a line");
  assert.equal(ui.facts(null), "–");
  assert.equal(ui.facts({a: {b: {c: {d: {e: 1}}}}}), "a (b (c (1 entries)))");  // no deeper than the page can show
});

test("every word of the page has its Chinese, and no text is written into the page as markup", () => {
  const said = new Set();
  for (const match of source.matchAll(/\bT\("((?:[^"\\]|\\.)*)"/g)) said.add(JSON.parse('"' + match[1] + '"'));
  const missing = [...said].filter((text) => !Object.prototype.hasOwnProperty.call(ui.ZH, text));
  assert.deepEqual(missing, []);
  // The names a trajectory's catalog brings (stages, tools, the host agent's steps) and the limits it states.
  const python = fs.readFileSync(path.join(__dirname, "../src/nanolize/run_flow.py"), "utf8");
  const titles = python.slice(python.indexOf("TOOL_TITLES = {"), python.indexOf("TOOL_ACTORS = ")).match(/: "([^"]+)"/g).map((item) => item.slice(3, -1));
  assert.ok(titles.length > 40);
  assert.deepEqual(titles.filter((title) => !Object.prototype.hasOwnProperty.call(ui.ZH, title)), []);
  const limits = fs.readFileSync(path.join(__dirname, "../src/nanolize/trajectory.py"), "utf8");
  const stated = limits.slice(limits.indexOf("LIMITATIONS = ("), limits.indexOf(")\n", limits.indexOf("LIMITATIONS = ("))).match(/"([^"]+)"/g).map((item) => item.slice(1, -1));
  assert.equal(stated.length, 6);
  assert.deepEqual(stated.filter((text) => !Object.prototype.hasOwnProperty.call(ui.ZH, text)), []);
  ui.setLanguage("zh-CN");
  assert.equal(ui.T("Round {n}", {n: 4}), "第 4 轮");
  assert.equal(ui.T("Tool calls "), "工具调用");  // a trailing space tells two uses of one English word apart, and is never shown
  ui.setLanguage("fr");
  assert.equal(ui.T("Tool calls "), "Tool calls");
  // Every text of a trajectory is untrusted: the page sets text, never markup.
  for (const unsafe of ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("]) assert.ok(!source.includes(unsafe), unsafe);
  // The page is dark, as the theme is (theme.css): a stage's color is named once, and no value waits on the system's setting.
  assert.ok(!style.includes("prefers-color-scheme") && !style.includes("data-theme"));
  for (const stage of ["discover", "scope", "freeze", "rewrite", "verify", "deliver"]) assert.equal(style.split("--stage-" + stage + ":").length, 2, stage);
});
