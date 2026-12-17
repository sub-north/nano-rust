// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* What the run page shows of the code a delivery keeps as the original's, of the capabilities an edition
   leaves out, of what its size figures are made of, and of a pair whose two jobs ran on one machine
   (run-dashboard.js: keptView, droppedView, droppedNote, sizeFacts, pairView, deliveryNotes; run-flow.js
   draws the line that stands first under the status).

   The fields are the delivery's result as the job tools write it (result.size_parts, dropped_capabilities,
   carried_files, untested_capabilities, carry_candidates, carry_suggestions, carried_joins, lacks, pair) and
   the codes of the job's events. A record written before them has none: each test of a block holds that such
   a record's page is what it was. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");
const ui = require("../src/nanolize/assets/run-flow.js");

const STAGES = [["discover", "Discover", "verifier"], ["scope", "Select scope", "verifier"], ["freeze", "Freeze contract", "verifier"],
  ["rewrite", "Rewrite", "implementer"], ["verify", "Verify & repair", "verifier"], ["deliver", "Deliver", "verifier"]].map(([id, title, role]) => ({id, title, role}));
const ENDED = new Set(["succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled"]);
const job = (status, result, extra = {}) => ({job_id: "a".repeat(32), status, phase: ENDED.has(status) ? "completed" : "baseline", branch: "codex/nanolize-x",
  events: [{phase: "queued", message: "Selection accepted", time: "2026-11-27T05:00:10+00:00"}], ...(result ? {result} : {}), ...extra});
const view = (held, model = {}) => ({project: "demo", stages: {discover: {status: "done"}, scope: {status: "done"}}, events: [], review: null, job: held, progress: {},
  model: {stages: STAGES, current: 5, terminal: ENDED.has(held.status), event_stages: held.events.map(() => null), calls: [],
    loops: {repair: 0, optimize: 0}, states: Array(6).fill("done"), ...model}});
const detail = (shown, index = 5) => dashboard.stageFlow(shown, dashboard.model(shown), index).items;
const notes = shown => detail(shown).filter(entry => entry.kind === "note");
const named = (items, label) => items.find(entry => entry.label === label);
const inChinese = run => { dashboard.setLocale("zh-CN"); try { return run(); } finally { dashboard.setLocale("en"); } };

const size = {metric: "tokens", baseline_tokens: 20000, total_tokens: 7000, retained_percent: 35};
const whole = {metric: "tokens", baseline_tokens: 26000, total_tokens: 13000, retained_percent: 50, carried_tokens: 6000, carried_files: 5, counted_files: 5};
const parts = {rewritten: {original_tokens: 16500, delivered_tokens: 7000}, dropped: {tokens: 3500, capabilities: ["metal"]}, carried: {tokens: 6000, files: 5}};
/* A delivery of a run with carry=auto,confkit/tables and untested=drop: the owner
   named one capability, the rule found one, the job kept two when its freeze ended (one the environment left
   unverified, one that kept code imports) and left one out. */
const full = {
  summary: "Delivered.", verification_status: "checks_passed", size, repository_size: whole, size_parts: parts,
  carried_files: {files: 5, bytes: 40000, capabilities: [{capability: "tables", reason: "owner_choice"}, {capability: "kernels", reason: "kept_by_rule"}],
    without_valid_test: [], by_choice: ["tables"], by_rule: ["kernels"], files_without_reason: 1,
    by_reason: {owner_choice: {files: 1, tokens: 1200}, kept_by_rule: {files: 2, tokens: 3800}}},
  untested_capabilities: {policy: "drop", carried: ["plugins", "shim"], rewritten: [], dropped: ["metal"],
    by_cause: {environment: ["plugins"], hardware: ["metal"], no_valid_test: ["shim"]}, carried_in_freeze: ["plugins", "shim"],
    dropped_in_freeze: ["metal"], needed_by_kept: ["shim"], advice: "Repair the test environment and run again."},
  dropped_capabilities: [{capability: "metal", reason: "needs_gpu", group: "hardware", when: "freeze", files: 2, tokens: 3500}]};

test("a delivery that keeps files says both size figures and what the tokens are made of; one that keeps none says its size as before", () => {
  /* Before, the top of a finished run had one figure, the job's own (what authors wrote against the original of
     it, the kept files on neither side), and it was read as the whole repository's: 47.20% against 38.15% retained
     in one record. And code that left with a capability counted like code an author rewrote smaller. */
  const plain = dashboard.resultFacts(view(job("succeeded", {size})));
  assert.deepEqual(plain, [{label: "Size", value: "7,000 tokens · 35% of the original's 20,000"}]);
  assert.deepEqual(dashboard.sizeParts({size}), []);
  const facts = dashboard.resultFacts(view(job("succeeded", {size, repository_size: whole, size_parts: parts})));
  assert.deepEqual(facts.slice(0, 3), [
    {label: "Rewritten part", value: "7,000 tokens · 35% of the original's 20,000", note: "the job's own figure: the kept files count on neither side"},
    {label: "Whole repository", value: "13,000 tokens · 50% of the original's 26,000", note: "of the whole original, kept files counted on both sides"},
    {label: "Where the tokens went", value: "rewritten smaller: 9,500 tokens fewer (16,500 → 7,000) · not in this edition: 3,500 tokens (1 capability)"
      + " · kept as the original's: 6,000 tokens (5 files)", note: "only what was rewritten smaller is compression"}]);
  inChinese(() => assert.deepEqual(dashboard.resultFacts(view(job("succeeded", {size, repository_size: whole, size_parts: parts}))).slice(0, 3).map(fact => fact.label),
    ["重写部分的比例", "整个仓库的比例", "体积分三部分"]));
  // Three parts, each said to be what it is: only the first is compression.
  assert.deepEqual(dashboard.sizeParts({size_parts: parts}).map(part => [part.part, part.means]), [
    ["rewritten", "what authors rewrote smaller: this is the compression"],
    ["dropped", "gone with capabilities this edition does not include: not compression"],
    ["carried", "in the original and in the delivery alike, outside the ratio"]]);
  // A rewrite that grew says so; a part without its numbers is left out, and so is a record that is none.
  assert.equal(dashboard.sizeParts({size_parts: {rewritten: {original_tokens: 10, delivered_tokens: 12}}})[0].text, "rewritten larger: 2 tokens more (10 → 12)");
  assert.deepEqual(dashboard.sizeParts({size_parts: {rewritten: {original_tokens: "many"}, dropped: {tokens: -1}, carried: null}}), []);
  for (const odd of [null, 7, "x", [], {rewritten: 3}]) assert.deepEqual(dashboard.sizeParts({size_parts: odd}), [], JSON.stringify(odd));
  // The parts alone (nothing kept, something left out): the one figure keeps its name, and the parts stand beside it.
  const left = dashboard.resultFacts(view(job("succeeded", {size, size_parts: {rewritten: {original_tokens: 16500, delivered_tokens: 7000}, dropped: {tokens: 3500, capabilities: 1}}})));
  assert.deepEqual(left.map(fact => fact.label), ["Size", "Where the tokens went"]);
  assert.match(left[1].value, /not in this edition: 3,500 tokens \(1 capability\)$/);
  // A whole-repository figure that is not three numbers is no figure: the page says the one it has, as before.
  assert.deepEqual(dashboard.resultFacts(view(job("succeeded", {size, repository_size: {total_tokens: "13000"}}))), plain);
  // In the detail of stage 06: one item with both figures, and a line for each part.
  const item = named(notes(view(job("succeeded", {size, repository_size: whole, size_parts: parts}))), "Size, part by part");
  assert.equal(item.value, "Rewritten part: 7,000 tokens · 35% of the original's 20,000 · Whole repository: 13,000 tokens · 50% of the original's 26,000");
  assert.deepEqual(item.criteria.map(row => row.label.split(" — ")[1]), ["what authors rewrote smaller: this is the compression",
    "gone with capabilities this edition does not include: not compression", "in the original and in the delivery alike, outside the ratio"]);
  assert.equal(named(notes(view(job("succeeded", {size}))), "Size, part by part"), undefined);
});

test("what a delivery keeps as the original's stands in its own row, group by group, and never as carried for want of a valid test where its owner chose it", () => {
  /* Before, the top named the kept capabilities without a valid test under "Carried for want of a valid test",
     which is wrong of a capability its owner named (owner_choice) or the rule found, and said nothing of kept
     code that has its tests; and whether kept code was a gap depended on an accident of the mapping. */
  const kept = dashboard.keptView(full);
  assert.deepEqual(kept.groups, [
    {group: "chosen", ids: ["tables"], files: 1, tokens: 1200},
    {group: "rule", ids: ["kernels"], files: 2, tokens: 3800},
    {group: "environment", ids: ["plugins"], files: null, tokens: null},
    // Kept because kept code imports it: said so, whatever left it unverified (by_cause lists it under no_valid_test).
    {group: "needed_by_kept", ids: ["shim"], files: null, tokens: null}]);
  assert.deepEqual([kept.capabilities, kept.verified, kept.unverified, kept.files, kept.tokens, kept.loose, kept.leftOut], [4, 2, 2, 5, 6000, 1, 0]);
  const fact = named(dashboard.resultFacts(view(job("succeeded", full))), "Kept as the original's");
  assert.deepEqual(fact, {label: "Kept as the original's", value: "4 capabilities · 5 files · 6,000 tokens · no gap of the delivery",
    note: "You named it: tables · 1 file · 1,200 tokens; By the rule: kernels · 2 files · 3,800 tokens; "
      + "The environment: plugins — repair the test environment and run again; Kept code needs it: shim; 2 of them verified by a check, 2 by none"});
  assert.ok(!dashboard.resultFacts(view(job("succeeded", full))).some(row => /for want of/.test(row.label)));
  inChinese(() => {
    const said = named(dashboard.resultFacts(view(job("succeeded", full))), "原样保留");
    assert.match(said.value, /^4 项功能 · 5 个文件 · .* · 不算交付的缺口$/);
    assert.match(said.note, /^你指定的：tables .*；按规则：kernels .*；环境的原因：plugins — 修好环境再跑一次；保留的代码还要用：shim；其中 2 项有检查在验证，2 项没有$/);
  });
  // The detail: a line a group, what the environment left unverified with what to do about it, and no gap.
  const item = named(notes(view(job("succeeded", full))), "Kept as the original's");
  assert.equal(item.status, "done");
  assert.equal(item.value, "4 capabilities · 5 files · 6,000 tokens · 2 of them verified by a check, 2 by none · no gap of the delivery");
  assert.deepEqual(item.criteria.map(row => [row.status, row.label]), [
    ["done", "You named it: tables · 1 file · 1,200 tokens"], ["done", "By the rule: kernels · 2 files · 3,800 tokens"],
    ["skipped", "The environment: plugins — repair the test environment and run again"], ["skipped", "Kept code needs it: shim"],
    ["skipped", "kept files of no declared capability (a data table, a resource): 1"]]);
  // Every reason of the table has its group, and the two reasons of a choice each their own row.
  assert.deepEqual(Object.fromEntries(Object.keys(dashboard.KEEP_REASONS).map(reason => [reason, dashboard.KEEP_GROUPS[reason]])), {
    owner_choice: "chosen", kept_by_rule: "rule", not_importable: "environment", original_check_failed: "environment", no_case_on_original: "environment",
    needs_gpu: "hardware", all_cases_skipped: "hardware", gpus_beyond_node: "hardware", compiled_code: "no_valid_test", no_valid_test: "no_valid_test",
    // The three the environment group gained: all skipped for a missing package, a cause that cannot be read, a GPU batch that did not start in time.
    skipped_for_missing_package: "environment", cause_not_readable: "environment", gpu_not_in_time: "environment",
    // And a check that a stopping signal ended on both of its starts (a local pair's): nothing to repair, run again.
    check_stopped: "environment",
    needed_by_kept: "needed_by_kept",
    // Kept because the selected scope needs it (a host's needed_by_scope): a row of its own, neither named nor untested.
    needed_by_scope: "scope"});
  assert.deepEqual(Object.values(dashboard.KEEP_GROUP_LABELS).map(label => inChinese(() => dashboard.T(label))),
    ["你指定的", "按规则", "数据表", "单独列出的文件", "环境的原因", "本机没有这种硬件", "没有有效测试", "保留的代码还要用", "所选范围需要它", "没有记录原因"]);
  // A delivery that keeps a capability the selected scope needs: under its own row, and not among those verified by none
  // unless the job found it without a valid test.
  const scoped = {size, repository_size: whole, size_parts: parts, carried_files: {files: 2, bytes: 90,
    capabilities: [{capability: "dom", reason: "needed_by_scope"}, {capability: "tables", reason: "owner_choice"}],
    without_valid_test: [], by_choice: ["tables"], for_scope: ["dom"], files_without_reason: 0,
    by_reason: {needed_by_scope: {files: 1, tokens: 500, capabilities: ["dom"]}, owner_choice: {files: 1, tokens: 100}}}};
  assert.deepEqual(dashboard.keptView(scoped).groups, [{group: "chosen", ids: ["tables"], files: 1, tokens: 100},
    {group: "scope", ids: ["dom"], files: 1, tokens: 500}]);
  assert.deepEqual([dashboard.keptView(scoped).verified, dashboard.keptView(scoped).unverified], [2, 0]);
  assert.match(named(dashboard.resultFacts(view(job("succeeded", scoped))), "Kept as the original's").note, /; The selected scope needs it: dom · 1 file · 500 tokens;/);
  inChinese(() => assert.match(named(dashboard.resultFacts(view(job("succeeded", scoped))), "原样保留").note, /；所选范围需要它：dom/));
  // Only the list says it, as a record that has no count by reason gives it.
  assert.deepEqual(dashboard.keptView({carried_files: {files: 1, for_scope: ["dom"]}}).groups, [{group: "scope", ids: ["dom"], files: null, tokens: null}]);
  // A record of today's kind (no cause, no rule): the manifest's reasons name the groups, and a capability kept
  // by its owner's choice that no valid test verifies is under what the owner named, not under a want of tests.
  const today = {size, repository_size: whole, carried_files: {files: 3, bytes: 900, capabilities: [{capability: "tables", reason: "owner_choice"},
    {capability: "cuda", reason: "needs_gpu"}, {capability: "ext", reason: "compiled_code"}], without_valid_test: ["cuda", "ext"], by_choice: ["tables"], files_without_reason: 0},
    untested_capabilities: {policy: "carry", carried: ["tables", "cuda"], rewritten: []}};
  assert.deepEqual(dashboard.keptView(today).groups.map(row => [row.group, row.ids]), [["chosen", ["tables"]], ["hardware", ["cuda"]], ["no_valid_test", ["ext"]]]);
  assert.deepEqual([dashboard.keptView(today).verified, dashboard.keptView(today).unverified, dashboard.keptView(today).tokens], [1, 2, 6000]);
  // Such a record may have counted its kept capability as a gap: the page does not say "no gap" of a delivery
  // with gaps unless the job says what its size is made of, which a job under the new rule does.
  const gaps = view(job("completed_with_gaps", today));
  assert.equal(named(dashboard.resultFacts(gaps), "Kept as the original's").value, "3 capabilities · 3 files · 6,000 tokens");
  assert.doesNotMatch(named(notes(gaps), "Kept as the original's").value, /no gap/);
  assert.match(named(dashboard.resultFacts(view(job("completed_with_gaps", {...today, size_parts: parts}))), "Kept as the original's").value, /no gap of the delivery$/);
  // The data tables a conversion carries unasked are files and no capability's: a row of their own where the
  // record counts them by reason. A count given as the list of the files (a conversion's report) is their number.
  const tables = dashboard.keptView({carried_files: {files: [{path: "data/a.py"}, {path: "data/b.py"}, {path: "k/fast.cu"}, {path: "res/logo.svg"}],
    by_reason: {data_table: {files: 2, tokens: 9000}, kept_by_rule: {files: 1, tokens: 700}, file_choice: {files: 1, tokens: 0}, reason_of_tomorrow: {files: 4, tokens: 1}}}});
  assert.deepEqual([tables.files, tables.groups], [4, [{group: "rule", ids: [], files: 1, tokens: 700}, {group: "data", ids: [], files: 2, tokens: 9000},
    {group: "files", ids: [], files: 1, tokens: 0}]]);
  // A kept file follows its capability: what the manifest lists and the selection left out with a capability is said, as a count.
  const fewer = named(notes(view(job("succeeded", {size, size_parts: parts, carried_files: {files: 2, bytes: 10, left_out: {files: 3, capabilities: ["metal"]}}}))), "Kept as the original's");
  assert.deepEqual(fewer.criteria, [{status: "skipped", label: "files the manifest lists to keep that went with capabilities the selection leaves out: 3"}]);
  // Files alone (a data table the manifest lists, no capability declared): the row has their count.
  assert.deepEqual(named(dashboard.resultFacts(view(job("succeeded", {size, carried_files: {files: 2, bytes: 10}}))), "Kept as the original's"),
    {label: "Kept as the original's", value: "2 files · no gap of the delivery", note: ""});
  // Nothing kept: no row, no item. And whatever is no record of the kind is none.
  assert.equal(dashboard.keptView({size}), null);
  for (const odd of [{carried_files: "x"}, {carried_files: {files: "3", capabilities: [null, 7, {capability: 9}]}}, {untested_capabilities: {carried: "all", by_cause: []}}])
    assert.equal(dashboard.keptView(odd), null, JSON.stringify(odd));
  assert.equal(named(notes(view(job("succeeded", {size}))), "Kept as the original's"), undefined);
});

test("what an edition does not include is said first, with what to type to keep it", () => {
  /* Under untested=drop a capability nothing on this machine can verify is not in the edition.
     That is what its owner has to know before any number, so it stands first under the status. */
  const note = dashboard.droppedNote(view(job("succeeded", full)));
  assert.deepEqual(note, {text: "Not in this edition: metal (cannot be verified on this machine).",
    how: "To keep them, write untested=keep or put their paths into carry=."});
  inChinese(() => assert.deepEqual(dashboard.droppedNote(view(job("succeeded", full))),
    {text: "这一版不包含：metal（本机没法验证）。", how: "要留下，写 untested=keep 或把路径写进 carry=。"}));
  // None for a delivery that leaves nothing out, for a job that has not delivered, and for a record that is no list of them.
  assert.equal(dashboard.droppedNote(view(job("succeeded", {size}))), null);
  assert.equal(dashboard.droppedNote(view(job("running", null), {terminal: false})), null);
  assert.equal(dashboard.droppedNote(view(job("failed", {dropped_capabilities: full.dropped_capabilities}))), null);
  for (const odd of [null, "metal", {metal: 1}, [null, 3, {capability: ""}, {reason: "needs_gpu"}]])
    assert.equal(dashboard.droppedNote(view(job("succeeded", {size, dropped_capabilities: odd}))), null, JSON.stringify(odd));
  // A result that only names them (untested_capabilities.dropped) still says which.
  assert.match(dashboard.droppedNote(view(job("succeeded", {untested_capabilities: {policy: "drop", dropped: ["metal", "opencl"]}}))).text, /^Not in this edition: metal, opencl \(/);
  // Many are cut as the page cuts its other lists.
  const many = Array.from({length: 23}, (_, n) => ({capability: "leaf-" + n, reason: "no_valid_test", group: "no_valid_test", when: "freeze"}));
  assert.match(dashboard.droppedNote(view(job("succeeded", {dropped_capabilities: many}))).text, /leaf-19, \+3 more \(cannot be verified on this machine\)\.$/);
  // The detail: each with its reason, when it was left out, its files and tokens; no gap of the delivery.
  const before = {capability: "opencl", reason: "all_cases_skipped", group: "hardware", when: "before_submit", files: 1, tokens: 800};
  const item = named(notes(view(job("succeeded", {...full, dropped_capabilities: [...full.dropped_capabilities, before]}))), "Not in this edition");
  assert.deepEqual([item.status, item.stays, item.value, item.tells], ["skipped", true, "2 capabilities · 3 files · 3,500 tokens · cannot be verified on this machine",
    "To keep them, write untested=keep or put their paths into carry=."]);
  assert.deepEqual(item.criteria.map(row => row.label), [
    "metal — it needs a GPU that cannot be had · left out when the freeze ended · 2 files · 3,500 tokens",
    "opencl — every test case of it is skipped on this machine · left out before Submit · 1 file · 800 tokens"]);
  // A reason the page has no words for is said as the job wrote it, and one that is no code by its group.
  const odd = dashboard.droppedView({dropped_capabilities: [{capability: "a", reason: "reason_of_tomorrow"}, {capability: "b", reason: "Not A Code", group: "hardware"}]});
  assert.deepEqual(odd.rows.map(row => [row.id, row.group, row.reason]), [["a", "unstated", "reason of tomorrow"], ["b", "hardware", ""]]);
  // Drawn: the first thing under the status, before the job's own summary and the facts.
  const page = fakePage();
  ui.mount(page.win, {resultFacts: dashboard.resultFacts, droppedNote: dashboard.droppedNote}).render(
    {...view(job("succeeded", full)), flow: {schema_version: 1, steps: [], visits: [], lanes: [], milestones: [],
      focus: {state: "ended", actor: null, stage: "deliver", what: "succeeded"}, path: {direction: null, actors: []}, budgets: {}}}, null);
  assert.match(page.text(page.elements.now), /^The run has ended: succeeded Not in this edition: metal \(cannot be verified on this machine\)\. To keep them, write untested=keep or put their paths into carry=\.Delivered\.Rewritten part/);
  const plain = fakePage();
  ui.mount(plain.win, {resultFacts: dashboard.resultFacts, droppedNote: dashboard.droppedNote}).render(
    {...view(job("succeeded", {summary: "Delivered.", size})), flow: {schema_version: 1, steps: [], visits: [], lanes: [], milestones: [],
      focus: {state: "ended", actor: null, stage: "deliver", what: "succeeded"}, path: {direction: null, actors: []}, budgets: {}}}, null);
  assert.match(plain.text(plain.elements.now), /^The run has ended: succeeded Delivered\.Size7,000 tokens/);
  assert.equal(plain.all(plain.elements.now).some(node => /now-dropped/.test(node.className || "")), false);
});

/* The result of a local pair's main job (job_tools.pair.local_result). Of its sessions' commands it counts, by
   kind, which session of which job and role ran how many of which rule; it names no command's text. */
const pairResult = {place: "here", processes: "by_instruction", draft_job_id: "d".repeat(32),
  beside_draft: [{gate: "baseline", item: "merge-suite", reason: "timed_out"}],
  session_commands: {sessions: 14, commands: 380,
    list: [{job: "main", role: "designer", session: "merge", rule: "ps", count: 2}],
    signal_by_name: [{job: "draft", role: "author", session: "scope-3", rule: "pkill", count: 1}],
    signal_by_id: [{job: "draft", role: "author", session: "scope-3", rule: "kill <pid>", count: 3}],
    omitted: {list: 4}, not_read: ["The commands of the draft job's author were not kept: its settings name no record directory."]},
  warnings: ["This machine has 4 cores: the two jobs share them."]};

test("a pair on this machine says where its jobs run, how their processes are kept apart, and what its sessions' commands held", () => {
  /* pair on where no scheduler is installed is two jobs on this machine. Nothing on the page said so: the draft
     job was drawn beside the main job as on a cluster, and what separates the two was in the events' words alone. */
  const delivered = view(job("succeeded", {size, pair: pairResult}, {pair: {role: "main", partner_job_id: "d".repeat(32)}}));
  const pair = dashboard.pairView(delivered);
  assert.deepEqual([pair.processes, pair.draft, pair.reruns, pair.warnings], ["by_instruction", "d".repeat(32), 0, ["This machine has 4 cores: the two jobs share them."]]);
  // Each kind with its rows and its commands: those the rows count, and one at least for each row the result names without
  // listing it (omitted), which makes the number the least there are.
  assert.deepEqual(pair.commands, {sessions: 14, commands: 380, looked: {lines: ["main job · designer · merge: ps ×2"], count: 6, more: true},
    byName: {lines: ["draft job · author · scope-3: pkill"], count: 1, more: false}, byId: {lines: ["draft job · author · scope-3: kill <pid> ×3"], count: 3, more: false},
    unread: ["The commands of the draft job's author were not kept: its settings name no record directory."]});
  assert.deepEqual(pair.beside, ["the baseline · merge-suite · timed out"]);
  const item = named(notes(delivered), "Pair on this machine");
  assert.equal(item.value, "both jobs run on this machine · processes: kept apart by an instruction in every session's prompt");
  assert.deepEqual(item.criteria.map(row => [row.status, row.label]), [
    ["skipped", "Every session is told in its prompt not to look at or stop processes it did not start: an instruction, not a wall"],
    ["gap", "Sessions' commands read (sessions: 14, commands: 380): listing or inspecting processes: 6 or more; stopping processes by name or pattern: 1; signalling a process id: 3"],
    // What stopped processes by name or pattern stands in the open: only that could have reached the other job's processes.
    ["gap", "stops by name or pattern: draft job · author · scope-3: pkill"],
    ["skipped", "The commands of the draft job's author were not kept: its settings name no record directory."],
    ["gap", "Gate decisions lost to time or to instability beside the draft job: 1"],
    ["gap", "This machine has 4 cores: the two jobs share them."]]);
  // The other two kinds and the lost decisions are lists the reader opens.
  assert.deepEqual(item.folds, [
    {key: "pair-commands", title: "The sessions that listed, inspected or signalled processes · 2",
     lines: ["signals a process id: draft job · author · scope-3: kill <pid> ×3", "lists or inspects processes: main job · designer · merge: ps ×2"]},
    {key: "pair-beside", title: "Lost beside the draft job · 1", lines: ["the baseline · merge-suite · timed out"]}]);
  inChinese(() => {
    const said = named(notes(delivered), "本机配对");
    assert.equal(said.value, "两个作业都在本机 · 进程：靠提示词约束");
    assert.match(said.criteria[1].label, /^会话有没有看过或动过别的进程：读了 14 个会话的 380 条命令：查看进程 .*6.* 条，按名字结束进程 1 条，按进程号发信号 3 条$/);
    assert.equal(said.criteria[2].label, "按名字或模式结束进程: 草稿作业 · author · scope-3: pkill");
    assert.deepEqual([said.folds[1].title, said.folds[1].lines], ["草稿作业旁边丢掉的判定 · 1", ["基线 · merge-suite · timed out"]]);
  });
  // A row may also hold the command itself, or be a text: each is a line, and what is neither is none.
  const texts = dashboard.pairView(view(job("succeeded", {size, pair: {place: "here", session_commands: {sessions: 1, commands: 2,
    list: ["ps aux", {session: "merge", command: "pgrep -f pytest"}, {count: 3}, null, 7], signal_by_name: "pkill", signal_by_id: []}}}))).commands;
  assert.deepEqual([texts.looked, texts.byName, texts.byId], [{lines: ["ps aux", "merge: pgrep -f pytest"], count: 2, more: false}, {lines: [], count: 0, more: false},
    {lines: [], count: 0, more: false}]);
  // Isolated processes and clean sessions: every line done, nothing to open.
  const clean = view(job("succeeded", {size, pair: {place: "here", processes: "isolated", beside_draft: [],
    session_commands: {sessions: 9, commands: 120, list: [], signal_by_name: [], signal_by_id: []}, warnings: []}}));
  const quiet = named(notes(clean), "Pair on this machine");
  assert.deepEqual([quiet.status, quiet.value, quiet.folds], ["done", "both jobs run on this machine · processes: each session in a process space of its own", undefined]);
  assert.deepEqual(quiet.criteria.map(row => [row.status, row.label]), [
    ["done", "Every session runs in a process space of its own: it cannot see the other job's processes"],
    ["done", "Sessions' commands read (sessions: 9, commands: 120): none lists, inspects or signals processes"],
    ["done", "No gate decision was lost to time or to instability beside the draft job"]]);
  inChinese(() => assert.equal(named(notes(clean), "本机配对").value, "两个作业都在本机 · 进程：独立进程空间"));
  // Commands that could not be read are no clean answer: the line says what was read, without a check mark, and why.
  const blind = named(notes(view(job("succeeded", {size, pair: {place: "here", processes: "isolated", beside_draft: [], warnings: [],
    session_commands: {sessions: 0, commands: 0, list: [], signal_by_name: [], signal_by_id: [], not_read: ["the sessions' commands could not be read (OSError)"]}}}))), "Pair on this machine");
  assert.deepEqual(blind.criteria.slice(1, 3).map(row => [row.status, row.label]), [
    ["skipped", "Sessions' commands read (sessions: 0, commands: 0): none lists, inspects or signals processes"],
    ["skipped", "the sessions' commands could not be read (OSError)"]]);
  // While the job runs there is no result: the job's events say it by their codes, in stage 03, where the two
  // jobs work beside each other. What only an event tells yet is said in the job's own words.
  const events = [{phase: "queued", message: "Selection accepted", time: "t0"},
    {phase: "queued", message: "This run is two jobs on this machine.", time: "t1", codes: ["pair_started", "local_pair", "processes_by_instruction"]},
    {phase: "baseline", message: "A check ended by a signal and is run again once.", time: "t2", codes: ["check_rerun_after_signal"]},
    {phase: "baseline", message: "Refused beside the draft job: merge-suite timed out on the original.", time: "t3", codes: ["beside_draft_job"]}];
  const running = view(job("running", null, {events, pair: {role: "main", partner_job_id: "d".repeat(32)}}), {terminal: false, current: 2, states: Object.assign(Array(6).fill("pending"), {0: "done", 1: "done", 2: "active"})});
  const live = named(detail(running, 2), "Pair on this machine");
  assert.equal(live.value, "both jobs run on this machine · processes: kept apart by an instruction in every session's prompt");
  assert.deepEqual(live.criteria.map(row => [row.status, row.label]), [
    ["skipped", "Every session is told in its prompt not to look at or stop processes it did not start: an instruction, not a wall"],
    ["pending", "Whether a session looked at or touched other processes is read once, when the job delivers"],
    ["skipped", "Checks that ended by a signal and were run again once: 1"],
    ["gap", "Gate decisions lost to time or to instability beside the draft job: 1"]]);
  assert.deepEqual(live.folds, [{key: "pair-beside", title: "Lost beside the draft job · 1", lines: ["Refused beside the draft job: merge-suite timed out on the original."]}]);
  // The job's public pair record says the place too (a job whose first events are no longer among the newest
  // hundred), and what the submission found of the machine, until the delivery's result says both.
  const recorded = view(job("running", null, {pair: {role: "main", partner_job_id: "d".repeat(32), place: "here", processes: "isolated",
    warnings: ["This machine has 4 cores and 24 GB."]}}), {terminal: false});
  assert.deepEqual([dashboard.pairView(recorded).processes, dashboard.pairView(recorded).warnings], ["isolated", ["This machine has 4 cores and 24 GB."]]);
  // Once the sessions' commands are read the event says so, until the result holds the list.
  const read = view(job("running", null, {events: [...events, {phase: "publishing", message: "The sessions' commands were read: none touched another process.",
    time: "t4", codes: ["session_commands_read"]}], pair: {role: "main", partner_job_id: "d".repeat(32)}}), {terminal: false});
  assert.equal(named(detail(read, 2), "Pair on this machine").criteria[1].label, "The sessions' commands were read: none touched another process.");
  // A pair whose main job checks on a compute node is no pair on this machine, and a single job is none: no item.
  for (const other of [job("running", null, {pair: {role: "main", partner_job_id: "d".repeat(32)}}), job("running", null), job("succeeded", {size, pair: {place: "node"}})])
    assert.equal(dashboard.pairView(view(other)), null);
  assert.equal(named(detail(view(job("succeeded", {size})), 2), "Pair on this machine"), undefined);
  assert.equal(dashboard.pairView({job: null}), null);
});

test("a delivery lists what a next run could keep, with the text to type, the names between kept and rewritten code, and what it lacks", () => {
  const result = {...full,
    carry_candidates: [{paths: ["confkit/metal"], files: 2, tokens: 3500, kind: "device_kernel", by_rule: true, capabilities: ["metal"]},
      {paths: ["confkit/_speed.c", "confkit/_speed.h"], files: 2, tokens: 900, kind: "compiled", by_rule: false, capabilities: ["reader"], hint: "built by setup.py"}],
    carry_suggestions: [{capability: "export", paths: ["confkit/export.py"], why: "performance_still_failed"},
      {capability: "loaders", paths: ["confkit/loaders.py", "confkit/_yaml.py"], why: "preparation_failed_twice"}],
    // The check of the names (job_tools.joins.delivered): what was read, the first missing names and how many there are, the compile options.
    carried_joins: {checked_files: 5, imports: 31, missing: [{carried_file: "confkit/kernels/fast.py", imports_from: "confkit/reader.py", name: "read_raw"},
        {carried_file: "confkit/kernels/fast.py", imports_from: "confkit/legacy.py", name: ""}], missing_total: 2, repaired: 1, status: "failed",
      guards: ["names used as attributes are not seen"], compile_options: {status: "differ", only_in_original: ["-O3", "--use_fast_math"], only_in_delivery: [],
        build_files: {original: ["setup.py"], delivery: ["setup.py"]}, note: "A comparison of words."}},
    // What the delivery lacks (delivery_lacks.shown): the first rows of each list, the counts of all of them, the notes.
    lacks: {status: "computed", files_gone: ["confkit/compat.py", "confkit/metal/blur.metal"], files_gone_tokens: 1900,
      module_paths_gone: [{path: "confkit/compat.py", module: "confkit.compat", public_names: 3, moved_to: {"confkit/loaders.py": ["load_old"]},
        defined_nowhere: ["legacy_load", "legacy_dump"], contract_names: 0}],
      public_names_gone: [{path: "confkit/loaders.py", name: "legacy_load", kind: "function", used_by: "nothing"}], contract_names_gone: [],
      hardware_decisions_changed: [{path: "confkit/export.py", function: "pick_backend", state: "fewer_decisions", decisions: {original: 3, delivered: 1},
        file_decisions: {original: 4, delivered: 2}, markers: ["device_string", "platform_test"]}],
      counts: {files_gone: 2, module_paths_gone: 1, public_names_gone: 1, contract_names_gone: 0, hardware_decisions_changed: 1}, limit: 50,
      omitted: {files_gone: 0, module_paths_gone: 0, public_names_gone: 0, contract_names_gone: 0, hardware_decisions_changed: 0},
      note: "Names only the original's own helpers use are not listed.", hardware_note: "A row is a reminder."}};
  const shown = view(job("completed_with_gaps", result));
  const items = notes(shown);
  assert.deepEqual(items.map(entry => entry.label), ["Not in this edition", "Size, part by part", "Kept as the original's", "Names between kept files and rewritten code",
    "Keep next time", "Candidates to keep", "What this delivery lacks against the original"]);
  // Candidates: what carry=auto would keep apart from the other compiled code, each with the exact text to type,
  // and marked where its capability is not in this edition.
  const candidates = named(items, "Candidates to keep");
  assert.equal(candidates.value, "carry=auto would keep: 2 files · 3,500 tokens · other compiled code: 2 files · 900 tokens");
  assert.deepEqual(candidates.criteria.map(row => row.label), [
    "confkit/metal · 2 files · 3,500 tokens · device kernel code · not in this edition: metal — to keep it, write carry=auto",
    "confkit/_speed.c, confkit/_speed.h · 2 files · 900 tokens · compiled code without device source · built by setup.py — to keep it, write carry=confkit/_speed.c,confkit/_speed.h"]);
  inChinese(() => assert.match(named(notes(shown), "候选").criteria[0].label, /设备内核代码 · 这一版不包含：metal — 想保留就写 carry=auto$/));
  // The conversion's list also holds the files a decorator only hints at and the data tables that are not carried
  // unasked: the tables are counted apart from compiled code, and each kind is said in the page's words.
  const more = dashboard.carryCandidates({carry_candidates: [
    {paths: ["confkit/jit"], files: 3, tokens: 1500, kind: "hinted", by_rule: false, capabilities: [], hint: "@fastlib.jit over 70% of the file"},
    {paths: ["confkit/units.py"], files: 1, tokens: 4000, kind: "data_table", by_rule: false, capabilities: ["reader"], hint: "62% literal data"}]});
  assert.deepEqual([more.rule.length, more.other.map(row => row.text), more.tables.map(row => row.text)], [0,
    ["confkit/jit · 3 files · 1,500 tokens · under a decorator of a library that may compile kernels · @fastlib.jit over 70% of the file — to keep it, write carry=confkit/jit"],
    ["confkit/units.py · 1 file · 4,000 tokens · a data table · 62% literal data — to keep it, write carry=confkit/units.py"]]);
  // The stop rule's suggestion: the paths to add next time, as one text to type, at the top of the page and in the detail.
  assert.deepEqual(named(dashboard.resultFacts(shown), "Keep next time"),
    {label: "Keep next time", value: "carry=confkit/export.py,confkit/loaders.py,confkit/_yaml.py", note: "the job could not make this code work rewritten"});
  assert.deepEqual(named(items, "Keep next time").criteria.map(row => row.label), [
    "export — its performance still failed after the repairs — carry=confkit/export.py",
    "loaders — its preparation failed twice — carry=confkit/loaders.py,confkit/_yaml.py"]);
  // The names between kept files and rewritten code: a name that stays missing is a gap, and is named (a module that
  // is gone as a whole has no name to name); and a line says where the build definitions' compile options differ.
  const joins = named(items, "Names between kept files and rewritten code");
  assert.deepEqual([joins.status, joins.value], ["gap", "kept files checked: 5 · names read: 31 · names missing in rewritten files: 2 · repaired by an author: 1 · names are missing"]);
  assert.deepEqual(joins.criteria, [
    {status: "gap", label: "confkit/kernels/fast.py imports read_raw from confkit/reader.py, which no longer defines it"},
    {status: "gap", label: "confkit/kernels/fast.py imports confkit/legacy.py, which is not there"},
    // A hint, not a gap: the job's own words for it (a comparison of words in the build files both trees hold).
    {status: "skipped", label: "A hint, no gap: The build definitions' compile options differ from the original's · only in the original: -O3, --use_fast_math"}]);
  const whole = named(notes(view(job("succeeded", {size, carried_joins: {checked_files: 5, imports: 12, missing: [], missing_total: 0, repaired: 0, status: "passed"}}))), "Names between kept files and rewritten code");
  assert.deepEqual([whole.status, whole.value, whole.criteria, whole.plain], ["done", "kept files checked: 5 · names read: 12 · no name missing · every name read is there", undefined, undefined]);
  assert.ok(items.filter(entry => entry !== joins).every(entry => entry.plain === true && entry.stays === true));
  // More missing names than the result lists are counted; a check that read nothing says so and is neither done nor a gap;
  // and a job that keeps only a source a compiler reads has the compile options alone.
  const many = dashboard.joinsItem({carried_joins: {checked_files: 9, imports: 80, missing: [{carried_file: "a.py", imports_from: "b.py", name: "x"}], missing_total: 31, repaired: 0, status: "failed"}});
  assert.deepEqual([many.value, many.criteria.at(-1)], ["kept files checked: 9 · names read: 80 · names missing in rewritten files: 31 · names are missing", {status: "gap", label: "+30 more"}]);
  const unread = dashboard.joinsItem({carried_joins: {checked_files: 0, imports: 0, missing: [], missing_total: 0, repaired: 0, status: "not_checked"}});
  assert.deepEqual([unread.status, unread.value], ["skipped", "kept files checked: 0 · names read: 0 · no name missing · nothing was checked"]);
  // Names the check could not decide: no gap, not done, and "no name missing" is said of the decided ones only.
  // A record made before the status had the word says passed with the count, and reads the same.
  for (const status of ["undecided", "passed"]) {
    const open = dashboard.joinsItem({carried_joins: {checked_files: 2, imports: 3, undecided: 4, missing: [], missing_total: 0, repaired: 0, status}});
    assert.deepEqual([open.status, open.value], ["skipped",
      "kept files checked: 2 · names read: 3 · no name missing among those that could be decided · undecided: 4 · not every name could be decided"]);
  }
  const options = dashboard.joinsItem({carried_joins: {compile_options: {status: "same", only_in_original: [], only_in_delivery: []}}});
  assert.deepEqual([options.status, options.value, options.criteria], ["skipped", "", undefined]);
  assert.equal(dashboard.joinsItem({carried_joins: null}), null);
  // What the delivery lacks: a record for its reader, the lists it opens with a line a row, and the job's note. No gap.
  const lacks = named(items, "What this delivery lacks against the original");
  assert.deepEqual([lacks.status, lacks.criteria], ["skipped", undefined]);
  assert.equal(lacks.value, "files: 2 · module paths: 1 · public names: 1 · functions that decide less by hardware or platform: 1 (worth a look)");
  assert.match(lacks.tells, /no gate, and no author sees it · Names only the original's own helpers use are not listed\.$/);
  assert.deepEqual(lacks.folds.map(part => [part.key, part.title, part.lines]), [
    ["lacks-files_gone", "Files with no file at the same path: 2 · about 1,900 tokens", ["confkit/compat.py", "confkit/metal/blur.metal"]],
    ["lacks-module_paths_gone", "Module paths that are gone: 1 · an import by the old path fails",
     ["confkit.compat (confkit/compat.py) · its names are now in confkit/loaders.py: load_old · defined nowhere: legacy_load, legacy_dump"]],
    ["lacks-public_names_gone", "Public names defined nowhere: 1 · only those no kept code uses", ["confkit/loaders.py · legacy_load · function · nothing else of the original uses it"]],
    ["lacks-hardware_decisions_changed", "Functions whose decisions by hardware or platform changed: 1 · worth a look, and no finding: a branch that moved to another function or merged with another test counts as fewer",
     ["confkit/export.py · pick_backend · decisions 3 → 1 · the whole file 4 → 2 · device strings, platform tests"]]]);
  inChinese(() => {
    const said = named(notes(shown), "相对原版少了什么");
    assert.equal(said.value, "少了 2 个文件、1 个模块路径、1 个公开名字；1 个函数里对硬件或平台的判断变少（请看一眼）");
    assert.equal(said.folds[1].title, "没了的模块路径：1 · 按旧路径导入会失败");
    assert.equal(said.folds[2].lines[0], "confkit/loaders.py · legacy_load · 函数 · 原版里没有别处用它");
  });
  // A name the contract names that the delivery does not have is the one line that is more than a reminder: it stands
  // in the open, marked, and its list comes first. A list that lost rows to the result's limit says how many.
  const named_ = dashboard.lacksView({lacks: {...result.lacks, files_gone: ["a.py"], counts: {...result.lacks.counts, files_gone: 61, contract_names_gone: 1},
    omitted: {files_gone: 60}, contract_names_gone: [{path: "confkit/loaders.py", name: "load", kind: "function", state: "module_path_gone", contract: ["confkit.loaders.load"]}]}});
  assert.equal(named_.contract, 1);
  assert.deepEqual([named_.lists[0].field, named_.lists[0].lines], ["contract_names_gone",
    ["confkit/loaders.py · load · confkit.loaders.load · the name is there, and the module path the contract writes is gone"]]);
  assert.deepEqual([named_.lists[1].count, named_.lists[1].lines], [61, ["a.py", "+60 more"]]);
  const marked = named(notes(view(job("succeeded", {size, lacks: {...result.lacks, counts: {...result.lacks.counts, contract_names_gone: 1},
    contract_names_gone: [{path: "confkit/loaders.py", name: "load", state: "defined_nowhere", contract: ["confkit.load"]}]}}))), "What this delivery lacks against the original");
  assert.deepEqual(marked.criteria, [{status: "gap", label: "Names the contract names that the delivery does not have: 1"}]);
  // Nothing gone is said as that; and a comparison that gave no answer says so and why, with no list: it must not read as "nothing is gone".
  const none = {status: "computed", files_gone: [], module_paths_gone: [], public_names_gone: [], contract_names_gone: [], hardware_decisions_changed: [],
    counts: {files_gone: 0, module_paths_gone: 0, public_names_gone: 0, contract_names_gone: 0, hardware_decisions_changed: 0}};
  assert.equal(dashboard.lacksView({lacks: none}).value, "the static comparison found no file, module path or public name that is gone");
  const unanswered = dashboard.lacksView({lacks: {status: "not_computed", reason: "time_limit", note: "Not computed: the comparison passed its time limit."}});
  assert.deepEqual(unanswered, {value: "Not computed: the comparison passed its time limit", note: "nothing is said here of what the delivery lacks", contract: 0, lists: []});
  inChinese(() => assert.equal(dashboard.lacksView({lacks: {status: "not_computed", reason: "too_large"}}).value, "没有算出来：要读的 Python 文件太大"));
  // Counts alone are counts, and rows of another shape are their texts; a record that is none, and lists that are none, are no item.
  assert.equal(dashboard.lacksView({lacks: {files_gone: 3, module_paths_gone: 0}}).lists.map(list => list.count).join(), "3,0");
  // The original's other files (a README, a licence, examples, data, configuration): the ones the delivery has no
  // file for are a row with the paths in its fold, and how many are there and differ is said in the value. Before,
  // the block read neither: a delivered branch without its README showed "no file ... is gone".
  const others = {...result.lacks, other_files_gone: ["README.md", "LICENSE", "examples/demo.yaml"], other_files_changed: 2,
    counts: {...result.lacks.counts, other_files_gone: 7}, omitted: {...result.lacks.omitted, other_files_gone: 4},
    other_note: "other_files_gone lists the files the original tracks that are neither source nor tests."};
  const withOthers = named(notes(view(job("succeeded", {size, lacks: others}))), "What this delivery lacks against the original");
  assert.equal(withOthers.value, "files: 2 · module paths: 1 · public names: 1 · functions that decide less by hardware or platform: 1 (worth a look)"
    + " · other files not in the delivery: 7 · other files in the delivery that differ from the original's: 2");
  assert.deepEqual([withOthers.folds.at(-1).key, withOthers.folds.at(-1).title, withOthers.folds.at(-1).lines], ["lacks-other_files_gone",
    "Other files of the original that are not in the delivery (documents, licences, examples, data, configuration): 7",
    ["README.md", "LICENSE", "examples/demo.yaml", "+4 more"]]);
  assert.match(withOthers.tells, /Names only the original's own helpers use are not listed\. · other_files_gone lists the files the original tracks/);
  // Only other files are gone or differ: the counts are said, not "nothing is gone"; and a record made before has no such row.
  const onlyOthers = dashboard.lacksView({lacks: {...none, other_files_gone: [], other_files_changed: 1, counts: {...none.counts, other_files_gone: 0}}});
  assert.equal(onlyOthers.value, "files: 0 · module paths: 0 · public names: 0 · functions that decide less by hardware or platform: 0 (worth a look)"
    + " · other files in the delivery that differ from the original's: 1");
  assert.equal(dashboard.lacksView({lacks: result.lacks}).lists.some(list => list.field === "other_files_gone"), false);
  assert.doesNotMatch(named(items, "What this delivery lacks against the original").tells, /other_files_gone/);
  inChinese(() => {
    const cn = named(notes(view(job("succeeded", {size, lacks: others}))), "相对原版少了什么");
    assert.match(cn.value, / · 不在交付里的其他文件：7 · 在交付里、但内容和原版不同的其他文件：2$/);
    assert.equal(cn.folds.at(-1).title, "原版里不在交付里的其他文件（文档、许可证、示例、数据、配置）：7");
  });
  assert.deepEqual(dashboard.lacksView({lacks: {public_names_gone: [{file: "a.py", symbol: "x"}, "b.py: y", 7]}}).lists[0].lines, ["a.py · x", "b.py: y"]);
  for (const odd of [undefined, null, "x", [], {}, {files_gone: "many"}]) assert.equal(dashboard.lacksView({lacks: odd}), null, JSON.stringify(odd));
  assert.equal(dashboard.carryCandidates({carry_candidates: [{paths: [], by_rule: true}, null, "confkit/x"]}), null);
  // A record without any of these fields has none of these items: its stage 06 is what it was.
  assert.deepEqual(notes(view(job("succeeded", {size, summary: "Delivered."}))), []);
  assert.deepEqual(dashboard.deliveryNotes(view(job("failed", null))), []);
});

test("the detail draws an item's own line and the lists a reader opens, closed as the page opens", async () => {
  const shown = view(job("succeeded", {...full, pair: pairResult}, {pair: {role: "main", partner_job_id: "d".repeat(32)}}));
  const page = fakeDashboard(shown);
  dashboard.start(page.win);
  await new Promise(resolve => setImmediate(resolve));
  const all = node => [node, ...(node.children || []).flatMap(all)];
  const body = page.elements["detail-main"].children.find(node => node.className === "detail-body");
  const items = all(body).filter(node => /^flow-item\b/.test(node.className || ""));
  const pair = items.find(node => page.text(node).includes("Pair on this machine"));
  // What the item says in a line of its own, and its two lists, each closed until its reader opens it.
  assert.ok(all(pair).some(node => node.className === "rule" && page.text(node).startsWith("This job freezes the contract and verifies")));
  const lists = all(pair).filter(node => node.className === "fold-in");
  assert.deepEqual(lists.map(node => [page.text(node.children[0]), node.open]), [["The sessions that listed, inspected or signalled processes · 2", false], ["Lost beside the draft job · 1", false]]);
  assert.deepEqual(all(lists[0]).filter(node => node.tag === "li").map(page.text),
    ["signals a process id: draft job · author · scope-3: kill <pid> ×3", "lists or inspects processes: main job · designer · merge: ps ×2"]);
  // These items report and are no steps: none has a word of a step's state ("Skipped" beside a pair would read
  // as if there had been none), while the check of the names, which is judged, says how it stands.
  const word = node => all(node).filter(entry => /^flow-status\b/.test(entry.className || "")).map(page.text);
  assert.deepEqual(word(pair), []);
  assert.deepEqual(word(items.find(node => page.text(node).includes("Not in this edition"))), []);
  assert.deepEqual(word(items.find(node => page.text(node).includes("Outcome: Succeeded"))), ["Done"]);
  // None of these items is folded away with what is done or skipped: each stands by itself.
  const open = body.children.filter(node => node.className === "flow").flatMap(node => all(node)).filter(node => node.className === "flow-label").map(page.text);
  for (const label of ["Not in this edition", "Size, part by part", "Kept as the original's", "Pair on this machine"]) assert.ok(open.includes(label), label);
});

test("the example page's fifth timeline feeds every one of these blocks, and its other timelines none", () => {
  /* docs/run-page-cases.html plays five timelines written by hand (scripts/run_page_cases.py): four under pair and
     parallel, and a pair on one machine whose records are of the shapes above. The page a reader opens is held to
     them here: what its last frame draws at the top and in stage 06, and what stage 03 draws while the job runs. */
  const fs = require("node:fs"), path = require("node:path"), zlib = require("node:zlib");
  const html = fs.readFileSync(path.join(__dirname, "..", "docs", "run-page-cases.html"), "utf8");
  const held = JSON.parse(/<script>\nwindow\.NANOLIZE_DEMO = (\{.*?\});\n<\/script>/s.exec(html)[1]);
  const frames = id => JSON.parse(zlib.gunzipSync(Buffer.from(held.scenarios.find(item => item.id === id).data, "base64")).toString("utf8")).frames.map(frame => frame.view);
  const local = frames("local-pair"), last = local.at(-1);
  assert.equal(dashboard.droppedNote(last).text, "Not in this edition: metal (cannot be verified on this machine).");
  assert.deepEqual(dashboard.resultFacts(last).map(fact => fact.label),
    ["Rewritten part", "Whole repository", "Where the tokens went", "Behavior checks", "Kept as the original's", "Keep next time"]);
  assert.deepEqual(notes(last).map(entry => entry.label), ["Not in this edition", "Size, part by part", "Kept as the original's", "Pair on this machine",
    "Names between kept files and rewritten code", "Keep next time", "Candidates to keep", "What this delivery lacks against the original"]);
  // While the job runs: the pair's item in stage 03, from the public pair record and the events' codes.
  const running = local.find(shown => shown.job && shown.job.status === "running" && shown.job.events.some(event => (event.codes || []).includes("check_rerun_after_signal")));
  const pair = named(detail(running, 2), "Pair on this machine");
  assert.match(pair.value, /^both jobs run on this machine · processes: kept apart by an instruction/);
  assert.ok(pair.criteria.some(row => row.label === "Checks that ended by a signal and were run again once: 1"));
  assert.ok(pair.criteria.some(row => row.label === "This machine has 4 cores and 24 GB: two jobs share them."));
  assert.equal(dashboard.droppedNote(running), null);
  // The timelines of the two switches have none of these records: no line, no block, the one size figure they never had.
  for (const id of ["single", "parallel", "pair", "pair-par"]) {
    const ended = frames(id).at(-1);
    assert.equal(dashboard.droppedNote(ended), null, id);
    assert.deepEqual(notes(ended), [], id);
    assert.deepEqual(dashboard.resultFacts(ended).map(fact => fact.label), ["Behavior checks"], id);
    assert.equal(dashboard.pairView(ended), null, id);
  }
});

/* A minimal document for the flow's part of the page: enough for mount() to render into (tests/run-flow.test.cjs). */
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
/* And one for the page's own part: enough for start() to render a stage's detail into (tests/run-dashboard.test.cjs). */
function fakeDashboard(shown) {
  const element = tag => {
    const node = {tag, dataset: {}, style: {}, attrs: {}, children: [], loads: 0, classList: {toggle() {}}, parentElement: {classList: {toggle() {}}},
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); }, getAttribute: key => Object.hasOwn(node.attrs, key) ? node.attrs[key] : null,
      removeAttribute: key => { delete node.attrs[key]; }, addEventListener: (type, listener) => { node.listeners = {...node.listeners, [type]: listener}; }};
    return node;
  };
  const elements = {}, page = {elements};
  const document = {documentElement: {lang: "en"}, getElementById: id => elements[id] ||= element("div"), querySelectorAll: () => [],
    createElement: element, createElementNS: (_, tag) => element(tag), createTextNode: text => ({text})};
  page.win = {document, location: {hash: "", pathname: "/"}, history: {replaceState() {}}, setInterval() {}, clearInterval() {}, clearTimeout() {}, addEventListener() {},
    getComputedStyle: () => ({display: "none"}), setTimeout() {}, fetch: async () => ({ok: true, json: async () => shown})};
  page.text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(page.text).join("");
  return page;
}

test("the page reads the name check's count of unread files, the stop rule's entry without a capability, and what the lacks record does not list", () => {
  /* Three fields as the job tools write them, which the first form of the page read in another shape or not at
     all: carried_joins.not_read is a count (job_tools.joins.delivered), the stop rule gives the failed criteria
     that name no capability one entry without paths (job_tools.suggest.performance), and delivery_lacks counts
     under not_listed what is gone and in no row. */
  const result = {...full,
    carried_joins: {checked_files: 3, imports: 9, missing: [], missing_total: 0, repaired: 0, status: "passed", not_read: 2},
    carry_suggestions: [{capability: "export", paths: ["confkit/export.py"], why: "performance_still_failed", criteria: ["perf-1"], more: 3},
      {capability: null, paths: [], why: "performance_still_failed", criteria: ["perf-7", "perf-9"]}],
    lacks: {status: "computed", files_gone: [], module_paths_gone: [], public_names_gone: [], contract_names_gone: [], hardware_decisions_changed: [],
      counts: {files_gone: 0, module_paths_gone: 0, public_names_gone: 0, contract_names_gone: 0, hardware_decisions_changed: 0},
      not_listed: {used_by_kept_source: 12, named_by_kept_check: 3, in_private_modules: 4, defined_in_another_module: 1}, note: "A static comparison."}};
  const items = notes(view(job("completed_with_gaps", result)));
  assert.deepEqual(named(items, "Names between kept files and rewritten code").criteria.map(row => row.label), ["kept Python files that could not be read: 2"]);
  assert.deepEqual(named(items, "Keep next time").criteria.map(row => row.label), [
    "export — its performance still failed after the repairs — carry=confkit/export.py +3 more",
    "2 failed performance criteria name no capability (numbers of the project's own benchmark command): no path can be named for them"]);
  assert.match(named(items, "What this delivery lacks against the original").tells,
    / · A static comparison\. · Not listed: 12 helper names only the original's own code used, 3 names a kept check's file spells, 4 names of private modules, 1 names now defined in another module$/);
  // Only the entry without a capability: the item is there, and says that no path can be named.
  const alone = named(notes(view(job("completed_with_gaps", {...full, carry_suggestions: result.carry_suggestions.slice(1)}))), "Keep next time");
  assert.deepEqual([alone.value, alone.criteria.length], ["no path can be named", 1]);
  inChinese(() => {
    const cn = notes(view(job("completed_with_gaps", result)));
    assert.equal(cn.find(entry => entry.criteria && entry.criteria.some(row => row.label === "读不了的保留 Python 文件：2 个")) !== undefined, true);
    assert.equal(cn.some(entry => (entry.criteria || []).some(row => row.label.startsWith("有 2 个没达标的性能指标没有对应到具体功能"))), true);
  });
  // A record without these fields reads as before.
  assert.equal(dashboard.lacksView({lacks: {...result.lacks, not_listed: undefined}}).note, "A static comparison.");
});

test("the page says what the name check could not decide, which misses are the selection's doing, and a pair's second runs", () => {
  /* The fields the fixes of the packages added: carried_joins.undecided and missing[].left_out (joins), the compile
     options as a hint (no gap), result.pair.second_runs and the event session_not_isolated (localpair), and the
     tokens of the kept files that left with their capabilities (keeprule). */
  const result = {...full,
    carried_files: {...full.carried_files, left_out: {files: 2, tokens: 1500, capabilities: ["metal"]}},
    carried_joins: {checked_files: 3, imports: 9, undecided: 4, missing: [
        {carried_file: "confkit/kernels/fast.py", imports_from: "confkit/opt.py", name: "tune", left_out: true},
        {carried_file: "confkit/kernels/fast.py", imports_from: "confkit/reader.py", name: "read_raw"}], missing_total: 2, repaired: 0, status: "failed",
      compile_options: {status: "differ", only_in_original: ["-O3"], only_in_delivery: ["-O2"], build_files: {original: 1, delivery: 1, compared: 1}}},
    pair: {place: "here", processes: "isolated", draft_job_id: "b".repeat(32), beside_draft: [], warnings: [],
      second_runs: {main: {original: 1, candidate: 2}, draft: {original: 0, candidate: 0},
        runs: [{job: "main", side: "candidate", gate: "baseline", item: "check-3", signal: 15, second: "passed"}]}}};
  const held = job("completed_with_gaps", result);
  const shown = view({...held, events: [{phase: "refactoring", message: "A Codex author was started without the wrapper.", codes: ["session_not_isolated"]}]});
  const items = notes(shown);
  const joins = named(items, "Names between kept files and rewritten code");
  assert.match(joins.value, /names read: 9 · names missing in rewritten files: 2 · undecided: 4/);
  assert.deepEqual(joins.criteria.map(row => [row.status, row.label]), [
    ["gap", "confkit/kernels/fast.py imports tune from confkit/opt.py, which no longer defines it (of a capability the selection leaves out: no author writes it)"],
    ["gap", "confkit/kernels/fast.py imports read_raw from confkit/reader.py, which no longer defines it"],
    // The compile options are a hint: said, and not styled as a gap.
    ["skipped", "A hint, no gap: The build definitions' compile options differ from the original's · only in the original: -O3 · only in the delivery: -O2"]]);
  const pair = named(items, "Pair on this machine");
  const rows = pair.criteria.map(row => [row.status, row.label]);
  assert.deepEqual(rows.filter(row => row[1].startsWith("Runs stopped")), [["gap", "Runs stopped by a signal and started once more: main job, original 1 / candidate 2; draft job, original 0 / candidate 0"]]);
  assert.deepEqual(rows.filter(row => row[1].startsWith("A session")), [["gap", "A session was not isolated as recorded: A Codex author was started without the wrapper."]]);
  assert.deepEqual(pair.folds.find(fold => fold.key === "pair-second").lines, ["main job · candidate · the baseline · check-3 · signal 15 · passed"]);
  const kept = named(items, "Kept as the original's");
  assert.equal(kept.criteria.some(row => row.label === "files the manifest lists to keep that went with capabilities the selection leaves out: 2 · 1,500 tokens"), true);
  inChinese(() => {
    const cn = notes(view(held));
    assert.equal(cn.some(entry => (entry.value || "").includes("读不出结论的名字：4 个")), true);
    assert.equal(cn.some(entry => (entry.criteria || []).some(row => row.label.startsWith("因进程被信号终止而重跑：主作业 原版 1 次 / 候选 2 次"))), true);
  });
  // A record without these fields has none of the lines.
  const plain = named(notes(view(job("succeeded", {...full, pair: {place: "here", processes: "isolated"}}))), "Pair on this machine");
  assert.equal(plain.criteria.some(row => row.label.startsWith("Runs stopped") || row.label.startsWith("A session")), false);
});

test("the run page says a listed capability that the job's selection keeps, a candidate list that could not be made, and paths a candidate's record cut", () => {
  const held = job("succeeded", {...full, carry_candidates: [{paths: ["confkit/a", "confkit/b"], files: 60, tokens: 900, kind: "compiled", by_rule: false, capabilities: [], paths_left_out: 41}]});
  const said = "The manifest lists 1 capability as not in this edition, and this job's selection keeps it: metal.";
  const items = notes(view({...held, events: [{phase: "queued", message: said, codes: ["dropped_capability_selected"]}]}));
  const kept = named(items, "Listed as not in this edition, but selected");
  assert.deepEqual([kept.value, kept.status], [said, "skipped"]);
  assert.match(named(items, "Candidates to keep").criteria[0].label, /^confkit\/a, confkit\/b \+41 more paths · 60 files · /);
  // The list is missing, not empty: said with why, where the result has no list.
  const none = named(notes(view(job("succeeded", {...full, carry_candidates: undefined, carry_candidates_unavailable: "time_limit"}))), "Candidates to keep");
  assert.equal(none.value, "the list could not be made: the rule did not finish in its time");
  inChinese(() => {
    const cn = notes(view(job("succeeded", {...full, carry_candidates: undefined, carry_candidates_unavailable: "not_read"})));
    assert.equal(cn.some(entry => entry.value === "候选列表未能生成（无法读取）"), true);
    assert.equal(dashboard.keptView({carried_files: {files: 1, capabilities: [{capability: "x", reason: "gpu_not_in_time"}]}, untested_capabilities: {carried: ["x"]}}) !== null, true);
  });
  assert.equal(named(notes(view(job("succeeded", full))), "Listed as not in this edition, but selected"), undefined);
});

test("the run page says what a job kept without a decision, that a stopped check needs only another run, and a pair's stopped check", () => {
  /* What the packages' last fixes added to a delivery's result. The settle keeps a capability undecided when a
     check that stays does not say what it needs (untested_capabilities.undecided with undecided_checks): before,
     the page showed it under its cause alone, as if the policy had kept it. A capability kept because a process
     stopped its check twice (check_stopped) was told to "repair the test environment", where nothing is to be
     repaired. And a pair names a check's run among what stood beside the draft job (the gate "check"). */
  const result = {size, carried_files: {files: 5, tokens: 900, capabilities: [{capability: "render", reason: "check_stopped", group: "environment"},
      {capability: "blur", reason: "needed_by_kept", cause: "no_valid_test", group: "no_valid_test"}]},
    untested_capabilities: {policy: "drop", carried: ["render", "blur"], carried_in_freeze: ["render", "blur"], by_cause: {environment: ["render"], no_valid_test: ["blur"]},
      undecided: ["blur"], undecided_checks: 3}};
  const kept = dashboard.keptView(result);
  assert.deepEqual([kept.undecided, kept.undecidedChecks], [["blur"], 3]);
  assert.deepEqual(kept.groups.map(row => [row.group, row.ids, row.rerun === true]), [["environment", ["render"], true], ["needed_by_kept", ["blur"], false]]);
  const lines = named(notes(view(job("succeeded", result))), "Kept as the original's").criteria.map(line => [line.status, line.label]);
  assert.deepEqual(lines, [
    ["skipped", "The environment: render — run again: another process stopped their checks, and nothing is to be repaired"],
    ["skipped", "Kept code needs it: blur"],
    ["skipped", "Kept without a decision: blur — nothing was found that needs them; checks that stay and do not say what they need: 3"]]);
  // One capability of the group that the environment itself left unverified: the advice is to repair it, as before.
  const mixed = dashboard.keptView({...result, carried_files: {...result.carried_files,
    capabilities: [...result.carried_files.capabilities, {capability: "codec", reason: "not_importable"}]}});
  assert.equal(mixed.groups[0].rerun, undefined);
  // A result without the list says nothing of it.
  assert.deepEqual([dashboard.keptView({...result, untested_capabilities: {carried: ["render"]}}).undecided,
    named(notes(view(job("succeeded", {...result, untested_capabilities: {carried: ["render"]}}))), "Kept as the original's").criteria.length], [[], 2]);
  inChinese(() => {
    const cn = named(notes(view(job("succeeded", result))), dashboard.T("Kept as the original's"));
    assert.deepEqual(cn.criteria.map(line => line.label).filter(label => /重新运行即可|未能判断而保留/.test(label)), [
      dashboard.T(dashboard.KEEP_GROUP_LABELS.environment) + "：render — 重新运行即可：是别的进程终止了它们的检查，没有要修的",
      "未能判断而保留：blur — 没发现有什么需要它们；留下来、但没说明自己需要什么的检查：3 个"]);
    assert.equal(dashboard.T(dashboard.PAIR_GATES.check), "检查的一次运行");
  });
  assert.equal(dashboard.PAIR_GATES.check, "a check's run");
});
