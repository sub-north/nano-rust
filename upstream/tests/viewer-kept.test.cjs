// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* What the review page says, before anything is submitted, of the files a plan keeps as the original's, of
   what else it could keep and of the capabilities its edition will not include (planner.js keptView; viewer.js
   draws the section, and what a card and the inspector say of a capability). The page itself runs here, without
   a browser (tests/viewer_page_harness.cjs).

   Before, the page knew a kept file only as one that costs nothing: a capability whose every file is kept was a
   card of "0 source tokens" without a word, nothing said how much of the source a plan keeps, and nothing told a
   capability that nothing here can verify from one its user removed. */
const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path");
const {openPage} = require("./viewer_page_harness.cjs");
const planner = require("../src/nanolize/assets/planner.js");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const CARRIED = ["pkg/kernels/fast.cu", "pkg/kernels/fast.h", "pkg/tables.py"];
/* A plan measured in tokens: a core, device kernels the rule keeps (two files), a table its owner listed
   beside a file an author writes, a second backend that nothing here can verify, and an extra. The manifest
   is the owner's own (a page opened from a file holds it): it says why each capability is kept or left out. */
function plan(extra = {}, manifest = {}) {
  const capabilities = [
    {id: "app", label: "App", parent: null, depth: 0, required: true, files: [], depends_on: []},
    {id: "core", label: "Core", parent: "app", depth: 1, required: true, files: ["pkg/core.py"], depends_on: []},
    {id: "kernels", label: "Kernels", parent: "app", depth: 1, files: ["pkg/kernels/fast.cu", "pkg/kernels/fast.h"], depends_on: []},
    {id: "tables", label: "Tables", parent: "app", depth: 1, files: ["pkg/tables.py", "pkg/tables_io.py"], depends_on: []},
    {id: "metal", label: "Metal backend", parent: "app", depth: 1, files: ["pkg/metal.py"], depends_on: []},
    {id: "extra", label: "Extra", parent: "app", depth: 1, files: ["pkg/extra.py"], depends_on: []}];
  const tokens = {"pkg/core.py": 4000, "pkg/tables_io.py": 600, "pkg/metal.py": 3100, "pkg/extra.py": 2300};
  const base = {schema_version: 1, operation: "capability_plan", mode: "rewrite", scope_policy: "explicit", name: "Sample", goal: "Keep the core.",
    capabilities, inventory: Object.fromEntries(capabilities.flatMap(node => node.files).map(file => [file, {lines: 10}])),
    baseline: {source_lines: 70, source_files: 7, source_tokens: 10000, configuration_tokens: 0, total_tokens: 10000, tokenizer: "t", metric: "tokens", complete: true},
    size_measurement: {metric: "tokens", tokenizer: "t", complete: true, source_tokens: 10000, configuration_tokens: 0, total_tokens: 10000,
      inventory: Object.fromEntries(Object.entries(tokens).map(([file, count]) => [file, {tokens: count, category: "source"}])),
      excluded_files: Object.fromEntries(CARRIED.map(file => [file, {category: "carried", sha256: "0".repeat(64), bytes: 100}]))},
    retain_percent: 50, locked: [], excluded: ["metal"], protected_files: [], complete: true, warnings: [], limitations: [], manifest_sha256: "a".repeat(64),
    manifest: {checks: [{name: "core contract", capabilities: ["core"], role: "original"}], carry: CARRIED,
      carried_capabilities: [{capability: "kernels", reason: "kept_by_rule", note: "pkg/kernels is under the declared inputs; device source is 66% of it"}],
      dropped_capabilities: [{capability: "metal", reason: "needs_gpu", note: "its tests ask for a Metal device"}], ...manifest},
    ...extra};
  return {...base, ...planner.planCapabilities(base)};
}
// What the conversion's report says of it (propose_contract: ``carried`` and ``carry_candidates``).
const REPORT = {carried: {files: [{path: "pkg/kernels/fast.cu", tokens: 3000, reason: "kept_by_rule"}, {path: "pkg/kernels/fast.h", tokens: 800, reason: "kept_by_rule"},
    {path: "pkg/tables.py", tokens: 1200, reason: "owner_choice"}], tokens: 5000, share_percent: 33.3, share_of_source: 33.3,
    by_reason: {kept_by_rule: {files: 2, tokens: 3800}, owner_choice: {files: 1, tokens: 1200}}},
  carry_candidates: [{paths: ["pkg/metal.py"], files: 1, tokens: 3100, kind: "device_kernel", by_rule: true, capabilities: ["metal"], hint: "Metal shaders in strings"},
    {paths: ["pkg/_speed.c", "pkg/_speed.h"], files: 2, tokens: 900, kind: "compiled", by_rule: false, capabilities: ["core"], hint: "a C extension without device source"}]};
const rows = page => page.element("kept-original").querySelectorAll("li").map(item => [item.dataset.row, ...item.children.map(child => child.textContent)]);

test("the review page says what a plan keeps as the original's, what it could keep and what this edition leaves out, before the Submit", () => {
  const page = openPage({plan: plan(REPORT), verification: null});
  const section = page.element("kept-original");
  assert.equal(section.hidden, false);
  assert.equal(section.querySelector("h2").textContent, "Kept as the original’s, candidates to keep, not in this edition");
  assert.deepEqual(rows(page), [
    // A row for each group of kept files: how many, their tokens, their share of the source, and the reason.
    ["kept", "Kept", "you listed · 1 file · 1,200 tokens · 8% of the source", "Reason: named in carry=, or kept on the review page"],
    ["kept", "Kept", "device kernel code · 2 files · 3,800 tokens · 25.3% of the source",
     "Reason: device kernel code that carry=auto found; pkg/kernels is under the declared inputs; device source is 66% of it · Kernels"],
    ["kept", "Kept", "all of it · 3 files · 5,000 tokens · 33.3% of the source",
     "No author rewrites these files, and they count on neither side of the size figure a job reports."],
    // What else could be kept, with the exact text to type; what the rule would keep is marked by carry=auto, and
    // a candidate whose capability this edition will not include says so.
    ["candidate", "Candidate, not kept", "device kernel code · pkg/metal.py · 1 file · 3,100 tokens",
     "To keep it, write carry=auto · Metal shaders in strings · as the settings are, this edition will not include Metal backend"],
    ["candidate", "Candidate, not kept", "compiled code without device source · pkg/_speed.c, pkg/_speed.h · 2 files · 900 tokens",
     "To keep it, write carry=pkg/_speed.c,pkg/_speed.h · a C extension without device source"],
    // The kept files stay whatever becomes of the rest: 5,000 tokens beside the 6,900 the selection holds for authors
    // to write; and with those rewritten to the plan's target of 50%, 8,450 of 11,900.
    ["whole", "Whole repository (of this selection)", "can shrink to 42% at most", "The kept files stay as they are and count on both sides: they are 42% of what this "
     + "selection holds of the original. With the rewritten part at its target of 50%, the repository comes to 71%."],
    // And what is not in this edition because nothing here can verify it, apart from what its user removes.
    ["dropped", "Not in this edition", "Metal backend · 1 file · 3,100 tokens",
     "It cannot be verified on this machine: it needs a GPU that cannot be had (its tests ask for a Metal device). To keep it, write untested=keep or put its path into carry=."
     + " It is unticked here; tick it in the tree to include it in this edition all the same."]]);
  // A capability whose every file is kept is no card of "0 source tokens" any more, and one that is partly kept says both.
  const footer = id => page.card(id).querySelector(".node-footer").textContent;
  // (A capability with nothing left to rewrite says in its state that it is kept as the original's, not that it is rewritten.)
  assert.equal(footer("kernels"), "Kept2 files kept as the original’s");
  assert.equal(footer("tables"), "To rewrite600 source tokens + 1 file kept as the original’s");
  assert.equal(footer("core"), "Foundation4,000 source tokens");
  assert.equal(footer("metal"), "Not in this edition3,100 source tokens");  // not "Excluded", like a module its user removed
  assert.equal(footer("extra"), "To rewrite2,300 source tokens");
  assert.match(page.card("kernels").querySelector(".node-lines").getAttribute("title"), /2 files kept as the original’s, byte for byte: no author rewrites them, and they count on neither side of the size figure \(device kernel code that carry=auto found\)\.$/);
  // The inspector says it of the capability it shows, with the reason and the owner's note.
  assert.equal(page.inspect("kernels")["KEPT AS THE ORIGINAL’S"], "All 2 of its files are kept as the original’s, byte for byte: no author rewrites them, and they count on "
    + "neither side of the size figure. Reason: device kernel code that carry=auto found (pkg/kernels is under the declared inputs; device source is 66% of it).");
  assert.equal(page.inspect("tables")["KEPT AS THE ORIGINAL’S"], "1 of its 2 files is kept as the original’s, byte for byte: no author rewrites it, and it counts on "
    + "neither side of the size figure. Reason: named in carry=, or kept on the review page.");
  assert.equal(page.inspect("metal")["NOT IN THIS EDITION"], "Left out because it cannot be verified on this machine: it needs a GPU that cannot be had "
    + "(its tests ask for a Metal device). To keep it, write untested=keep or put its path into carry=.");
  assert.equal("KEPT AS THE ORIGINAL’S" in page.inspect("core"), false);
});

test("the rows follow the selection: a kept file of a capability the selection leaves out is not kept, and one the selection keeps is in the edition", () => {
  const page = openPage({plan: plan(REPORT), verification: null});
  page.check("kernels", false);
  // Without the kernels: one group, so no row for all of it. Its share is of the same source (the original's, whatever
  // is selected); what it means for the repository is of this selection: 1,200 beside 6,900.
  assert.deepEqual(rows(page).filter(row => row[0] === "kept" || row[0] === "whole"), [
    ["kept", "Kept", "you listed · 1 file · 1,200 tokens · 8% of the source", "Reason: named in carry=, or kept on the review page"],
    ["whole", "Whole repository (of this selection)", "can shrink to 14.8% at most", "The kept files stay as they are and count on both sides: they are 14.8% of what this "
     + "selection holds of the original. With the rewritten part at its target of 50%, the repository comes to 57.4%."]]);
  assert.equal(page.inspect("kernels")["KEPT AS THE ORIGINAL’S"].endsWith("The selection leaves this capability out, so nothing of it is kept."), true);
  // Whoever ticks a capability again wants it in this edition: it is no longer listed as left out, and its candidate is not marked.
  page.check("metal", true);
  assert.deepEqual(rows(page).filter(row => row[0] === "dropped"), []);
  assert.equal(rows(page).find(row => row[0] === "candidate")[3], "To keep it, write carry=auto · Metal shaders in strings");
  assert.equal(page.card("metal").querySelector(".node-footer").textContent, "To rewrite3,100 source tokens");
  assert.equal(page.element("kept-original").querySelector("h2").textContent, "Kept as the original’s, candidates to keep");
});

test("a review opens with what the host listed as not in this edition unticked, whatever preset is shown, and a tick puts one back", () => {
  /* A review started with every feature (scope=all): the plan's selection keeps the Metal backend although its
     host listed it as one nothing on this machine can verify. Before, the page opened with it ticked, "All
     features" ticked it again, and the reader was asked to untick it by hand. */
  const all = plan({...REPORT, excluded: []});
  assert.deepEqual([all.selection.kept.includes("metal"), all.excluded], [true, []]);
  const page = openPage({plan: all, verification: null});
  const ticked = id => page.card(id).querySelector(".node-check").checked;
  const dropped = () => rows(page).filter(row => row[0] === "dropped").map(row => row[2]);
  const preset = () => [page.text("scope-selection-label"), page.element("scope-all").getAttribute("aria-pressed"), page.element("scope-core").getAttribute("aria-pressed")];
  // Unticked and marked, with its reason; the selection is still "All features": every feature of this edition.
  assert.deepEqual([ticked("metal"), ticked("extra"), dropped(), preset()], [false, true, ["Metal backend · 1 file · 3,100 tokens"], ["All features", "true", "false"]]);
  assert.equal(page.card("metal").textContent.includes("Not in this edition"), true);
  assert.match(rows(page).find(row => row[0] === "dropped")[3], /it needs a GPU that cannot be had .*It is unticked here; tick it in the tree to include it in this edition all the same\.$/);
  // Each preset leaves it unticked, and so does the reset.
  for (const [button, label, pressed] of [["scope-core", "Core features", ["false", "true"]], ["scope-all", "All features", ["true", "false"]]]) {
    page.element(button).click();
    assert.deepEqual([ticked("metal"), dropped(), preset()], [false, ["Metal backend · 1 file · 3,100 tokens"], [label, ...pressed]], button);
  }
  assert.match(page.text("toast"), /^All features selected\. 1 capability that cannot be verified on this machine stays unticked \(not in this edition\); tick one to include it\./);
  page.element("reset-button").click();
  assert.equal(ticked("metal"), false);
  // Ticked again it is selected like any other capability, and is no longer listed as not in this edition.
  page.check("metal", true);
  assert.deepEqual([ticked("metal"), dropped(), preset()], [true, [], ["All features", "true", "false"]]);
  // A page that shows a delivery, or a plan that cannot be changed, is shown as it was made.
  const report = openPage({plan: all, verification: null, report: {status: "succeeded"}});
  assert.equal(report.card("metal").querySelector(".node-check").checked, true);
});

test("a listed capability the selection keeps is said apart, a candidate says the paths its record cut, and the new reasons have words", () => {
  /* The review's receipt names listed capabilities that its selection keeps (dropped_but_selected); the page says
     the same of its own selection. A candidate's record names 40 paths at most and counts the rest
     (paths_left_out). And the three reasons the environment group gained have words on both pages. */
  const all = plan({...REPORT, excluded: [], carry_candidates: [{paths: ["pkg/a", "pkg/b"], files: 60, tokens: 900, kind: "compiled", by_rule: false,
    capabilities: ["core"], hint: "", paths_left_out: 41}]});
  const page = openPage({plan: all, verification: null});
  assert.deepEqual(rows(page).filter(row => row[0] === "selected"), []);  // opened unticked: nothing to say
  page.check("metal", true);
  assert.deepEqual(rows(page).filter(row => row[0] === "selected" || row[0] === "dropped"), [
    ["selected", "Listed as not in this edition, but selected", "Metal backend",
     "Nothing on this machine can verify it, and the selection keeps it: in this edition, and the job settles it when its freeze ends."]]);
  assert.equal(rows(page).find(row => row[0] === "candidate")[2], "compiled code without device source · pkg/a, pkg/b, +41 more · 60 files · 900 tokens");
  for (const [reason, words] of [["skipped_for_missing_package", "its test cases are all skipped: a package is not installed"],
    ["cause_not_readable", "its test cases are all skipped and the cause cannot be read"], ["gpu_not_in_time", "its GPU batch did not start in time (the queue was busy)"],
    ["check_stopped", "its check was stopped by another process on both of its starts"]]) {
    assert.deepEqual([planner.KEEP_GROUPS[reason], planner.KEEP_REASONS[reason], dashboard.KEEP_GROUPS[reason], dashboard.KEEP_REASONS[reason]],
      ["environment", words, "environment", words], reason);
  }
});

test("a plan that keeps nothing and leaves nothing out has no section, and its cards are what they were", () => {
  const bare = plan({}, {carry: undefined, carried_capabilities: undefined, dropped_capabilities: undefined});
  bare.size_measurement.excluded_files = {};
  for (const file of CARRIED) bare.size_measurement.inventory[file] = {tokens: 500, category: "source"};
  const page = openPage({plan: bare, verification: null});
  assert.equal(page.element("kept-original").hidden, true);
  assert.equal(page.element("kept-original").children.length, 0);
  assert.equal(page.card("kernels").querySelector(".node-footer").textContent, "To rewrite1,000 source tokens");
  assert.equal(page.card("metal").querySelector(".node-footer").textContent, "Dropped3,100 source tokens");
  assert.equal(planner.keptView(bare, bare.selection.kept, {}), null);
  // Whatever stands where these records belong and is none of them is read as absent.
  for (const odd of [{carried: "x", carry_candidates: {a: 1}, dropped_capabilities: "metal"}, {carried: {files: "3", by_reason: []}, carry_candidates: [null, "pkg/x", {paths: []}]}])
    assert.equal(planner.keptView({...bare, ...odd}, bare.selection.kept, {dropped: 7, carried: null}), null, JSON.stringify(odd));
});

test("the page says what it can of a plan that only counts its kept files, and reads a review's data beside the plan", () => {
  // The plan a review publishes today: the carried files by path and one count of their tokens, no reason of any.
  const published = plan({carried_files: {files: 3, bytes: 300, tokens: 5000, counted_files: 3}}, {carried_capabilities: undefined, dropped_capabilities: undefined});
  const counted = openPage({plan: published, verification: null});
  // (No share of the source: it is of the source files among the kept ones, and this plan has their tokens in one number.)
  assert.deepEqual(rows(counted), [
    ["kept", "Kept", "3 files · 5,000 tokens", "Reason: none recorded"],
    ["whole", "Whole repository (of this selection)", "can shrink to 42% at most", "The kept files stay as they are and count on both sides: they are 42% of what this "
     + "selection holds of the original. With the rewritten part at its target of 50%, the repository comes to 71%."]]);
  // Once the selection is another one the page cannot count it (which of the files' tokens went?): it says the files and no more.
  counted.check("kernels", false);
  // The kernels' two kept files went with their capability: on the keep list, in no candidate, and said as that.
  assert.deepEqual(rows(counted), [["kept", "Kept", "1 file", "Reason: none recorded"],
    ["left", "Kept files this selection leaves out", "2 files",
     "They belong to capabilities that are not selected, so no candidate holds them and they count nowhere. Select the capability to keep them."]]);
  // The same fields beside the plan (the review's data: ``carried``, ``carry_candidates``, ``dropped``) are read as the plan's are.
  const beside = openPage({plan: published, verification: null, ...REPORT,
    dropped: [{capability: "metal", reason: "all_cases_skipped", group: "hardware", when: "before_submit", files: 1, tokens: 3100}]});
  assert.deepEqual(rows(beside).map(row => [row[0], row[2]]), [
    ["kept", "you listed · 1 file · 1,200 tokens · 8% of the source"], ["kept", "device kernel code · 2 files · 3,800 tokens · 25.3% of the source"],
    ["kept", "all of it · 3 files · 5,000 tokens · 33.3% of the source"], ["candidate", "device kernel code · pkg/metal.py · 1 file · 3,100 tokens"],
    ["candidate", "compiled code without device source · pkg/_speed.c, pkg/_speed.h · 2 files · 900 tokens"],
    ["whole", "can shrink to 42% at most"], ["dropped", "Metal backend · 1 file · 3,100 tokens"]]);
  assert.match(rows(beside).at(-1)[3], /^It cannot be verified on this machine: every test case of it is skipped on this machine\. /);
  // A record that counts by reason and names no file (nothing of the plan says which files are kept): its own numbers, as they are.
  const numbers = planner.keptView({capabilities: [], baseline: {source_tokens: 10000, total_tokens: 10000}, size_measurement: {metric: "tokens"},
    selection: {kept: [], total_tokens: 10000, source_tokens: 9000, configuration_tokens: 1000}, retain_percent: 50,
    carried: {files: 12, tokens: 5000, share_of_source: 31.5, by_reason: {data_table: {files: 9, tokens: 4000}, kept_by_rule: {files: 3, tokens: 1000}}}}, [], {});
  assert.deepEqual(numbers.rows.map(row => [row.group, row.label, row.files, row.tokens, row.share, row.why]), [
    ["rule", "device kernel code", 3, 1000, null, "device kernel code that carry=auto found"],
    ["data", "data tables", 9, 4000, null, "pure data, carried without being asked"]]);
  assert.deepEqual([numbers.total, numbers.floor, numbers.atTarget], [{files: 12, tokens: 5000, share: 31.5}, 33.3, 70]);
  // Lines and not tokens: the record's share, and nothing of the repository, which only tokens can say.
  const lines = planner.keptView({capabilities: [], baseline: {source_lines: 70}, selection: {kept: []}, carried: {files: 2, tokens: 900, share_of_source: 12.5}}, [], {});
  assert.deepEqual([lines.total, lines.floor, lines.atTarget], [{files: 2, tokens: 900, share: 12.5}, null, null]);
});

test("a review that says how much is carried lets the page count any selection as the receipt counts the one it opens with", () => {
  /* What a live review publishes (capabilities.carried_overview, under the plan's carried_files): the tokens of each
     carried file, the reason of each declared capability, and the receipt's own answer for the opening selection.
     The page counts from the first two, by the receipt's rules, so that both say the same numbers. */
  const selected = {files: 3, tokens: 5000, counted_files: 3, share_of_source: 33.33, repository_floor_percent: 42.02, repository_percent_at_target: 71.01,
    capabilities: [{capability: "kernels", reason: "kept_by_rule"}], by_rule: ["kernels"], by_choice: [], without_valid_test: [], files_without_reason: 1,
    by_reason: {kept_by_rule: {files: 2, tokens: 3800}, file_choice: {files: 1, tokens: 1200}}};
  const review = plan({carried_files: {files: 3, bytes: 300, tokens: 5000, counted_files: 3, selected,
    by_file: {"pkg/kernels/fast.cu": 3000, "pkg/kernels/fast.h": 800, "pkg/tables.py": 1200}, reasons: {kernels: "kept_by_rule"}}},
    {carried_capabilities: undefined, dropped_capabilities: undefined});
  const page = openPage({plan: review, verification: null});
  assert.deepEqual(rows(page), [
    ["kept", "Kept", "device kernel code · 2 files · 3,800 tokens · 25.3% of the source", "Reason: device kernel code that carry=auto found · Kernels"],
    // A kept file of no capability that is declared as carried: listed by its path, as the receipt counts it (file_choice).
    ["kept", "Kept", "single files · 1 file · 1,200 tokens · 8% of the source", "Reason: listed by its path: a data table, a resource, or a path you named"],
    ["kept", "Kept", "all of it · 3 files · 5,000 tokens · 33.3% of the source", "No author rewrites these files, and they count on neither side of the size figure a job reports."],
    ["whole", "Whole repository (of this selection)", "can shrink to 42% at most", "The kept files stay as they are and count on both sides: they are 42% of what this "
     + "selection holds of the original. With the rewritten part at its target of 50%, the repository comes to 71%."]]);
  // What the page counted is what the receipt says of the same selection, to the page's one decimal.
  const counted = planner.keptView(review, review.selection.kept, {}, review.selection, review.retain_percent);
  const one = value => Math.round(value * 10) / 10;
  assert.deepEqual([counted.total, counted.floor, counted.atTarget],
    [{files: selected.files, tokens: selected.tokens, share: one(selected.share_of_source)}, one(selected.repository_floor_percent), one(selected.repository_percent_at_target)]);
  assert.deepEqual(Object.fromEntries(counted.rows.map(row => [row.why.split(":")[0], [row.files, row.tokens]])),
    {"device kernel code that carry=auto found": [2, 3800], "listed by its path": [1, 1200]});
  // Without the tokens by file the page says the receipt's own figures for the selection it opens with...
  const answer = plan({carried_files: {files: 3, bytes: 300, tokens: 5000, counted_files: 3, selected, reasons: {kernels: "kept_by_rule"}}},
    {carried_capabilities: undefined, dropped_capabilities: undefined});
  const told = planner.keptView(answer, answer.selection.kept, {}, answer.selection, answer.retain_percent);
  assert.deepEqual([told.total, told.floor, told.atTarget], [{files: 3, tokens: 5000, share: 33.33}, 42, 71]);
  // ...and for another selection only what it can count: the files.
  const fewer = planner.keptView(answer, answer.selection.kept.filter(id => id !== "kernels"), {}, {...answer.selection, total_tokens: 6900}, answer.retain_percent);
  assert.deepEqual([fewer.total, fewer.floor, fewer.atTarget], [{files: 1, tokens: null, share: null}, null, null]);
});

test("inside the run page the button beside the Submit says what this edition leaves out and what is kept", () => {
  // The run page's stage 02 frames the review on its graph alone; the section is one click away with the other notes.
  const page = openPage({plan: plan(REPORT), verification: null, execution: {mode: "portal", portal_url: "https://example.invalid/execute", operation_contract_digest: "d".repeat(64)}},
    {framed: true});
  const toggle = page.context.document.querySelector("#detail-toggle");
  assert.match(toggle.textContent, /^Show details · .*1 not in this edition · 3 files kept as the original’s/);
  assert.ok(toggle.classNames.has("has-notes"));
  page.check("metal", true);
  assert.doesNotMatch(toggle.textContent, /not in this edition/);
  assert.match(toggle.textContent, /3 files kept as the original’s/);
});

test("a capability kept because the selected scope needs it has a row of its own on the review page", () => {
  /* A host keeps a capability as the original's that the selected scope needs (needed_by_scope: kept code uses it, or a
     kept check needs it present) instead of selecting it for rewriting. The page says so apart from what was listed. */
  const scoped = plan(REPORT, {carry: [...CARRIED, "pkg/extra.py"], carried_capabilities: [
    {capability: "kernels", reason: "kept_by_rule", note: "pkg/kernels is under the declared inputs; device source is 66% of it"},
    {capability: "extra", reason: "needed_by_scope", note: "the core's checks mock it"}]});
  scoped.size_measurement.excluded_files["pkg/extra.py"] = {category: "carried", sha256: "0".repeat(64), bytes: 100};
  const page = openPage({plan: scoped, verification: null});
  page.check("extra", true);
  const kept = rows(page).filter(row => row[0] === "kept");
  assert.deepEqual(kept.find(row => row[2].startsWith("the selected scope needs it")).slice(2).map(text => text.replace(/ · [\d.]+% of the source/, "")),
    ["the selected scope needs it · 1 file", "Reason: code or a check of the selected scope needs it; the core's checks mock it · Extra"]);
});

test("the two pages and the job tools name the same reasons, each in its group", () => {
  /* The review page and the run page each say why code is kept or left out, by the reason's group; the reasons
     are the job tools' (capabilities.py REASONS). A reason added there and not here would be shown as a code. */
  assert.deepEqual(planner.KEEP_GROUPS, dashboard.KEEP_GROUPS);
  assert.deepEqual(Object.keys(planner.KEEP_LABELS), Object.keys(dashboard.KEEP_GROUP_LABELS));
  assert.deepEqual(Object.keys(planner.KEEP_REASONS).filter(reason => !["data_table", "file_choice"].includes(reason)).sort(), Object.keys(dashboard.KEEP_REASONS).sort());
  assert.deepEqual(planner.CARRY_KINDS, dashboard.CARRY_KINDS);
  const python = fs.readFileSync(path.join(__dirname, "..", "src", "nanolize", "capabilities.py"), "utf8");
  const table = Object.fromEntries([.../^REASONS = \{\n([\s\S]*?)^\}/m.exec(python)[1].matchAll(/^\s*"(\w+)": \(("(\w+)"|None), (?:True|False)\),/gm)].map(found => [found[1], found[3] || null]));
  assert.ok(Object.keys(table).length >= 11);
  // A group of the table is the page's, but for two: what the owner chose is two rows here (what was listed, what the
  // rule found), and a capability that kept code needs, whose group is its cause's there, has a row of its own.
  // A capability the selected scope needs (needed_by_scope) is the owner's scope, and has a row of its own too.
  const shown = {...table, kept_by_rule: "rule", needed_by_kept: "needed_by_kept", needed_by_scope: "scope"};
  assert.deepEqual(Object.fromEntries(Object.keys(table).map(reason => [reason, planner.KEEP_GROUPS[reason]])), shown);
  // (Two reasons are of files and of no capability: what a conversion carries unasked, and a file that is listed by its path.)
  assert.deepEqual(Object.keys(planner.KEEP_GROUPS).filter(reason => !(reason in table)), ["data_table", "file_choice"]);
  for (const reason of Object.keys(table)) assert.ok(planner.KEEP_REASONS[reason] && dashboard.KEEP_REASONS[reason], reason);
});

test("a reader keeps a capability as the original's on the page: the inspector's button, the card, the section, the sizes and what Submit names", () => {
  /* Before: the page listed what else could be kept with the text to type when a run starts, and nothing on it
     kept anything. Now the inspector has a button for a capability (and for all that stands under a group), and
     the page shows what the choice does before Submit, as the review made again with it would (planner.js keeping). */
  const page = openPage({plan: plan({...REPORT, excluded: ["metal"]}), verification: null});
  const view = page.view, carried = () => [...(view.selection().carried || [])], button = () => page.element("detail-actions").querySelectorAll("button").find(item => item.dataset.scopeAction === "keep-original");
  const footer = id => page.card(id).querySelector(".node-footer").textContent;
  const kept = () => rows(page).filter(row => row[0] === "kept").map(row => row[2]);
  assert.deepEqual(Object.keys(view.selection()), ["schema_version", "manifest_sha256", "retain_percent", "locked", "excluded"], "nothing kept: the selection it always sent");
  // A capability an author would write: the button keeps it, and the page says what that does.
  page.inspect("extra");
  assert.deepEqual([button().textContent, button().disabled, button().getAttribute("aria-pressed")], ["Keep", false, "false"]);
  button().click();
  assert.match(page.text("toast"), /^“Extra” is kept as the original’s: no author rewrites it, and it counts on neither side of the size figure\.$/);
  assert.deepEqual(carried(), ["extra"]);
  assert.equal(footer("extra"), "Kept1 file kept as the original’s");
  assert.equal(page.card("extra").classNames.has("kept-original-node"), true);
  // The section counts it with what the owner listed, and the whole: its 2,300 tokens are out of the sizes on both sides.
  assert.deepEqual(kept(), ["you listed · 2 files · 3,500 tokens · 23.3% of the source", "device kernel code · 2 files · 3,800 tokens · 25.3% of the source",
    "all of it · 4 files · 7,300 tokens · 48.7% of the source"]);
  assert.match(page.inspect("extra")["KEPT AS THE ORIGINAL’S"], /^Its file is kept as the original’s, byte for byte: .* Reason: named in carry=, or kept on the review page\.$/);
  assert.deepEqual([button().textContent, button().getAttribute("aria-pressed")], ["Rewrite again", "true"]);
  // What is carried already cannot be kept again, and a capability the selection leaves out has nothing to keep.
  page.inspect("kernels");
  assert.equal(button().disabled, true);
  page.inspect("metal");
  assert.equal(button().disabled, true);
  // A group keeps all that stands under it and can be kept so: the core and the tables' other file, beside the extra.
  page.inspect("app");
  assert.equal(button().getAttribute("aria-pressed"), "mixed");
  button().click();
  assert.deepEqual(carried(), ["core", "extra", "tables"]);
  // A capability that is left out after it was kept so is not named; ticked again, it is as it was left.
  page.check("extra", false);
  assert.deepEqual(carried(), ["core", "tables"]);
  page.check("extra", true);
  assert.deepEqual(carried(), ["core", "extra", "tables"]);
  // Rewritten again, and the reset keeps nothing.
  page.inspect("extra");
  button().click();
  assert.match(page.text("toast"), /^“Extra” is rewritten again\.$/);
  assert.deepEqual(carried(), ["core", "tables"]);
  page.element("reset-button").click();
  assert.equal("carried" in view.selection(), false);
  assert.equal(footer("extra"), "To rewrite2,300 source tokens");
  // A whole selection put in its place (the agent's answer, a proposed way): what it keeps as the original's too.
  assert.equal(view.applySelection({locked: [], excluded: ["metal"], carried: ["extra", "kernels", "nowhere"]}, "applied"), true);
  assert.deepEqual([carried(), page.text("toast")], [["extra"], "applied"]);
  assert.equal(view.applySelection({locked: [], excluded: ["metal", "extra"]}, "again"), true);
  assert.equal("carried" in view.selection(), false, "what was kept so is left out with its capability");
  // A page that shows a delivery offers no such choice.
  const report = openPage({plan: plan({...REPORT, excluded: ["metal"]}), verification: null, report: {status: "succeeded"}});
  report.inspect("extra");
  assert.equal(report.element("detail-actions").querySelectorAll("button").find(item => item.dataset.scopeAction === "keep-original").disabled, true);
});
