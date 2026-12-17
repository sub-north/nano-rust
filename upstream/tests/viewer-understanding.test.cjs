// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// What the review page does with a manifest's structure block, checked by running viewer.js itself
// (tests/viewer_page_harness.cjs). No browser is needed, so these run where every other test runs.
const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path");
const {openPage, SCRIPTS} = require("./viewer_page_harness.cjs");
const planner = require("../src/nanolize/assets/planner.js");
const ASSETS = path.join(__dirname, "..", "src", "nanolize", "assets");

// The block as the public projection writes it for schema_version 2 (public_view._public_understanding).
function block() {
  return {schema_version: 2, provider: "codegraph", review_status: "owner_reviewed", behavior_verified: false,
    tool: {version: "1.6.4"},
    nodes: [{capability_id: "app", kind: "capability", files: 0, indexed_files: 0, symbols: 0},
      {capability_id: "core", kind: "capability", files: 2, indexed_files: 2, symbols: 7},
      {capability_id: "extra", kind: "capability", files: 2, indexed_files: 1, symbols: 3},
      {capability_id: "tools", kind: "capability", files: 1, indexed_files: 1, symbols: 2}],
    relations: [
      {source: "extra", target: "core", kind: "related", evidence: "extracted", counts: {imports: 2, calls: 3}, from_init: 0, modules: 1},
      {source: "core", target: "tools", kind: "related", evidence: "extracted", counts: {imports: 1}, from_init: 1, modules: 0}],
    coverage: {source_files: 5, mapped_source_files: 5, unmapped_source_files: 0, unindexed_source_files: 1},
    diagnostic_count: 0};
}

function plan(understanding, checks = [{name: "core contract", capabilities: ["core"], role: "original"}]) {
  const capabilities = [
    {id: "app", label: "App", parent: null, depth: 0, required: true, files: [], depends_on: []},
    {id: "core", label: "Core", parent: "app", depth: 1, required: true, files: ["pkg/core.py", "pkg/__init__.py"], depends_on: []},
    {id: "extra", label: "Extra", parent: "app", depth: 1, files: ["pkg/extra.py", "scripts/run.sh"], depends_on: ["core"]},
    {id: "tools", label: "Tools", parent: "app", depth: 1, files: ["pkg/tools.py"], depends_on: []}];
  const base = {schema_version: 1, operation: "capability_plan", mode: "rewrite", scope_policy: "explicit", name: "Sample", goal: "Keep the core.",
    capabilities, inventory: Object.fromEntries(capabilities.flatMap(node => node.files).map(file => [file, {lines: 10}])),
    baseline: {source_lines: 50, source_files: 5}, retain_percent: 50, locked: [], excluded: [], protected_files: [], complete: true,
    warnings: [], limitations: [], manifest_sha256: "a".repeat(64), manifest: {checks}};
  if (understanding) { base.understanding = understanding; base.manifest.understanding = understanding; }
  return {...base, ...planner.planCapabilities(base)};
}
const EXECUTION = {mode: "portal", portal_url: "https://example.invalid/execute", operation_contract_digest: "d".repeat(64)};

test("the harness loads the scripts the page loads, in the page's order", () => {
  // viewer.render_page fills three places of the page with scripts; a script added there and not here would
  // leave these tests running a page that no longer exists.
  const python = fs.readFileSync(path.join(ASSETS, "..", "viewer.py"), "utf8");
  const loaded = ["PLANNER", "TREE", "APP"].flatMap(place =>
    [...new RegExp('"__NANOLIZE_' + place + '__": read\\(([^)]*)\\)').exec(python)[1].matchAll(/"([\w.-]+)"/g)].map(found => found[1]));
  assert.deepEqual(SCRIPTS, loaded);
});

test("inside the run page a review opens on the capability graph alone, and Show details opens the rest", () => {
  /* The run page's stage 02 frames the review: the scope is chosen on the graph, and the summary, the checks, the
     scope check, the notes and the chat stood around it at once. They are one click away now; the page opened by
     itself shows everything, as before. */
  const page = openPage({plan: plan(block()), verification: null, execution: EXECUTION}, {framed: true});
  assert.equal(page.element("plan-notice").textContent.startsWith("This plan could not be displayed"), false);
  const body = page.context.document.body, toggle = page.context.document.querySelector("#detail-toggle");
  assert.ok(body.classNames.has("graph-only"));
  assert.match(toggle.textContent, /^Show details/);
  assert.equal(toggle.getAttribute("aria-pressed"), "false");
  // It stands before the other actions of the heading, and the Submit stays where it was.
  const actions = page.context.document.querySelector(".heading-actions").elements.map(node => node.getAttribute("id"));
  assert.deepEqual(actions, ["kept-pill", "detail-toggle", "export-button", "submit-button"]);
  assert.equal(page.element("submit-button").hidden, false);
  // Beside the Submit it says how much the selection keeps: the summary that says so is folded away.
  const kept = page.context.document.querySelector("#kept-pill");
  assert.match(kept.textContent, /^Selected \d+ of \d+$/);
  assert.equal(kept.textContent, "Selected " + page.element("kept-count").textContent + " of " + page.element("all-count").textContent);
  assert.equal(kept.hidden, false);
  toggle.dispatch("click");
  assert.deepEqual([body.classNames.has("graph-only"), toggle.textContent, toggle.getAttribute("aria-pressed")], [false, "Graph only", "true"]);
  assert.equal(kept.hidden, true, "with the details open the summary says it");
  toggle.dispatch("click");
  assert.ok(body.classNames.has("graph-only"));
  // The button counts the notes that wait behind it: the page's notice and its section on the scope check.
  page.element("plan-notice").hidden = false;
  toggle.dispatch("click"); toggle.dispatch("click");
  assert.equal(toggle.textContent, "Show details · 1 note");
  assert.ok(toggle.classNames.has("has-notes"));
  // Opened by itself, without a service to submit to, or as a report: everything at once, and no such button.
  for (const [payload, options] of [[{plan: plan(block()), verification: null, execution: EXECUTION}, {}],
    [{plan: plan(block()), verification: null}, {framed: true}]]) {
    const whole = openPage(payload, options);
    assert.equal(whole.context.document.querySelector("#detail-toggle"), null);
    assert.equal(whole.context.document.body.classNames.has("graph-only"), false);
  }
});

// The planning notes of a review with performance acceptance on, as the server sends them among the plan's
// ``limitations`` (performance_claims.review_notes; tests/test_performance_option.py holds how the page knows
// them to what a review really sends): for what the acceptance is on, then one line a claim; one line for a
// project that declares none; one line for a job that measures every selected leaf.
const PERFORMANCE_ON = count => "Performance acceptance is on for what the project itself declares: "
  + (count > 1 ? "the " + count + " claims" : "the one claim")
  + " listed below, at most 20 timed benchmarks, each allowed to be up to 20% slower than the original. A claim "
  + "is measured by the command claim it names, or by a benchmark a test designer writes for its capability where "
  + "that is a selected leaf of the scope you submit with source of its own in a language a benchmark is designed for; "
  + "a claim on any other capability is reported as not measured, with the reason.";
const performanceClaim = id => "Performance claim " + id + ", a statement of the project (README.md, line 3): \"It is "
  + "three times faster\". Measures: Reading a key of a configuration. Device: CPU. Capability: Core (core).";
const claimed = count => [PERFORMANCE_ON(count), ...Array.from({length: count}, (_, index) => performanceClaim("claim-" + (index + 1)))];
const NONE_DECLARED = "Performance acceptance is on, and the project declares no performance (the list of its claims is "
  + "empty): no benchmark is written and nothing is measured. The result will say that the project declares no "
  + "performance, which is neither a pass nor a gap.";
const EVERY_LEAF = "Performance acceptance is on for every selected leaf (scope \"leaves\"): the test designers write "
  + "benchmarks for each selected leaf that has source of its own in a language a benchmark is designed for, and a "
  + "candidate may be up to 20% slower than "
  + "the original on each. What the project itself declares about its performance is not the scope here.";
const OPENS = "The selection summary, the test scope, the scope check, the planning notes";
// The page with ``lines`` after the estimate that every review's notes begin with.
function review(lines, options = {framed: true}) {
  const page = openPage({plan: {...plan(block()), limitations: ["Time limits for this job: 30 minutes a step.", ...lines]},
    verification: null, execution: EXECUTION}, options);
  assert.equal(page.element("plan-notice").textContent.startsWith("This plan could not be displayed"), false);
  return {page, toggle: page.context.document.querySelector("#detail-toggle"), body: page.context.document.body,
    notes: page.element("limitations-list").children.map(note => note.textContent)};
}

test("inside the run page the button says how many performance claims wait behind it", () => {
  /* A review with performance acceptance on lists the project's claims among its planning notes: the owner's
     one look, before Submit, at what will be measured and at which claims the scope they submit leaves out. Inside
     the run page the notes are folded away with the rest, and the button counted only the page's notice and its
     section on the scope check: it read "Show details", and the owner submitted without knowing a list waited. */
  const {page, toggle, body, notes} = review(claimed(5));
  assert.ok(body.classNames.has("graph-only"));
  assert.equal(toggle.textContent, "Show details · 5 performance claims");
  assert.ok(toggle.classNames.has("has-notes"), "highlighted, as it is for notes");
  assert.equal(toggle.title, OPENS + " with the project's 5 performance claims, and the chat");
  // What it counts is what the notes behind it hold.
  assert.equal(page.element("limitations-panel").hidden, false);
  assert.equal(notes.filter(note => note.startsWith("Performance claim ")).length, 5);
  // Open, it is the button back to the graph, and says nothing of what is shown now.
  toggle.dispatch("click");
  assert.deepEqual([body.classNames.has("graph-only"), toggle.textContent, toggle.classNames.has("has-notes")], [false, "Graph only", false]);
  toggle.dispatch("click");
  assert.equal(toggle.textContent, "Show details · 5 performance claims");
  // The claims are said after the notes it already counted.
  page.element("plan-notice").hidden = false;
  toggle.dispatch("click"); toggle.dispatch("click");
  assert.equal(toggle.textContent, "Show details · 1 note · 5 performance claims");
  page.element("scope-references").hidden = false;
  toggle.dispatch("click"); toggle.dispatch("click");
  assert.equal(toggle.textContent, "Show details · 2 notes · 5 performance claims");
  assert.ok(toggle.classNames.has("has-notes"));
  // One claim is one claim.
  const one = review(claimed(1));
  assert.equal(one.toggle.textContent, "Show details · 1 performance claim");
  assert.equal(one.toggle.title, OPENS + " with the project's performance claim, and the chat");
});

test("inside the run page the button says that the project declares no performance", () => {
  // The one line such a review has says that nothing will be measured: it waits behind the button too.
  const {page, toggle, notes} = review([NONE_DECLARED]);
  assert.equal(toggle.textContent, "Show details · no performance declared");
  assert.ok(toggle.classNames.has("has-notes"));
  assert.equal(toggle.title, OPENS + ", which say that the project declares no performance, and the chat");
  assert.ok(notes.includes(NONE_DECLARED));
  page.element("plan-notice").hidden = false;
  toggle.dispatch("click"); toggle.dispatch("click");
  assert.equal(toggle.textContent, "Show details · 1 note · no performance declared");
});

test("inside the run page the button of a review that lists no claim is as it was", () => {
  // A job that measures every selected leaf has a line on performance and no claim; a review without the setting
  // has none. Neither has a list that waits: the button counts its notes and nothing else.
  for (const [name, lines] of [["every selected leaf", [EVERY_LEAF]], ["without the setting", []]]) {
    const {page, toggle} = review(lines);
    assert.equal(toggle.textContent, "Show details", name);
    assert.equal(toggle.classNames.has("has-notes"), false, name);
    assert.equal(toggle.title, OPENS + " and the chat", name);
    page.element("plan-notice").hidden = false;
    toggle.dispatch("click"); toggle.dispatch("click");
    assert.equal(toggle.textContent, "Show details · 1 note", name);
    assert.ok(toggle.classNames.has("has-notes"), name);
  }
  // Words about performance that are not the lines of the notes count for nothing: a claim's line begins with
  // "Performance claim ", and a sentence that only mentions the claims is none.
  const mentioned = review(["This public preview contains capability labels and the project's performance claims.",
    "No Performance claim is listed here."]);
  assert.equal(mentioned.toggle.textContent, "Show details");
  // The planning notes are the plan's ``limitations``, a list of lines. A claim's line among its warnings is no
  // planning note; what is no line in the list is none, beside a line that is; and a string in place
  // of the list counts for nothing on the button (no review sends such a plan).
  const shown = fields => {
    const page = openPage({plan: {...plan(block()), ...fields}, verification: null, execution: EXECUTION}, {framed: true});
    assert.equal(page.element("plan-notice").textContent.startsWith("This plan could not be displayed"), false, JSON.stringify(fields));
    return page.context.document.querySelector("#detail-toggle").textContent;
  };
  assert.equal(shown({warnings: [performanceClaim("claim-1")], limitations: []}), "Show details");
  assert.equal(shown({limitations: [null, 5, performanceClaim("claim-1")]}), "Show details · 1 performance claim");
  assert.equal(shown({limitations: performanceClaim("claim-1")}), "Show details");
});

test("a selection page opened by itself shows its performance claims at once, and has no such button", () => {
  // Not framed: everything is shown, the notes with the claims among them, as before.
  for (const lines of [claimed(5), [NONE_DECLARED]]) {
    const {page, toggle, body, notes} = review(lines, {});
    assert.equal(toggle, null);
    assert.equal(body.classNames.has("graph-only"), false);
    assert.equal(page.element("limitations-panel").hidden, false);
    assert.deepEqual(notes.slice(1, 1 + lines.length), lines);
  }
});

test("a page that cannot be displayed is an error of the harness, not a page without a graph", () => {
  // viewer.js catches what goes wrong while it draws and writes it into the notice; read as "no graph view",
  // that would pass for a plan without a block.
  const broken = plan(block());
  broken.retain_percent = "many";
  const shown = openPage({plan: broken, verification: null}).summary();
  assert.deepEqual(shown.errors, ["This plan could not be displayed: Retention must be between 0 and 100 percent"]);
  assert.equal(shown.notice, shown.errors[0]);
});

test("a plan with a structure block has the relationship view, whatever the provider is called", () => {
  // The page once asked for one provider name. A block of another provider then lost the graph view, the summary
  // and the submit gate without an error, and no test that runs in CI read the comparison.
  for (const provider of ["codegraph", "another-index"]) {
    const page = openPage({plan: plan({...block(), provider}), verification: null}), shown = page.summary();
    assert.deepEqual(shown.errors, []);
    assert.equal(shown.viewModeBefore, "tree");
    assert.equal(shown.graphControlsShown, true, provider + ": the tree/graph switch is hidden");
    assert.equal(shown.viewModeAfterSwitch, "graph", provider + ": the graph view cannot be turned on");
    assert.equal(shown.summaryShown, true);
    assert.match(shown.summaryText, /^Structure index/);
    assert.equal(shown.notice, "");
    // The submit gate is behind the same switch: it holds for a block of any provider.
    assert.deepEqual(openPage({plan: plan({...block(), provider}, []), verification: null, execution: EXECUTION}).summary().submit,
      {disabled: true, text: "Checks needed"}, provider + ": a bound manifest without checks can be submitted");
  }
  // A block that only the manifest holds is the plan's block too (the planner reads it there as well).
  const manifestOnly = plan(block());
  delete manifestOnly.understanding;
  assert.equal(openPage({plan: manifestOnly, verification: null}).summary().viewModeAfterSwitch, "graph");
  // Without a block the page is the tree it always was: no switch, no summary, and the view stays a tree.
  const plain = openPage({plan: plan(null), verification: null}).summary();
  assert.deepEqual([plain.errors, plain.graphControlsShown, plain.viewModeAfterSwitch, plain.summaryShown, plain.notice],
    [[], false, "tree", false, ""]);
  // And it says that it has no index: a run goes on without one, never silently. A bound plan has no such note.
  const missing = "This plan is not bound to a structure index: references between capabilities are not shown.";
  assert.deepEqual(plain.notes, [missing]);
  assert.deepEqual(openPage({plan: plan(block()), verification: null}).summary().notes, []);
});

test("the page names no earlier tool, no communities and no draft", () => {
  const page = openPage({plan: plan(block()), verification: null}), shown = page.summary();
  assert.match(shown.summaryText, /Bound to the reviewed manifest/);
  assert.match(shown.summaryText, /codegraph 1\.6\.4/);
  assert.match(shown.summaryText, /5 \/ 5 source files mapped · 0 unmapped source files protected · 1 source file without an index entry/);
  assert.doesNotMatch(shown.summaryText, /note was|notes were/, "the bind's diagnostics are not quoted on a page");
  assert.match(shown.summaryText, /an empty graph is not proof of independence/);
  const said = [shown.summaryText, ...Object.values(page.inspect("core")), ...page.edges().map(edge => edge.title + edge.evidence)].join("\n");
  assert.doesNotMatch(said, /graphify|communit|draft|mapping review|EXTRACTED|INFERRED/i);
  // And none of the page's scripts or its markup holds such a word for a later page to say. (The one place that
  // knows the earlier tool is blockState, which recognizes its blocks by the provider value "graphify".)
  for (const name of ["viewer.js", "understanding-graph.js", "progressive-graph.js", "viewer.html", "viewer.css"])
    assert.doesNotMatch(fs.readFileSync(path.join(ASSETS, name), "utf8"), /Graphify|[Cc]ommunit|[Dd]raft mapping|[Mm]apping review/, name);
});

test("a capability lists its files and says how many of them the index holds", () => {
  const page = openPage({plan: plan(block()), verification: null});
  const extra = page.inspect("extra");
  assert.equal(extra["FILES · 2"], "1 of 2 files indexed · 3 symbols · a file without an index entry has no relationship drawn.\npkg/extra.pyscripts/run.sh");
  assert.equal(page.inspect("core")["FILES · 2"], "2 of 2 files indexed · 7 symbols.\npkg/core.pypkg/__init__.py");
  assert.equal(Object.keys(page.inspect("app")).some(title => title.startsWith("FILES")), false, "a group without files has no list");
  // A tree card's size figure says the same in its tooltip, for a capability's own files and not for a group's
  // branch, whose figure is of all the files below it.
  const tooltip = id => page.element("capability-tree").querySelectorAll(".node-row").find(row => row.dataset.capabilityId === id)
    .querySelectorAll(".node-lines")[0].getAttribute("title");
  assert.match(tooltip("extra"), /Groups may overlap\. 1 of 2 files indexed · 3 symbols · a file without an index entry has no relationship drawn\.$/);
  const owning = block();
  owning.nodes[0] = {capability_id: "app", kind: "capability", files: 1, indexed_files: 1, symbols: 2};
  const grouped = plan(owning);
  grouped.capabilities[0].files = ["pkg/core.py"];
  const group = openPage({plan: grouped, verification: null});
  assert.match(group.element("capability-tree").querySelectorAll(".node-row").find(row => row.dataset.capabilityId === "app")
    .querySelectorAll(".node-lines")[0].getAttribute("title"), /Groups may overlap\.$/);
  assert.match(group.inspect("app")["FILES · 1"], /^1 of 1 file indexed · 2 symbols\./);
  // The list comes from the plan, which has it with a block or without one; only the count needs the index.
  assert.equal(openPage({plan: plan(null), verification: null}).inspect("extra")["FILES · 2"], "pkg/extra.pyscripts/run.sh");
});

test("a relationship shows its kinds and counts, on the line and in the inspector", () => {
  const page = openPage({plan: plan(block()), verification: null});
  page.view.changeViewMode("graph");
  page.showRelationships("all");
  const related = page.edges().filter(edge => edge.kind === "related");
  assert.deepEqual(related.map(edge => [edge.source, edge.target, edge.references, edge.evidence, edge.title]), [
    ["core", "tools", 1, "Structure index", "Core → Tools · related · 1 import · 1 written in an __init__.py · Structure index"],
    ["extra", "core", 5, "Structure index", "Extra → Core · related · 2 imports · 3 calls · 1 whole-module import · Structure index"]]);
  // Containment and declared dependencies come from the manifest and carry no count.
  assert(page.edges().filter(edge => edge.kind !== "related").every(edge => edge.references === null && edge.evidence === "Manifest"));
  assert.equal(page.inspect("core")["RELATED CAPABILITIES"],
    "ToolsThis capability references it: 1 import · 1 written in an __init__.py. Structure index; selection follows only the dependencies the manifest declares." +
    "ExtraIt references this capability: 2 imports · 3 calls · 1 whole-module import. Structure index; selection follows only the dependencies the manifest declares.");
  // A relationship is drawn and described; it never changes what is selected.
  assert.deepEqual(plan(block()).selection, plan(null).selection);
});

test("a block written by an earlier version is reported and not drawn", () => {
  // As the public projection reduces it (a view an earlier version saved, previewed again), and as a caller could
  // hand it to a page unprojected. (A page that an earlier version wrote carries that version's scripts, not these.)
  const written = {schema_version: 1, provider: "graphify", graphify_version: "0.9.111", graph_schema_version: 1, review_status: "draft",
    behavior_verified: false, nodes: [{capability_id: "core", graph_ids: ["n1"], kind: "community"}],
    relations: [{source: "extra", target: "tools", kind: "related", evidence: "inferred"}],
    coverage: {source_files: 5, mapped_source_files: 5, unmapped_source_files: 0}, diagnostics: []};
  for (const earlier of [{schema_version: 1, earlier_version: true}, written]) {
    const page = openPage({plan: plan(earlier), verification: null, execution: EXECUTION}), shown = page.summary();
    assert.deepEqual(shown.errors, []);
    assert.equal(shown.graphControlsShown, false);
    assert.equal(shown.viewModeAfterSwitch, "tree");
    assert.match(shown.notice, /written by an earlier version of nanolize and is not shown\. To see how the capabilities relate, remove that block from the manifest, bind the manifest to a structure index and plan it again\.$/);
    assert.deepEqual(shown.notes, [], "the notice says what the plan carries; it is not a plan without a block");
    assert.match(shown.summaryText, /^Structure indexWritten by an earlier version/);
    assert.doesNotMatch(shown.summaryText + shown.notice, /graphify|0\.9\.111|draft/i);
    assert.equal(Object.hasOwn(page.inspect("extra"), "RELATED CAPABILITIES"), false);
    // The page does not hold a run back for it: whether such a review can still start is the service's to say.
    assert.deepEqual(shown.submit, {disabled: false, text: "Submit & start"});
  }
});

test("Submit is held back for a bound manifest without checks, and only then", () => {
  const held = openPage({plan: plan(block(), []), verification: null, execution: EXECUTION}).summary();
  assert.deepEqual(held.submit, {disabled: true, text: "Checks needed"});
  assert.match(held.execution, /bound to a structure index and declares no verification checks/);
  const unreviewed = openPage({plan: plan({...block(), review_status: "draft"}), verification: null, execution: EXECUTION}).summary();
  assert.deepEqual(unreviewed.submit, {disabled: true, text: "Review needed"});
  for (const understanding of [block(), null]) {
    const open = openPage({plan: plan(understanding), verification: null, execution: EXECUTION}).summary();
    assert.deepEqual([open.submit, open.execution], [{disabled: false, text: "Submit & start"}, ""]);
  }
  // A manifest without a block and without checks starts as it always did.
  assert.deepEqual(openPage({plan: plan(null, []), verification: null, execution: EXECUTION}).summary().submit,
    {disabled: false, text: "Submit & start"});
});

// A plan of five capabilities: the core references tools (from its package's __init__.py) and viz (from an
// ordinary file); tools references viz; extra references the core, which it declares as a dependency.
function scopePlan(excluded = [], more = []) {
  const capabilities = [
    {id: "app", label: "App", parent: null, depth: 0, required: true, files: [], depends_on: []},
    {id: "core", label: "Core", parent: "app", depth: 1, required: true, files: ["pkg/core.py", "pkg/__init__.py"], depends_on: []},
    {id: "extra", label: "Extra", parent: "app", depth: 1, files: ["pkg/extra.py", "scripts/run.sh"], depends_on: ["core"]},
    {id: "tools", label: "Tools", parent: "app", depth: 1, files: ["pkg/tools.py"], depends_on: []},
    {id: "viz", label: "Viz", parent: "app", depth: 1, files: ["pkg/viz.py"], depends_on: []}];
  const understanding = {schema_version: 2, provider: "codegraph", review_status: "owner_reviewed", behavior_verified: false, tool: {version: "1.6.4"},
    nodes: capabilities.map(node => ({capability_id: node.id, kind: "capability", files: node.files.length,
      indexed_files: node.files.filter(file => file.endsWith(".py")).length, symbols: 3})),
    relations: [
      {source: "extra", target: "core", kind: "related", evidence: "extracted", counts: {imports: 2, calls: 3}, from_init: 0, modules: 1},
      {source: "core", target: "tools", kind: "related", evidence: "extracted", counts: {imports: 1}, from_init: 1, modules: 0},
      {source: "core", target: "viz", kind: "related", evidence: "extracted", counts: {instantiates: 2, calls: 1}, from_init: 0, modules: 0},
      {source: "tools", target: "viz", kind: "related", evidence: "extracted", counts: {imports: 1}, from_init: 0, modules: 1}, ...more],
    coverage: {source_files: 6, mapped_source_files: 6, unmapped_source_files: 0, unindexed_source_files: 1}, diagnostic_count: 1};
  const base = {schema_version: 1, operation: "capability_plan", mode: "rewrite", scope_policy: "explicit", name: "Sample", goal: "Keep the core.",
    capabilities, inventory: Object.fromEntries(capabilities.flatMap(node => node.files).map(file => [file, {lines: 10}])),
    baseline: {source_lines: 60, source_files: 6}, retain_percent: 50, locked: [], excluded, protected_files: [], complete: true,
    warnings: [], limitations: [], manifest_sha256: "a".repeat(64),
    manifest: {checks: [{name: "core contract", capabilities: ["core"], role: "original"}], understanding}, understanding};
  return {...base, ...planner.planCapabilities(base)};
}
// What a review's service tells its own page (structure_details.local_details): every relation of the block
// with how many references it has, and the places the report lists of them (here: all of one pair, two of
// another pair's three, none of two pairs).
const DETAILS = {schema_version: 1, available: true, sites_per_pair: 50, left_out: 0,
  sites: {
    "core -> viz": {total: 3, sites: [{path: "pkg/core.py", line: 111, kind: "instantiates", to: "pkg/viz.py", name: "Visualizer"},
      {path: "pkg/core.py", line: 115, kind: "instantiates", to: "pkg/viz.py", name: "Visualizer"}]},
    "core -> tools": {total: 1, sites: [{path: "pkg/__init__.py", line: 3, kind: "imports", to: "pkg/tools.py", name: "helper"}]},
    "extra -> core": {total: 5, sites: []}, "tools -> viz": {total: 1, sites: []}},
  hints: {"core -> tools": {counts: {calls: 1}, total: 1, sites: [
    {path: "pkg/core.py", line: 85, kind: "calls", to: "pkg/tools.py", name: "Tracker::update", resolved_by: "instance-method"}]}},
  not_indexed: ["scripts/run.sh"]};
const API = {mode: "api", submit_url: "/api/jobs", operation_contract_digest: "d".repeat(64)};
const LOCAL = {location: {hostname: "127.0.0.1", protocol: "http:"}, fetch: url => url === "/api/structure" ? {body: DETAILS} : null};

test("unticking a capability shows at once which kept capabilities reference it", () => {
  // Display only: on any page that has the block, also a public one, from the relations' counts.
  const page = openPage({plan: scopePlan(), verification: null});
  assert.deepEqual(page.scopeReferences().rows, [], "everything kept: nothing is broken");
  assert.equal(page.element("scope-references").hidden, true);
  page.check("viz", false);
  assert.equal(page.text("toast"), "Removed optional features from “Viz”. 2 kept capabilities still reference what was left out; the list above the tree names them.");
  let shown = page.scopeReferences();
  assert.equal(shown.heading, "Kept code references what this selection leaves out");
  assert.match(shown.lead, /^2 kept capabilities reference 1 capability outside the selection, by the structure index\. The manifest declares none of these as a dependency/);
  assert.deepEqual(shown.rows.map(row => [row.source, row.target, row.ordinary, row.text, row.places]), [
    ["core", "viz", 3, "Core (kept) references Viz (left out): 1 call · 2 instantiations: all in ordinary files.", []],
    ["tools", "viz", 1, "Tools (kept) references Viz (left out): 1 import: in an ordinary file · 1 whole-module import.", []]]);
  // Tools goes too: its own reference to viz is no longer a kept one, and the core's import of it, written in
  // the package's __init__.py, is listed after the core's use of viz in an ordinary file.
  page.check("tools", false);
  assert.equal(page.text("toast"), "Removed optional features from “Tools”. 1 kept capability still references what was left out; the list above the tree names it.");
  shown = page.scopeReferences();
  assert.match(shown.lead, /^1 kept capability references 2 capabilities outside the selection/);
  assert.deepEqual(shown.rows.map(row => [row.source, row.target, row.ordinary, row.text]), [
    ["core", "viz", 3, "Core (kept) references Viz (left out): 1 call · 2 instantiations: all in ordinary files."],
    ["core", "tools", 0, "Core (kept) references Tools (left out): 1 import: written in an __init__.py."]]);
  // The inspector says it on the relationship, from either end, and the graph marks the line.
  assert.match(page.inspect("core")["RELATED CAPABILITIES"], /VizThis capability references it: 1 call · 2 instantiations\. Structure index; selection follows only the dependencies the manifest declares\. This capability is kept and the one it references is left out\./);
  assert.match(page.inspect("viz")["RELATED CAPABILITIES"], /CoreIt references this capability: 1 call · 2 instantiations\..* That capability is kept and this one is left out\./);
  assert.doesNotMatch(page.inspect("viz")["RELATED CAPABILITIES"], /Tools.*kept and this one is left out/, "tools is left out too");
  page.viewButton("graph").click(); page.showRelationships("all");
  assert.deepEqual(page.edges().filter(edge => edge.kind === "related").map(edge => [edge.source, edge.target, edge.broken]),
    [["core", "tools", true], ["core", "viz", true], ["extra", "core", false], ["tools", "viz", false]]);
  assert.match(page.edges().find(edge => edge.target === "viz" && edge.source === "core").title, / · Kept code references a capability outside the selection$/);
  // Ticked again, the list is gone. And the core preset says what it leaves out the same way.
  page.check("tools", true); page.check("viz", true);
  assert.equal(page.element("scope-references").hidden, true);
  page.element("scope-core").click();
  assert.deepEqual(page.scopeReferences().rows.map(row => [row.source, row.target]), [["core", "viz"], ["core", "tools"]]);
  // Nothing was selected by any of this: the page keeps what the planner keeps for the same choices.
  assert.equal(page.text("kept-value"), String(planner.planCapabilities(scopePlan(), planner.scopePreset(scopePlan(), "core")).selection.kept.length));
  // No request was made: a page opened from a file has nobody to ask, and offers no place.
  assert.deepEqual(page.requests, []);
  // Without a block there is no list, whatever is unticked.
  const plain = scopePlan();
  delete plain.understanding; delete plain.manifest.understanding;
  const without = openPage({plan: plain, verification: null});
  without.check("viz", false);
  assert.equal(without.element("scope-references").hidden, true);
  assert.equal(without.text("toast"), "Removed optional features from “Viz”.");
  // A page opens with the list when its plan already leaves something out; a report's frozen scope, which
  // nobody can change any more, has none of it: no list (its style sheet hides the section too), no marked
  // line, no sentence in the inspector.
  const opened = openPage({plan: scopePlan(["viz"]), verification: null});
  assert.deepEqual(opened.scopeReferences().rows.map(row => row.source), ["core", "tools"]);
  const frozen = openPage({plan: scopePlan(["viz"]), verification: null, report: {}});
  assert.equal(frozen.element("scope-references").hidden, true);
  assert.match(fs.readFileSync(path.join(ASSETS, "report.css"), "utf8"), /\.report-page #scope-references,/);
  for (const [page, marked] of [[opened, true], [frozen, false]]) {
    assert.equal(/kept and the one it references is left out/.test(page.inspect("core")["RELATED CAPABILITIES"]), marked);
    page.viewButton("graph").click(); page.showRelationships("all");
    assert.deepEqual(page.edges().filter(edge => edge.broken).map(edge => [edge.source, edge.target]), marked ? [["core", "viz"], ["tools", "viz"]] : []);
  }
  // The toast counts who references what was JUST left out: with viz out already (core, tools and extra
  // reference it), leaving out tools adds one kept capability that references tools, not the two that still
  // reference viz.
  const again = openPage({plan: scopePlan(["viz"], [{source: "extra", target: "viz", kind: "related", evidence: "extracted", counts: {calls: 1}, from_init: 0, modules: 0}]),
    verification: null});
  assert.deepEqual(again.scopeReferences().rows.map(row => row.source), ["core", "extra", "tools"]);
  again.check("tools", false);
  assert.equal(again.text("toast"), "Removed optional features from “Tools”. 1 kept capability still references what was left out; the list above the tree names it.");
  assert.deepEqual(again.scopeReferences().rows.map(row => [row.source, row.target]), [["core", "viz"], ["extra", "viz"], ["core", "tools"]]);
});

test("the list of what a selection breaks shows its first rows and is not built again in full with every choice", () => {
  // A selection that leaves out much of a large project has thousands of such pairs. Built whole with every
  // click, with the places of each, the page took seconds for one checkbox.
  const capabilities = [{id: "app", label: "App", parent: null, depth: 0, required: true, files: [], depends_on: []},
    {id: "gone", label: "Gone", parent: "app", depth: 1, files: ["gone.py"], depends_on: []}];
  const relations = [];
  for (let number = 0; number < 45; number++) {
    capabilities.push({id: "kept" + number, label: "Kept " + number, parent: "app", depth: 1, required: number === 0, files: ["kept" + number + ".py"], depends_on: []});
    relations.push({source: "kept" + number, target: "gone", kind: "related", evidence: "extracted", counts: {calls: number + 1}, from_init: 0, modules: 0});
  }
  const understanding = {...block(), nodes: [], relations};
  const base = {schema_version: 1, operation: "capability_plan", mode: "rewrite", scope_policy: "explicit", name: "Many", goal: "Keep most.",
    capabilities, inventory: Object.fromEntries(capabilities.flatMap(node => node.files).map(file => [file, {lines: 10}])),
    baseline: {source_lines: 460, source_files: 46}, retain_percent: 50, locked: [], excluded: ["gone"], protected_files: [], complete: true,
    warnings: [], limitations: [], manifest_sha256: "a".repeat(64), manifest: {checks: [{name: "c", capabilities: ["kept0"], role: "original"}], understanding}, understanding};
  const sites = Object.fromEntries(relations.map(relation => [relation.source + " -> gone",
    {total: relation.counts.calls, sites: [{path: relation.source + ".py", line: 1, kind: "calls", to: "gone.py", name: "run"}]}]));
  const page = openPage({plan: {...base, ...planner.planCapabilities(base)}, verification: null, execution: API},
    {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: true, sites_per_pair: 50, left_out: 0, sites, hints: {}, not_indexed: []}})});
  return page.settle().then(() => {
    const section = page.element("scope-references");
    // The 20 pairs with the most references in ordinary files, and a word for the rest.
    let shown = page.scopeReferences(false);
    assert.deepEqual(shown.rows.map(row => row.source), Array.from({length: 20}, (_, position) => "kept" + (44 - position)));
    assert.equal(shown.rest, "The first 20 of 45 pairs are listed, those with the most references in ordinary files. Show all 45");
    assert.match(shown.lead, /^45 kept capabilities reference 1 capability outside the selection/);
    // A row offers its places and has made none of their lines: they are made when the list is opened, once.
    assert.deepEqual([shown.rows[0].offered, shown.rows[0].places], ["45 places", []]);
    assert.equal(section.querySelectorAll(".relation-sites li").length, 0);
    const first = section.querySelector(".relation-sites");
    first.open = true; first.dispatch("toggle"); first.dispatch("toggle");
    assert.deepEqual(section.querySelectorAll(".relation-sites li").map(line => line.textContent), ["kept44.py:1 calls -> gone.py (run)"]);
    assert.equal(first.querySelector("p").textContent, "44 more are not listed here. The binding report beside the index has them.");
    assert.equal(first.elements.length, 3, "opened twice, made once");
    // All of them when a person asks, and the first again.
    section.querySelector(".scope-references-rest button").click();
    shown = page.scopeReferences(false);
    assert.deepEqual([shown.rows.length, shown.rest], [45, "All 45 pairs are listed. Show the first 20"]);
    section.querySelector(".scope-references-rest button").click();
    assert.equal(page.scopeReferences(false).rows.length, 20);
    // 20 or fewer: no such line.
    for (let number = 20; number < 45; number++) page.check("kept" + number, false);
    assert.deepEqual([page.scopeReferences(false).rows.length, page.scopeReferences(false).rest], [20, ""]);
  });
});

test("the places that come late are shown where the page stands, and a service that has none says why", async () => {
  // The answer comes after the page stands: by then a person may have chosen and may be reading a capability.
  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  const page = openPage({plan: scopePlan(), verification: null, execution: API},
    {location: LOCAL.location, fetch: async () => { await waiting; return {body: DETAILS}; }});
  page.check("viz", false);
  assert.equal(Object.hasOwn(page.inspect("core"), "HINTS · INFERRED, MAY BE WRONG"), false);
  assert.deepEqual(page.scopeReferences().rows.map(row => row.offered), ["", ""], "nothing to offer yet");
  release(); await page.settle();
  // Neither inspected again nor chosen again: the page drew what came, for the selection and the capability as they are.
  assert.deepEqual(page.scopeReferences().rows.map(row => [row.source, row.offered]), [["core", "3 places"], ["tools", "1 place"]]);
  page.openPlaces(page.element("detail-content"));
  assert.match(page.inspected()["RELATED CAPABILITIES"], /3 placespkg\/core\.py:111 instantiates -> pkg\/viz\.py \(Visualizer\)/);
  assert.equal(Object.hasOwn(page.inspected(), "HINTS · INFERRED, MAY BE WRONG"), true);
  assert.equal(page.element("understanding-summary").querySelectorAll(".structure-details-note").length, 0);
  // A pair the report lists no place of still says how many references it has, and that they are not listed.
  assert.deepEqual(page.scopeReferences().rows[1].places, []);
  assert.match(page.element("scope-references").textContent, /1 place1 more is not listed here\. The binding report beside the index has it\./);
  // A review that answers and has no report says so on its owner's page, once, in the summary box.
  for (const [reason, said] of [["no_report", "This review found no binding report of its manifest beside the index, so the places of the references are not listed."],
    ["too_large", "The binding report of this manifest is too large to list the places of the references here."]]) {
    const without = openPage({plan: scopePlan(), verification: null, execution: API},
      {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason}})});
    await without.settle();
    assert.deepEqual(without.element("understanding-summary").querySelectorAll(".structure-details-note").map(note => note.textContent), [said]);
    without.check("viz", false);
    assert.deepEqual(without.scopeReferences().rows.map(row => row.offered), ["", ""]);
  }
  // What the report itself left out is said as that.
  const cut = openPage({plan: scopePlan(["viz"]), verification: null, execution: API},
    {location: LOCAL.location, fetch: () => ({body: {...DETAILS, left_out: 41}})});
  await cut.settle();
  assert.match(cut.scopeReferences().rows.map(row => row.source).join() + cut.element("scope-references").textContent,
    /1 more is not listed here\. The binding report beside the index leaves out 41 of this manifest's places itself\./);
});

test("a review on its owner's machine lists the places, the hints under their own heading and the unindexed files", async () => {
  const page = openPage({plan: scopePlan(), verification: null, execution: API}, LOCAL);
  await page.settle();
  assert.deepEqual(page.summary().errors, []);
  assert.deepEqual(page.requests, [{url: "/api/structure", method: "GET"}], "asked once, when the page stands");
  page.view.changeViewMode("tree");
  page.check("viz", false);
  // "file:line kind -> file (symbol)" on the relationship; what the answer leaves out is counted.
  const row = page.scopeReferences().rows[0];
  assert.deepEqual([row.source, row.target, row.places], ["core", "viz",
    ["pkg/core.py:111 instantiates -> pkg/viz.py (Visualizer)", "pkg/core.py:115 instantiates -> pkg/viz.py (Visualizer)"]]);
  assert.deepEqual([page.scopeReferences().rows[1].offered, page.scopeReferences().rows[1].places], ["1 place", []],
    "a pair the answer lists no place of says how many there are");
  const core = page.inspect("core");
  assert.match(core["RELATED CAPABILITIES"], /3 placespkg\/core\.py:111 instantiates -> pkg\/viz\.py \(Visualizer\)pkg\/core\.py:115 instantiates -> pkg\/viz\.py \(Visualizer\)1 more is not listed here\. The binding report beside the index has it\./);
  assert.match(core["RELATED CAPABILITIES"], /1 placepkg\/__init__\.py:3 imports -> pkg\/tools\.py \(helper\)/);
  // A hint pair is never among the relationships: its own heading, with the words that say what it is.
  assert.doesNotMatch(core["RELATED CAPABILITIES"], /Tracker::update|instance-method/);
  assert.equal(core["HINTS · INFERRED, MAY BE WRONG"],
    "Never a dependency, and never a reason to keep or to refuse anything. Read the places before believing one.\n" +
    "ToolsThis capability may reference it: 1 call. Matched by a name or a type, not through an import: inferred, may be wrong." +
    "1 placepkg/core.py:85 calls -> pkg/tools.py (Tracker::update) · instance-method");
  assert.match(page.inspect("tools")["HINTS · INFERRED, MAY BE WRONG"], /CoreIt may reference this capability: 1 call\./);
  assert.equal(Object.hasOwn(page.inspect("viz"), "HINTS · INFERRED, MAY BE WRONG"), false);
  // A hint breaks nothing and marks no line: with tools left out, the list has the fact relations only.
  page.check("tools", false);
  assert.deepEqual(page.scopeReferences().rows.map(row => [row.source, row.target]), [["core", "viz"], ["core", "tools"]]);
  // The files the index has no entry for, by name, where the capability lists its files.
  assert.equal(page.inspect("extra")["FILES · 2"],
    "1 of 2 files indexed · 3 symbols · a file without an index entry has no relationship drawn.\npkg/extra.pyscripts/run.sh · no index entry");
  assert.equal(page.inspect("core")["FILES · 2"], "2 of 2 files indexed · 3 symbols.\npkg/core.pypkg/__init__.py");
  // No view of a symbol: a place is text, and nothing on it can be opened.
  assert.equal(page.element("detail-content").querySelectorAll(".relation-sites button, .relation-sites a").length, 0);
});

test("a public link and a page without its service offer no place, and nothing else of the page changes", async () => {
  const served = [];
  const pages = {
    "a public review": openPage({plan: scopePlan(), verification: null, execution: API},
      {location: {hostname: "review.example.test", protocol: "https:"}, fetch: url => { served.push(url); return {body: DETAILS}; }}),
    "a local review whose service has no such route": openPage({plan: scopePlan(), verification: null, execution: API}, {location: LOCAL.location}),
    "a local review whose service refuses": openPage({plan: scopePlan(), verification: null, execution: API},
      {location: LOCAL.location, fetch: () => ({status: 403, body: {error: "refused"}})}),
    "a local review without a report": openPage({plan: scopePlan(), verification: null, execution: API},
      {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report"}})}),
    "a page opened from a file": openPage({plan: scopePlan(), verification: null}),
  };
  for (const [name, page] of Object.entries(pages)) {
    await page.settle();
    page.check("viz", false);
    assert.deepEqual(page.summary().errors, [], name);
    // The list of what the selection breaks is there, from the counts every page has: without places.
    assert.deepEqual(page.scopeReferences().rows.map(row => [row.source, row.target, row.places]), [["core", "viz", []], ["tools", "viz", []]], name);
    const core = page.inspect("core");
    assert.equal(Object.hasOwn(core, "HINTS · INFERRED, MAY BE WRONG"), false, name);
    assert.doesNotMatch(Object.values(core).join("\n"), /places?pkg|Visualizer|Tracker|instance-method|binding report/, name);
    assert.equal(page.inspect("extra")["FILES · 2"],
      "1 of 2 files indexed · 3 symbols · a file without an index entry has no relationship drawn.\npkg/extra.pyscripts/run.sh", name);
  }
  // The public page did not even ask (its gateway has no such route); the page from a file has nobody to ask.
  assert.deepEqual([served, pages["a public review"].requests, pages["a page opened from a file"].requests], [[], [], []]);
  assert.deepEqual(pages["a local review whose service refuses"].requests, [{url: "/api/structure", method: "GET"}]);
});

// The scope check of the selection a review opened with, as the public view carries it (classes and counts),
// here for scopePlan(["viz"]): the core uses viz, which is left out, and the manifest is not bound.
function scopeProjection(changes = {}, classes = {}) {
  return {schema_version: 1, operation: "scope_check", status: "checked", index: "read", without_index: {missing: [], reduced: []},
    classes: {kept_uses_removed: {pairs: 1, sites: 3}, init_imports_removed_module: {imports: 0}, init_reexports_removed: {pairs: 0},
      runs_at_import: {imports: 0, with_registrations: 0, calls: 0}, undeclared_dependencies: {pairs: 2}, interface_gaps: {capabilities: 0, symbols: 0},
      hints: {pairs: 1, pairs_without_fact: 1}, unreachable_resources: {files: 3, named: 1, named_by_name: 1}, readiness: {status: "run", main: "ready", draft: "ready"},
      bind_missing: {holds: false}, ...classes}, blocking: ["kept_uses_removed"], mode: "block", ...changes};
}
// What the review's own service adds for its page: the findings of the same check (structure_details.scope_findings).
const FINDINGS = {mode: "block", index: "read", classes: {
  kept_uses_removed: {count: 1, entries: [{source: "pkg/core.py", target: "pkg/viz.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 3,
    places: [{line: 103, kind: "imports", name: "pkg.viz import Visualizer"}, {line: 111, kind: "instantiates", name: "Visualizer"}]}]},
  undeclared_dependencies: {count: 2, entries: [{source_capabilities: ["core"], target_capabilities: ["tools"], total: 1,
    places: [{file: "pkg/__init__.py", to: "pkg/tools.py", line: 3, kind: "imports", name: "helper"}]}]},
  hints: {count: 1, entries: [{source: "pkg/core.py", target: "pkg/tools.py", source_capabilities: ["core"], target_capabilities: ["tools"], total: 1,
    places: [{line: 85, kind: "calls", name: "Tracker::update", note: "instance-method"}]}]},
  unreachable_resources: {count: 1, files: 3, entries: [{source: "configs/base.yaml", total: 1, places: [{file: "pkg/core.py", note: "name"}]}]},
  init_imports_removed_module: {count: 0, entries: []}, init_reexports_removed: {count: 0, entries: []}, runs_at_import: {count: 0, entries: []},
  interface_gaps: {count: 0, entries: []}},
  readiness: {status: "run", main: {status: "ready", refuses_submission: false, issues: []}, draft: {status: "ready", refuses_submission: false, issues: []}},
  bind_missing: {holds: false, state: "bound"}};
const scoped = (scope, excluded = ["viz"]) => ({...scopePlan(excluded), scope_check: scope});

test("the page shows the scope check in classes and counts, and its own list closed beside it until the check is of another selection", async () => {
  // A page that may be shared: the classes with their counts and a sentence each. No file, no line, no name.
  const page = openPage({plan: scoped(scopeProjection()), verification: null, execution: API},
    {location: {hostname: "review.example.test", protocol: "https:"}});
  await page.settle();
  assert.deepEqual([page.summary().errors, page.requests], [[], []]);
  const shown = page.scopeCheck();
  assert.equal(shown.heading, "Scope check");
  assert.deepEqual(shown.lines, ["Made from the import table and the structure index, for the selection this page opened with.",
    "This review holds a submission back while a class marked so holds, unless the submission carries a written reason."]);
  assert.deepEqual(shown.rows.map(row => [row.name, row.blocking, row.offered]), [["kept_uses_removed", true, ""], ["undeclared_dependencies", false, ""],
    ["hints", false, ""], ["unreachable_resources", false, ""], ["readiness", false, ""]]);
  assert.equal(shown.rows[0].text, "Kept files that use left-out files. In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). " +
    "The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it. Holds a submission back until a written reason is given.");
  assert.equal(shown.quiet, "Nothing found: whole-module imports of what is left out; re-exports of what is left out; code that runs at import; symbols outside the declared interface.");
  assert.equal(shown.stale, "");
  // The check says what the selection breaks, so the page's own list, which says it in other numbers, does not
  // stand beside it: it is offered closed, for the capabilities (this page has no findings to name them)...
  const own = page.scopeReferences();
  assert.deepEqual([own.folded, own.offeredAs, own.rows.map(row => [row.source, row.target])],
    [true, "By capability, from the structure index's counts: 2 kept capabilities reference 1 left out", [["core", "viz"], ["tools", "viz"]]]);
  assert.equal(page.element("scope-references").querySelector(".scope-own").open, false);
  // ...until the selection is another one than the check's: then the check is marked as the opening selection's,
  // and the page's own list, which follows the choices, stands open.
  page.check("tools", false);
  assert.equal(page.scopeCheck().stale, "You changed the selection. The check is of the selection this page opened with; a submission makes it again " +
    "for what it sends. The list after it is the page's own, from the structure index's counts, for the selection as it is now.");
  assert.deepEqual([page.scopeReferences().folded, page.scopeReferences().rows.map(row => [row.source, row.target])], [false, [["core", "viz"], ["core", "tools"]]]);
  page.check("tools", true);
  assert.deepEqual([page.scopeCheck().stale, page.scopeReferences().folded], ["", true]);
  // A person who opened the closed list finds it open after the next choice that leaves it closed by default.
  const folded = page.element("scope-references").querySelector(".scope-own");
  folded.open = true; folded.dispatch("toggle");
  page.check("tools", false); page.check("tools", true);
  assert.equal(page.element("scope-references").querySelector(".scope-own").open, true);
  // A change that leaves nothing broken says only that the check is of another selection.
  page.check("viz", true);
  assert.equal(page.scopeCheck().stale, "You changed the selection. The check is of the selection this page opened with; a submission makes it again for what it sends.");
  // The section ends with what the check cannot say: one line, after the classes, on a page that may be shared too.
  assert.equal(shown.limit, "The check reads imports and references only, so passing it is necessary and not sufficient: a selection that passes can still fail when its job freezes the contract.");
  // What the switch says: a review that only reports, and a page that is no review.
  const reports = openPage({plan: scoped(scopeProjection({mode: "report"})), verification: null}).scopeCheck();
  assert.equal(reports.lines[1], "This review reports only: it refuses no submission for the check.");
  assert.deepEqual([reports.rows[0].blocking, /Reported only: this review refuses no submission for it\.$/.test(reports.rows[0].text)], [false, true]);
  const plain = openPage({plan: scoped(scopeProjection({mode: undefined})), verification: null}).scopeCheck();
  assert.deepEqual([plain.lines.length, /A review that blocks holds a submission back for this\.$/.test(plain.rows[0].text)], [1, true]);
  // Without an index, and a check that could not be made: said, and the page's own list stands for the latter.
  const without = openPage({plan: scoped(scopeProjection({index: "none", without_index: {missing: ["runs_at_import", "interface_gaps", "hints"],
    reduced: ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "undeclared_dependencies"]}})), verification: null}).scopeCheck();
  assert.match(without.lines[0], /^Made from the import table alone, for the selection this page opened with: no structure index was found\. Not checked without an index: code that runs at import; symbols outside the declared interface; hints\. Checked with less: /);
  assert.match(without.limit, /^The check reads imports and references only, so passing it is necessary and not sufficient: /);
  assert.deepEqual(without.rows.map(row => row.name), ["kept_uses_removed", "undeclared_dependencies", "unreachable_resources", "readiness"]);
  // A check made from the import table alone does not stand in for the list made from the index: that list stands.
  const beside = openPage({plan: scoped(scopeProjection({index: "none", without_index: {missing: ["hints"], reduced: ["kept_uses_removed"]}})), verification: null});
  assert.deepEqual([beside.scopeReferences().folded, beside.scopeReferences().rows.length, beside.scopeCheck().stale], [false, 2, ""]);
  // A class this page does not know (a later version's report, a page opened from a file) is not named and breaks nothing.
  const later = openPage({plan: scoped(scopeProjection({index: "none", without_index: {missing: ["hints", "made_up_class"], reduced: ["another_class", 7]}},
    {made_up_class: {pairs: 3}})), verification: null});
  assert.deepEqual([later.summary().errors, later.scopeCheck().rows.map(row => row.name)], [[], ["kept_uses_removed", "undeclared_dependencies", "unreachable_resources", "readiness"]]);
  assert.match(later.scopeCheck().lines[0], /Not checked without an index: hints\.$/);
  const failed = openPage({plan: scoped({schema_version: 1, operation: "scope_check", status: "unavailable"}), verification: null});
  assert.deepEqual([failed.scopeCheck().lines, failed.scopeCheck().rows, failed.scopeCheck().limit], [["The scope check could not be made for the selection this page opened with."], [], ""]);
  assert.deepEqual(failed.scopeReferences().rows.map(row => row.source), ["core", "tools"]);
  // No check, no block of it: the section is the page's own list, or hidden; and a report has neither.
  assert.equal(openPage({plan: scopePlan(["viz"]), verification: null}).scopeCheck(), null);
  assert.equal(openPage({plan: scoped(scopeProjection()), verification: null, report: {}}).element("scope-references").hidden, true);
  // A manifest that is bound to no index has no relationships to draw, and its check all the same.
  const unbound = scoped(scopeProjection({}, {bind_missing: {holds: true}}));
  delete unbound.understanding; delete unbound.manifest.understanding;
  const bare = openPage({plan: unbound, verification: null});
  assert.deepEqual([bare.summary().graphControlsShown, bare.scopeCheck().rows.at(-1).name, bare.scopeCheck().rows.at(-1).blocking], [false, "bind_missing", true]);
});

test("a review on its owner's machine lists the findings of the scope check, and a public page has none of them", async () => {
  const answer = {schema_version: 1, available: false, reason: "no_report", scope_check: FINDINGS};
  const page = openPage({plan: scoped(scopeProjection()), verification: null, execution: API}, {location: LOCAL.location, fetch: () => ({body: answer})});
  assert.deepEqual(page.scopeCheck(false).rows.map(row => row.offered), ["", "", "", "", ""], "nothing to offer before the service answered");
  await page.settle();
  assert.deepEqual(page.summary().errors, []);
  assert.deepEqual(page.requests, [{url: "/api/structure", method: "GET"}]);
  // The findings name the files and the capabilities: the page's own list is left out.
  assert.deepEqual([page.scopeReferences().rows, page.element("scope-references").querySelectorAll(".scope-own").length], [[], 0]);
  // Offered as lists a person opens; their lines are made then.
  const closed = page.scopeCheck(false);
  assert.deepEqual(closed.rows.map(row => [row.name, row.offered, row.findings.length]), [["kept_uses_removed", "1 finding", 0], ["undeclared_dependencies", "2 findings", 0],
    ["hints", "1 finding", 0], ["unreachable_resources", "1 finding", 0], ["readiness", "", 0]]);
  const opened = page.scopeCheck();
  assert.deepEqual(opened.rows.map(row => row.findings), [
    ["pkg/core.py -> pkg/viz.py [Core -> Viz]line 103 imports pkg.viz import Visualizerline 111 instantiates Visualizer1 more is counted and not listed."],
    ["Core -> Toolspkg/__init__.py:3 imports helper -> pkg/tools.py"],
    ["pkg/core.py -> pkg/tools.py [Core -> Tools]line 85 calls Tracker::update (instance-method)"],
    ["configs/base.yamlnamed in pkg/core.py (by its full name)"], []]);
  assert.match(page.element("scope-references").querySelector('[data-class="undeclared_dependencies"]').textContent, /1 more finding is in the review's own record of the check\.$/);
  // The section is drawn again with every choice: the lists a person opened stay open, and one that is closed
  // again stays closed.
  page.check("tools", false);
  assert.deepEqual(page.scopeCheck(false).rows.map(row => row.findings.length), [1, 1, 1, 1, 0]);
  const hints = page.element("scope-references").querySelector('[data-class="hints"] .scope-findings');
  hints.open = false; hints.dispatch("toggle");
  page.check("tools", true);
  assert.deepEqual(page.scopeCheck(false).rows.map(row => [row.name, row.findings.length]),
    [["kept_uses_removed", 1], ["undeclared_dependencies", 1], ["hints", 0], ["unreachable_resources", 1], ["readiness", 0]]);
  // The same answer told that this review has no binding report: said once, where the structure index is summarized.
  assert.equal(page.element("understanding-summary").querySelectorAll(".structure-details-note").length, 1);
  // A manifest bound to no index: the page asks all the same, for the check's findings.
  const unbound = scoped(scopeProjection());
  delete unbound.understanding; delete unbound.manifest.understanding;
  const bare = openPage({plan: unbound, verification: null, execution: API},
    {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_block", scope_check: FINDINGS}})});
  await bare.settle();
  assert.deepEqual([bare.requests.length, bare.scopeCheck(false).rows[0].offered], [1, "1 finding"]);
  // A public link, a page from a file and a service that has no findings: classes and counts, and nothing to open.
  for (const [name, options] of [["a public review", {location: {hostname: "review.example.test", protocol: "https:"}, fetch: () => ({body: answer})}],
    ["a local review without findings", {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report"}})}],
    ["a local review whose service refuses", {location: LOCAL.location, fetch: () => ({status: 403, body: {error: "refused"}})}], ["a page from a file", {}]]) {
    const other = openPage({plan: scoped(scopeProjection()), verification: null, ...(name === "a page from a file" ? {} : {execution: API})}, options);
    await other.settle();
    const check = other.scopeCheck();
    assert.deepEqual([check.rows.map(row => row.offered).join(""), check.rows.length], ["", 5], name);
    assert.doesNotMatch(other.element("scope-references").textContent, /pkg\/core\.py|Visualizer|Tracker|configs\/base\.yaml|line 103/, name);
  }
});

test("the page counts the guarded pairs apart, and the owner's list marks a guarded finding and what the check says of an import and of a pair", async () => {
  const guard = "an import the kept code is written to do without (under TYPE_CHECKING, or in a try that catches the failed import)";
  const publicPage = {location: {hostname: "review.example.test", protocol: "https:"}};
  // A page that may be shared has the count and nothing else. Both kinds: the pairs that count, what the switch
  // does with them, then the guarded ones, which hold nothing back.
  const both = openPage({plan: scoped(scopeProjection({}, {kept_uses_removed: {pairs: 1, guarded_pairs: 2, sites: 3}})), verification: null, execution: API}, publicPage);
  await both.settle();
  assert.deepEqual([both.summary().errors, both.requests], [[], []]);
  assert.equal(both.scopeCheck().rows[0].text, "Kept files that use left-out files. In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). " +
    "The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it. Holds a submission back until a written reason is given. " +
    "In 2 more pairs every use goes through " + guard + ": no submission is held back for them.");
  assert.equal(both.scopeCheck().rows[0].blocking, true);
  // Before: a check with guarded pairs alone read "Nothing found: kept files that use left-out files".
  const alone = openPage({plan: scoped(scopeProjection({blocking: []}, {kept_uses_removed: {pairs: 0, guarded_pairs: 1, sites: 0}})), verification: null, execution: API}, publicPage);
  await alone.settle();
  const quiet = alone.scopeCheck();
  assert.deepEqual([quiet.rows[0].name, quiet.rows[0].blocking, quiet.rows[0].text], ["kept_uses_removed", false,
    "Kept files that use left-out files. In 1 pair of files, a kept file uses a file that only left-out capabilities own, and every such use goes through " + guard +
    ". No submission is held back for it."]);
  assert.equal(quiet.quiet, "Nothing found: whole-module imports of what is left out; re-exports of what is left out; code that runs at import; symbols outside the declared interface.");
  // The review's own page on its owner's machine: the findings say which are guarded and how each place is, how
  // a module that runs code is imported, and what a declared dependency would do to a pair.
  const marked = {...FINDINGS, classes: {...FINDINGS.classes,
    kept_uses_removed: {count: 3, guarded: 2, entries: [FINDINGS.classes.kept_uses_removed.entries[0],
      {source: "pkg/core.py", target: "pkg/fancy.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 2, guarded: true,
        places: [{line: 3, kind: "imports", name: ".fancy", guarded: "import_error"}, {line: 24, kind: "calls", name: "go", guarded: "import_error"}]},
      {source: "pkg/core.py", target: "pkg/types.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 1, guarded: true,
        places: [{line: 7, kind: "imports", name: ".types", guarded: "type_checking"}]}]},
    runs_at_import: {count: 1, entries: [{source: "pkg/__init__.py", target: "pkg/viz.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 1, registrations: 1,
      form: "names", places: [{file: "pkg/viz.py", line: 9, name: "REGISTRY.register", note: "registration"}]}]},
    undeclared_dependencies: {count: 2, entries: [{...FINDINGS.classes.undeclared_dependencies.entries[0], init_only: true},
      {source_capabilities: ["tools"], target_capabilities: ["core"], total: 1, mutual: true, places: [{file: "pkg/tools.py", to: "pkg/core.py", line: 2, kind: "imports", name: "run"}]}]}}};
  const classes = {kept_uses_removed: {pairs: 1, guarded_pairs: 2, sites: 3}, runs_at_import: {imports: 1, with_registrations: 1, calls: 1}};
  const page = openPage({plan: scoped(scopeProjection({}, classes)), verification: null, execution: API},
    {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report", scope_check: marked}})});
  await page.settle();
  assert.deepEqual(page.summary().errors, []);
  const rows = Object.fromEntries(page.scopeCheck().rows.map(row => [row.name, row]));
  assert.deepEqual([rows.kept_uses_removed.offered, rows.kept_uses_removed.findings], ["3 findings, 2 of them guarded", [
    "pkg/core.py -> pkg/viz.py [Core -> Viz]line 103 imports pkg.viz import Visualizerline 111 instantiates Visualizer1 more is counted and not listed.",
    "pkg/core.py -> pkg/fancy.py [Core -> Viz] (guarded: holds no submission back)line 3 imports .fancy (in a try that catches the failed import)" +
      "line 24 calls go (its import is in a try that catches the failed import)",
    "pkg/core.py -> pkg/types.py [Core -> Viz] (guarded: holds no submission back)line 7 imports .types (under TYPE_CHECKING)"]]);
  assert.deepEqual(rows.runs_at_import.findings, ["pkg/__init__.py -> pkg/viz.py [Core -> Viz] (imported by names)pkg/viz.py:9 REGISTRY.register (registers something)"]);
  assert.deepEqual(rows.undeclared_dependencies.findings, [
    "Core -> Tools (only a re-export in an __init__.py: no dependency to declare)pkg/__init__.py:3 imports helper -> pkg/tools.py",
    "Tools -> Core (listed both ways: not to be declared in both directions)pkg/tools.py:2 imports run -> pkg/core.py"]);
  // Guarded findings alone: the row and its list all the same, and the list says that all of them are.
  const only = {...FINDINGS, classes: {...FINDINGS.classes, kept_uses_removed: {count: 2, guarded: 2, entries: marked.classes.kept_uses_removed.entries.slice(1)}}};
  for (const [guarded, offered] of [[2, "2 findings, all guarded"], [1, "1 finding, guarded"]]) {
    const held = {...only.classes.kept_uses_removed, count: guarded, guarded, entries: only.classes.kept_uses_removed.entries.slice(0, guarded)};
    const owner = openPage({plan: scoped(scopeProjection({blocking: []}, {kept_uses_removed: {pairs: 0, guarded_pairs: guarded, sites: 0}})), verification: null, execution: API},
      {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report", scope_check: {...only, classes: {...only.classes, kept_uses_removed: held}}}})});
    await owner.settle();
    assert.deepEqual([owner.scopeCheck().rows[0].name, owner.scopeCheck().rows[0].offered, owner.scopeCheck().rows[0].blocking], ["kept_uses_removed", offered, false]);
  }
  // A list that was cut (the service lists the first findings and counts them all) says the service's number of
  // guarded findings, not the number among those listed.
  for (const [count, guarded, offered] of [[60, 60, "60 findings, all guarded"], [60, 35, "60 findings, 35 of them guarded"]]) {
    const held = {count, guarded, entries: marked.classes.kept_uses_removed.entries};
    const owner = openPage({plan: scoped(scopeProjection({}, {kept_uses_removed: {pairs: count - guarded, guarded_pairs: guarded, sites: 0}})), verification: null, execution: API},
      {location: LOCAL.location, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report", scope_check: {...marked, classes: {...marked.classes, kept_uses_removed: held}}}})});
    await owner.settle();
    assert.equal(owner.scopeCheck().rows[0].offered, offered);  // opened: the list's last line is made then
    assert.match(owner.element("scope-references").querySelector('[data-class="kept_uses_removed"]').textContent, /57 more findings are in the review's own record of the check\.$/);
  }
  // A visitor of the same review is given the count and none of it: no file, no line, no name, no word of a mark.
  const visitor = openPage({plan: scoped(scopeProjection({}, classes)), verification: null, execution: API},
    {...publicPage, fetch: () => ({body: {schema_version: 1, available: false, reason: "no_report", scope_check: marked}})});
  await visitor.settle();
  assert.deepEqual([visitor.requests, visitor.scopeCheck().rows.map(row => row.offered).join("")], [[], ""]);
  assert.doesNotMatch(visitor.element("scope-references").textContent, /pkg\/fancy\.py|pkg\/types\.py|line 24|REGISTRY|imported by names|listed both ways|guarded:/);
});

test("a refused submission says in the page's words what holds it back, and asks for the reason", async () => {
  // The service refuses for its scope check (HTTP 422, with the check in classes and counts) and starts the
  // same selection once a reason comes with it.
  const sent = [];
  const refusal = {code: "scope_check_blocked", error: "The scope check refuses this selection: 1 kept file uses a file that only removed capabilities own (kept_uses_removed).",
    scope_check: scopeProjection({}, {bind_missing: {holds: true}})};
  const page = openPage({plan: scoped(scopeProjection()), verification: null, execution: API}, {location: LOCAL.location,
    fetch: (url, init) => { if (url !== "/api/jobs") return null; sent.push(JSON.parse(init.body));
      return sent.at(-1).scope_reason ? {status: 202, body: {job_id: "a".repeat(32), status_url: "/api/jobs/" + "a".repeat(32)}} : {status: 422, body: refusal}; }});
  await page.settle();
  const button = page.element("submit-button"), panel = page.element("execution-panel");
  assert.deepEqual([button.textContent, button.disabled, panel.hidden], ["Submit & start", false, true]);
  assert.equal(panel.querySelectorAll(".execution-reason").length, 0, "nothing asks for a reason before the service refused");
  button.click(); await page.settle();
  assert.deepEqual([button.textContent, button.disabled], ["Submit with this reason", true]);
  assert.equal(panel.querySelector("h2").textContent, "The scope check holds this selection back");
  assert.deepEqual(panel.querySelectorAll(".execution-holds li").map(line => line.textContent), [
    "In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it.",
    "The manifest could be bound to the structure index and is not."]);
  assert.doesNotMatch(panel.textContent, /kept_uses_removed|scope_reason/, "the service's code words are not the page's");
  const field = panel.querySelector(".execution-reason");
  assert.equal(panel.querySelector(".execution-reason-label").textContent, "Why this selection should start as it is");
  field.value = "The visualizer is not needed in this edition."; field.dispatch("input");
  assert.equal(button.disabled, false);
  button.click(); await page.settle();
  assert.deepEqual(sent.map(body => body.scope_reason), [undefined, "The visualizer is not needed in this edition."]);
  assert.deepEqual([sent[0].excluded, sent[1].excluded], [["viz"], ["viz"]]);
  assert.notEqual(button.textContent, "Submit with this reason");
  assert.equal(panel.querySelectorAll(".execution-reason").length, 0);
});

test("a contract that was proposed without evidence says so beside its entries, and no other does", () => {
  // Where nothing shows which names of a package its users rely on, a conversion lists the names its modules
  // define, and writes them into the manifest only when it is asked to. The page marks such a contract, so that
  // the owner can tell its entries from the ones a test, an __all__ or a check showed.
  const marked = plan(null);
  marked.capabilities = marked.capabilities.map(node =>
    node.id === "core" ? {...node, surface: "external", interface: ["Public callable pkg.core.read(key)"], interface_proposed: true}
    : node.id === "extra" ? {...node, surface: "external", interface: ["Public callable pkg.extra.export(value)"]}
    : {...node, surface: "internal"});
  const page = openPage({plan: marked, verification: null});
  const proposed = page.inspect("core")["EXTERNAL CONTRACT"], shown = page.inspect("extra")["EXTERNAL CONTRACT"];
  assert.match(proposed, /These entries are a proposal without evidence: .*Helper functions may be among them\./);
  assert.match(proposed, /Public callable pkg\.core\.read\(key\)$/);
  assert.doesNotMatch(shown, /proposal without evidence/);
  assert.match(shown, /Public callable pkg\.extra\.export\(value\)$/);
  assert.doesNotMatch(page.inspect("tools")["EXTERNAL CONTRACT"], /proposal without evidence/);
  // The badges of the capability that is inspected say it too.
  const badges = id => { page.inspect(id); return page.element("detail-badges").textContent; };
  assert.match(badges("core"), /External contract \(proposed\)/);
  assert.match(badges("extra"), /External contract$/);
  assert.match(badges("tools"), /Internal$/);
});
