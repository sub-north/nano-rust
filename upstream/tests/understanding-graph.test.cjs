// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const graph = require("../src/nanolize/assets/understanding-graph.js");
const planner = require("../src/nanolize/assets/planner.js");

function fixture() {
  return {capabilities: [
    {id: "root", label: "Core", parent: null, required: true, files: ["startup"], depends_on: []},
    {id: "a", label: "Flow A", parent: "root", files: ["a", "shared", "shared"], depends_on: ["b"]},
    {id: "b", label: "Flow B", parent: "root", files: ["b", "shared"], depends_on: ["a"]},
    {id: "c", label: "Optional C", parent: "root", files: ["c"], depends_on: [],
      features: [{label: "Read-only step"}]}
  ], inventory: {startup: {lines: 5}, a: {lines: 10}, b: {lines: 20}, shared: {lines: 30}, c: {lines: 40}},
  protected_files: [], baseline: {source_lines: 105}, retain_percent: 50, manifest: {checks: []},
  mode: "rewrite", scope_policy: "explicit"};
}

test("imported associations cannot invent capabilities or authorize dependency constraints", () => {
  const plan = fixture(), before = JSON.stringify(plan);
  const relationships = graph.relations(plan.capabilities, {relations: [
    {source: "a", target: "b", kind: "depends_on", evidence: "owner"},
    {source: "c", target: "a", kind: "depends_on", evidence: "inferred"},
    {source: "a", target: "c", kind: "related"},
    {source: "a", target: "secret/file.py", kind: "related"},
    {source: "a", target: "a", kind: "related"},
    {source: "a", target: "b", kind: "calls"}
  ]});
  assert.equal(relationships.filter(edge => edge.source === "a" && edge.target === "b" && edge.kind === "depends_on").length, 1);
  assert(relationships.find(edge => edge.source === "c" && edge.target === "a").advisory);
  assert(!relationships.some(edge => edge.target === "secret/file.py" || edge.source === edge.target || edge.kind === "calls"));
  assert.equal(JSON.stringify(plan), before);
  assert.deepEqual(planner.planCapabilities(plan, {locked: ["c"]}).locked, ["c"]);
});

test("dependency cycles and wide functional levels have finite nonoverlapping layout", () => {
  const capabilities = fixture().capabilities;
  for (let index = 0; index < 120; index++) capabilities.push({id: "flow-" + index,
    label: "Flow " + index, parent: index % 3 === 0 ? "a" : "root", depends_on: ["b"]});
  const edges = graph.relations(capabilities, {});
  const result = graph.layoutGraph(capabilities, edges);
  assert.equal(result.nodes.length, capabilities.length);
  assert.deepEqual(result, graph.layoutGraph([...capabilities].reverse(), edges));
  const root = result.nodes.find(node => node.id === "root");
  assert(result.nodes.every(node => node.id === "root" || node.y > root.y));
  for (let i = 0; i < result.nodes.length; i++) {
    const a = result.nodes[i];
    assert([a.x, a.y, a.width, a.height].every(Number.isFinite));
    for (const b of result.nodes.slice(i + 1)) assert(a.x + a.width <= b.x || b.x + b.width <= a.x ||
      a.y + a.height <= b.y || b.y + b.height <= a.y, "Cards overlap: " + a.id + ", " + b.id);
  }
  assert(result.links.every(edge => !/NaN|Infinity/.test(edge.path)));
  assert(result.links.some(edge => edge.source === "a" && edge.target === "b"));
  assert(result.links.some(edge => edge.source === "b" && edge.target === "a"));
  assert(result.width < 1800, "Broad functional graphs should wrap, not create a huge single row");
});

test("filtering relationships and changing scope leave stable layout and the source contract intact", () => {
  const plan = fixture(), edges = graph.relations(plan.capabilities, {}), before = JSON.stringify(plan);
  const full = graph.layoutGraph(plan.capabilities, edges);
  const subset = graph.layoutGraph(plan.capabilities.filter(node => node.id !== "c"), edges);
  assert(subset.links.every(edge => edge.source !== "c" && edge.target !== "c"));
  planner.planCapabilities(plan, {retainPercent: 1, excluded: ["c"]});
  assert.deepEqual(graph.layoutGraph(plan.capabilities, edges), full);
  assert.equal(JSON.stringify(plan), before);
});

test("source footprint deduplicates shared files and distinguishes protected lines", () => {
  const plan = fixture();
  assert.deepEqual(graph.sourceCost(plan, "a"), {mapped: 40, unique: 10, shared: 30, protected: 0});
  plan.protected_files.push("shared");
  assert.deepEqual(graph.sourceCost(plan, "a"), {mapped: 40, unique: 10, shared: 0, protected: 30});
  // Counted in tokens, a file without a count makes the cost unknown, unless its owner carries it: then it costs nothing.
  const files = plan.capabilities.find(node => node.id === "a").files, [first, ...rest] = files;
  plan.size_measurement = {metric: "tokens", inventory: Object.fromEntries(rest.map(file => [file, {tokens: 5}]))};
  assert.equal(graph.sourceCost(plan, "a").mapped, null);
  plan.size_measurement.excluded_files = {[first]: {category: "carried", sha256: "0".repeat(64), bytes: 9}};
  assert.equal(graph.sourceCost(plan, "a").mapped, 5 * new Set(rest).size);
  // How many of its files are kept so is counted, for the page to say beside a footprint that leaves them out.
  assert.equal(graph.sourceCost(plan, "a").carried, 1);
  assert.match(graph.retentionReason(plan, ["root", "a", "b"], [], "b"), /Required by retained capabilities: Flow A/);
  assert.match(graph.retentionReason(plan, ["root", "a", "b"], ["b"], "b"), /pinned/);
  assert.match(graph.retentionReason(plan, ["root"], [], "a"), /Outside/);
});

test("relationship display modes retain containment and never change planning or node positions", () => {
  const plan = fixture(), edges = graph.relations(plan.capabilities, {relations: [
    {source: "a", target: "c", kind: "related"},
    {source: "c", target: "b", kind: "depends_on", evidence: "inferred"},
    {source: "b", target: "c", kind: "tested_by"}
  ]});
  const before = JSON.stringify(plan), planned = planner.planCapabilities(plan), full = graph.layoutGraph(plan.capabilities, edges);
  const selected = graph.visibleRelations(edges, "selected", "a");
  assert(selected.every(edge => edge.kind === "hierarchy" || edge.source === "a" || edge.target === "a"));
  assert.equal(selected.filter(edge => edge.kind === "hierarchy").length, 3);
  assert(selected.some(edge => edge.kind === "related"));
  assert(!selected.some(edge => edge.kind === "tested_by"));
  const required = graph.visibleRelations(edges, "required", "c");
  assert.equal(required.length, 5);
  assert(required.every(edge => edge.kind === "hierarchy" || edge.kind === "depends_on" && !edge.advisory));
  assert.deepEqual(graph.visibleRelations(edges, "all", "root"), edges);
  for (const mode of ["selected", "required", "all"]) {
    assert.deepEqual(graph.layoutGraph(plan.capabilities, graph.visibleRelations(edges, mode, "a")).nodes, full.nodes);
    assert.deepEqual(planner.planCapabilities(plan), planned);
  }
  assert.equal(JSON.stringify(plan), before);
});

test("evidence tags survive relationship aggregation without creating retention requirements", () => {
  const plan = fixture(), before = planner.planCapabilities(plan);
  const metadata = {schema_version: 2, provider: "codegraph", relations: [
    {source: "a", target: "c", kind: "related", evidence: "extracted"},
    {source: "a", target: "c", kind: "related", evidence: "inferred"},
    {source: "a", target: "c", kind: "related", evidence: "ambiguous"},
    {source: "c", target: "a", kind: "depends_on", evidence: "extracted"}
  ]};
  const edges = graph.relations(plan.capabilities, metadata);
  const related = edges.filter(edge => edge.source === "a" && edge.target === "c");
  assert.equal(related.length, 1, "A capability link can summarize multiple source relationships");
  assert.equal(graph.evidenceSummary(related[0]), "Ambiguous · Structure index · Inferred");
  assert.deepEqual(edges, graph.relations(plan.capabilities, {...metadata, relations: [...metadata.relations].reverse()}));
  const inferredRequirement = edges.find(edge => edge.source === "c" && edge.target === "a");
  assert(inferredRequirement.advisory, "Even a reference the index resolved cannot invent a declared dependency");
  assert(!graph.visibleRelations(edges, "required", "c").includes(inferredRequirement));
  plan.understanding = metadata;
  assert.deepEqual(planner.planCapabilities(plan), before);
  assert.equal(graph.evidenceSummary({evidence: "<script>"}), "Relationship hint");
  assert.equal(graph.evidenceSummary({evidence: "manifest"}), "Manifest");
});

// A block of schema_version 2 as the public projection writes it (public_view._public_understanding).
function block() {
  return {schema_version: 2, provider: "codegraph", review_status: "owner_reviewed", behavior_verified: false,
    tool: {version: "1.6.4"},
    nodes: [{capability_id: "root", kind: "capability", files: 1, indexed_files: 1, symbols: 4},
      {capability_id: "a", kind: "capability", files: 2, indexed_files: 2, symbols: 9},
      {capability_id: "b", kind: "capability", files: 2, indexed_files: 1, symbols: 1},
      {capability_id: "c", kind: "capability", files: 1, indexed_files: 0, symbols: 0}],
    relations: [
      {source: "a", target: "b", kind: "related", evidence: "extracted", counts: {imports: 4, calls: 2, instantiates: 1}, from_init: 1, modules: 2},
      {source: "c", target: "root", kind: "related", evidence: "extracted", counts: {extends: 1}, from_init: 0, modules: 0}],
    coverage: {source_files: 5, mapped_source_files: 5, unmapped_source_files: 0, unindexed_source_files: 2},
    diagnostic_count: 1};
}

test("the relationship view is on for a plan with a block, and never by the provider's name", () => {
  // viewer.js asked `provider === "graphify"`: a block of any other provider turned the graph view, the summary
  // and the submit gate off without a word (tests/viewer-understanding.test.cjs runs the page itself).
  assert.equal(graph.blockState(block()), "current");
  assert.equal(graph.blockState({...block(), provider: "another-index"}), "current");
  assert.equal(graph.blockState({schema_version: 3, relations: []}), "current", "a later block is still a block");
  for (const none of [undefined, null, "codegraph", 2, []]) assert.equal(graph.blockState(none), "none");
  // What an earlier version wrote, and what the public projection leaves of it.
  assert.equal(graph.blockState({schema_version: 1, provider: "graphify", review_status: "owner_reviewed", relations: []}), "earlier");
  assert.equal(graph.blockState({schema_version: 1, earlier_version: true}), "earlier");
  assert.equal(graph.blockState({provider: "graphify", relations: []}), "earlier", "the earlier tool's block, whatever its version says");
  assert.equal(graph.blockState({schema_version: 2, provider: "graphify"}), "earlier");
  const viewer = require("node:fs").readFileSync(require("node:path").join(__dirname, "../src/nanolize/assets/viewer.js"), "utf8");
  assert.match(viewer, /const hasUnderstanding = blockState === "current";/);
  assert.doesNotMatch(viewer, /provider\s*[!=]==/, "the page compares a provider's name again");
});

test("what the index counted for a relationship travels with its edge", () => {
  // relations() built every edge anew from four keys, so the counts never reached the drawing code.
  const plan = fixture(), metadata = block(), snapshot = JSON.stringify(metadata);
  const edges = graph.relations(plan.capabilities, metadata);
  const related = edges.find(edge => edge.source === "a" && edge.target === "b" && edge.kind === "related");
  assert.deepEqual([related.counts, related.references, related.from_init, related.modules],
    [{imports: 4, calls: 2, instantiates: 1}, 7, 1, 2]);
  assert.equal(graph.countSummary(related), "4 imports · 2 calls · 1 instantiation");
  assert.equal(graph.originSummary(related), "1 written in an __init__.py · 2 whole-module imports");
  assert.equal(graph.countSummary(edges.find(edge => edge.source === "c" && edge.kind === "related")), "1 inheritance");
  // The manifest's own edges carry no count, and say nothing where a count would stand.
  const declared = edges.find(edge => edge.source === "a" && edge.target === "b" && edge.kind === "depends_on");
  assert.deepEqual(["counts", "references", "from_init", "modules"].filter(key => key in declared), []);
  assert.deepEqual([graph.countSummary(declared), graph.originSummary(declared), graph.countSummary(null)], ["", "", ""]);
  // Two records of one pair add up; a count that is no positive whole number, or of no known kind, counts nothing.
  const twice = graph.relations(plan.capabilities, {relations: [
    {source: "a", target: "c", kind: "related", evidence: "extracted", counts: {imports: 1, calls: -3, bogus: 9, decorates: 2.5, references: "7"}, from_init: 1, modules: 0},
    {source: "a", target: "c", kind: "related", evidence: "extracted", counts: {imports: 2, decorates: 1}, from_init: "x", modules: 1}]})
    .find(edge => edge.kind === "related");
  assert.deepEqual([twice.counts, twice.references, twice.from_init, twice.modules], [{imports: 3, decorates: 1}, 4, 1, 1]);
  assert.equal(graph.countSummary(twice), "3 imports · 1 decorator use");
  assert.equal(JSON.stringify(metadata), snapshot, "drawing leaves the block as it was");
  // A block that a page holds unchecked may have anything where its relations belong: the manifest's own edges stay.
  for (const odd of [{}, 5, "none", null]) assert.equal(graph.relations(plan.capabilities, {relations: odd}).every(edge => edge.evidence === "manifest"), true);
  assert.deepEqual(graph.EDGE_KINDS, ["imports", "calls", "instantiates", "references", "extends", "decorates"]);
});

test("a capability says how many of its files the index holds", () => {
  const metadata = block();
  assert.equal(graph.indexedSummary(metadata, "a"), "2 of 2 files indexed · 9 symbols");
  assert.equal(graph.indexedSummary(metadata, "b"), "1 of 2 files indexed · 1 symbol · a file without an index entry has no relationship drawn");
  assert.equal(graph.indexedSummary(metadata, "c"), "0 of 1 file indexed · 0 symbols · a file without an index entry has no relationship drawn");
  // No node for the capability, no counts, or a group that owns no file: nothing to say.
  for (const absent of [[metadata, "absent"], [null, "a"], [{nodes: "x"}, "a"], [{nodes: [{capability_id: "a", kind: "capability"}]}, "a"],
    [{nodes: [{capability_id: "a", kind: "capability", files: 0, indexed_files: 0, symbols: 0}]}, "a"]])
    assert.equal(graph.indexedSummary(...absent), "");
});

test("the summary names the structure index, never an earlier tool, a community or a draft", () => {
  const shown = graph.blockSummary(block());
  assert.equal(shown.heading, "Structure index");
  assert.deepEqual(shown.badges, ["Bound to the reviewed manifest", "codegraph 1.6.4"]);
  assert.equal(shown.lines[0], "5 / 5 source files mapped · 0 unmapped source files protected · 2 source files without an index entry. Coverage describes mapping, not tested behavior.");
  // A bind always records a diagnostic (what a block is and is not): their number is in the data, not in the text.
  assert.equal(shown.lines.length, 2);
  assert.match(shown.lines[1], /resolved through an import or a file path, counted by kind/);
  assert.match(shown.lines[1], /an empty graph is not proof of independence/);
  assert.match(graph.blockSummary({...block(), coverage: {source_files: 3, mapped_source_files: 2, unmapped_source_files: 1, unindexed_source_files: 0}}).lines[0],
    /^2 \/ 3 source files mapped · 1 unmapped source file protected · 0 source files without an index entry\./);
  assert.equal(graph.blockSummary(null), null);
  const earlier = graph.blockSummary({schema_version: 1, provider: "graphify", graphify_version: "0.9.111", review_status: "draft"});
  assert.deepEqual([earlier.heading, earlier.badges], ["Structure index", ["Written by an earlier version"]]);
  assert.match(earlier.lines.join(" "), /written by an earlier version of nanolize\. It is not shown\. To see how the capabilities relate, remove that block from the manifest, bind the manifest to a structure index and plan it again\.$/);
  for (const text of [shown, earlier].map(item => JSON.stringify(item)))
    assert.doesNotMatch(text, /graphify|communit|draft|0\.9\.111/i);
});

test("Submit is held back by the block's status and the manifest's checks, as before", () => {
  const checks = {checks: [{name: "core"}]};
  assert.equal(graph.submitGate(block(), checks), null);
  assert.equal(graph.submitGate(block(), {checks: []}).button, "Checks needed");
  assert.equal(graph.submitGate(block(), undefined).button, "Checks needed");
  assert.equal(graph.submitGate({...block(), review_status: "draft"}, checks).button, "Review needed");
  // Whatever the provider is called: the gate is not behind a name either.
  assert.equal(graph.submitGate({...block(), provider: "another-index"}, {checks: []}).button, "Checks needed");
  assert.equal(graph.submitGate({...block(), provider: "another-index"}, checks), null);
  assert.match(graph.submitGate(block(), {}).message, /declares no verification checks/);
  // No block, no gate: a manifest without one starts with or without checks, as it always did. A block of an
  // earlier version is reported by the page and refused by the service, not held back here.
  for (const none of [null, undefined, {schema_version: 1, earlier_version: true}]) assert.equal(graph.submitGate(none, {checks: []}), null);
});

test("what a selection breaks: kept capabilities that reference one left out, ordinary files first", () => {
  const plan = fixture();
  const edges = graph.relations(plan.capabilities, {schema_version: 2, relations: [
    {source: "a", target: "c", kind: "related", evidence: "extracted", counts: {imports: 3}, from_init: 3, modules: 2},
    {source: "b", target: "c", kind: "related", evidence: "extracted", counts: {imports: 1, calls: 2}, from_init: 1, modules: 0},
    {source: "root", target: "c", kind: "related", evidence: "extracted", counts: {instantiates: 5}, from_init: 0, modules: 0},
    {source: "c", target: "a", kind: "related", evidence: "extracted", counts: {calls: 9}, from_init: 0, modules: 0},
    {source: "a", target: "b", kind: "related", evidence: "extracted", counts: {calls: 4}, from_init: 0, modules: 0}]});
  const snapshot = JSON.stringify(edges);
  const rows = graph.brokenReferences(edges, ["root", "a", "b"]);
  // Only kept -> left out; a reference between two kept ones, and one from what is left out, break nothing.
  assert.deepEqual(rows.map(row => [row.source, row.target, row.references, row.ordinary, row.from_init, row.modules]),
    [["root", "c", 5, 5, 0, 0], ["b", "c", 3, 2, 1, 0], ["a", "c", 3, 0, 3, 2]]);
  assert.deepEqual(rows.map(graph.brokenText), [
    "5 instantiations: all in ordinary files",
    "1 import · 2 calls: 2 in ordinary files, 1 written in an __init__.py",
    "3 imports: all written in an __init__.py · 2 whole-module imports"]);
  assert.equal(graph.brokenText({counts: {calls: 1}, references: 1, ordinary: 1, from_init: 0, modules: 0}), "1 call: in an ordinary file");
  assert.equal(graph.brokenText({counts: {imports: 1}, references: 1, ordinary: 0, from_init: 1, modules: 1}),
    "1 import: written in an __init__.py · 1 whole-module import");
  // Everything kept, or nothing related: nothing is broken. A Set and a list of kept ids are the same.
  assert.deepEqual(graph.brokenReferences(edges, ["root", "a", "b", "c"]), []);
  assert.deepEqual(graph.brokenReferences(edges, new Set(["root", "a", "b"])), rows);
  assert.deepEqual(graph.brokenReferences(graph.relations(plan.capabilities, {}), ["root"]), [], "declared edges carry no count and break nothing");
  for (const none of [null, undefined, "edges", [null, {}]]) assert.deepEqual(graph.brokenReferences(none, ["root"]), []);
  // A count that says more than there are references is held to them.
  assert.deepEqual(graph.brokenReferences([{source: "a", target: "c", kind: "related", counts: {calls: 2}, references: 2, from_init: 7, modules: 9}], ["a"])
    .map(row => [row.ordinary, row.from_init, row.modules]), [[0, 2, 2]]);
  // The selection is the planner's: this reads the edges and changes nothing.
  assert.equal(JSON.stringify(edges), snapshot);
});

test("the places of a relationship, the hint pairs and the unindexed files, as a review's service lists them", () => {
  const details = {schema_version: 1, available: true, sites: {
    "a -> b": {total: 5, sites: [{path: "pkg/a.py", line: 12, kind: "calls", to: "pkg/b.py", name: "Name"},
      {path: "pkg/__init__.py", line: 3, kind: "imports", to: "pkg/b.py", module: true},
      {path: "pkg/a.py", line: null, kind: "imports", to: "pkg/b.py", name: "*"}, {path: "pkg/a.py", kind: "extends", to: "pkg/b.py"}, null, {path: 5}]},
    "b -> a": {total: 0, sites: []}},
    hints: {"a -> c": {counts: {calls: 2}, total: 2, sites: [{path: "pkg/a.py", line: 85, kind: "calls", to: "pkg/c.py", name: "T::update", resolved_by: "instance-method"}]},
      "c -> b": {counts: {calls: 1}, sites: []}, "b -> a": {counts: {references: 1}, total: 1, sites: "none"}, "a -> a": {counts: {calls: 1}}, "broken": {}, "a -> b -> c": {}},
    not_indexed: ["scripts/run.sh", 7, null]};
  assert.deepEqual(graph.pairSites(details, "a", "b").sites.map(graph.siteLine), [
    "pkg/a.py:12 calls -> pkg/b.py (Name)", "pkg/__init__.py:3 imports -> pkg/b.py (whole module)",
    "pkg/a.py imports -> pkg/b.py (every name)", "pkg/a.py extends -> pkg/b.py"]);
  // A star import is written as a whole-module import that takes every name: it says the latter.
  assert.equal(graph.siteLine({path: "pkg/a.py", line: 2, kind: "imports", to: "pkg/b.py", module: true, name: "*"}),
    "pkg/a.py:2 imports -> pkg/b.py (every name)");
  assert.equal(graph.pairSites(details, "a", "b").total, 5);
  for (const none of [[details, "b", "a"], [details, "b", "c"], [null, "a", "b"], [{}, "a", "b"], [{available: true, sites: "x"}, "a", "b"],
    [details, "constructor", "x"], [{...details, available: false}, "a", "b"]])
    assert.equal(graph.pairSites(...none), null);
  // A pair has its total whatever is listed of it: fewer places, or none, and the line under the list says
  // where the rest is, as far as that can be said.
  const five = graph.pairSites(details, "a", "b");
  assert.equal(graph.restOfPlaces(details, five), "1 more is not listed here. The binding report beside the index has it.");
  assert.equal(graph.restOfPlaces(details, {total: 9, sites: five.sites}), "5 more are not listed here. The binding report beside the index has them.");
  assert.equal(graph.restOfPlaces({...details, left_out: 41}, {total: 9, sites: five.sites}),
    "5 more are not listed here. The binding report beside the index leaves out 41 of this manifest's places itself.");
  assert.equal(graph.restOfPlaces(details, {total: 4, sites: five.sites}), "");
  assert.deepEqual(graph.pairSites({available: true, sites: {"a -> b": {total: 3, sites: []}}}, "a", "b"), {total: 3, sites: []});
  // The hint pairs of a capability, in either direction, under their own name: never mixed with the relations.
  assert.deepEqual(graph.hintPairs(details, "a").map(hint => [hint.source, hint.target, hint.total, hint.sites.length, graph.countSummary(hint)]),
    [["a", "c", 2, 1, "2 calls"], ["b", "a", 1, 0, "1 reference"]]);
  assert.deepEqual(graph.hintPairs(details, "c").map(hint => [hint.source, hint.target]), [["a", "c"], ["c", "b"]]);
  assert.deepEqual([graph.hintPairs(details, "root"), graph.hintPairs(null, "a"), graph.hintPairs({available: true, hints: []}, "a"),
    graph.hintPairs({...details, available: false}, "a")], [[], [], [], []]);
  assert.deepEqual([...graph.unindexedFiles(details)], ["scripts/run.sh"]);
  assert.deepEqual([[...graph.unindexedFiles(null)], [...graph.unindexedFiles({...details, available: false})]], [[], []]);
});

test("the places are asked for by a review's own page on its owner's machine, and by no other page", async () => {
  const asked = [], details = {schema_version: 1, available: true, sites: {}, hints: {}, not_indexed: []};
  const answer = (status, body) => async (url, init) => { asked.push([url, init.method, init.credentials, init.mode, init.redirect]);
    return {ok: status === 200, status, json: async () => body}; };
  const api = {mode: "api", submit_url: "/api/jobs"}, local = {hostname: "127.0.0.1"};
  assert.deepEqual(await graph.loadDetails(answer(200, details), local, api), details);
  assert.deepEqual(await graph.loadDetails(answer(200, details), {hostname: "localhost"}, api), details);
  assert.deepEqual(asked, Array(2).fill(["/api/structure", "GET", "same-origin", "same-origin", "error"]));
  // No request at all: a public link, a page opened from a file, a page without a service, a report.
  asked.length = 0;
  for (const [location, execution] of [[{hostname: "review.example.test"}, api], [{hostname: ""}, api], [null, api],
    [local, {mode: "portal", portal_url: "https://example.invalid/execute"}], [local, undefined], [local, null]])
    assert.equal(await graph.loadDetails(answer(200, details), location, execution), null);
  assert.equal(await graph.loadDetails(null, local, api), null);
  assert.deepEqual(asked, []);
  // Asked and not given: a route that is not there, a refusal, an answer that is no answer.
  for (const fetcher of [answer(404, {error: "Route not found"}), answer(403, {error: "refused"}), answer(503, {}),
    answer(200, {available: true}), answer(200, null), answer(200, "text"), answer(200, {schema_version: 2, available: true}),
    answer(200, {schema_version: 1, available: false, reason: "made up"}), answer(200, {schema_version: 1, available: false}),
    answer(200, {schema_version: 1, available: "yes"}),
    async () => { throw new Error("offline"); }, async () => ({ok: true, json: async () => { throw new Error("not JSON"); }})])
    assert.equal(await graph.loadDetails(fetcher, local, api), null);
  // A service that answers and lists no place says why, in a word the page knows; the page says it in its own.
  for (const [reason, said] of [["no_report", /found no binding report of its manifest beside the index/], ["no_store", /found no structure index store/],
    ["too_large", /too large to list the places/], ["no_block", /^$/]]) {
    const missing = await graph.loadDetails(answer(200, {schema_version: 1, available: false, reason, path: "/private/store"}), local, api);
    assert.deepEqual(missing, {available: false, reason}, "nothing but the reason is taken");
    assert.match(graph.detailsNote(missing), said);
  }
  assert.deepEqual([graph.detailsNote(details), graph.detailsNote(null), graph.detailsNote({available: false, reason: "made up"})], ["", "", ""]);
});

// A scope check as public_view._public_scope_check publishes it: classes and counts, the sources, the switch.
function scopeProjection(changes = {}) {
  return {schema_version: 1, operation: "scope_check", status: "checked", index: "read", without_index: {missing: [], reduced: []},
    classes: {kept_uses_removed: {pairs: 1, sites: 3}, init_imports_removed_module: {imports: 3}, init_reexports_removed: {pairs: 23},
      runs_at_import: {imports: 2, with_registrations: 2, calls: 8}, undeclared_dependencies: {pairs: 27},
      interface_gaps: {capabilities: 7, symbols: 9}, hints: {pairs: 2, pairs_without_fact: 1},
      unreachable_resources: {files: 157, named: 46, named_by_name: 10}, readiness: {status: "run", main: "ready", draft: "blocked"},
      bind_missing: {holds: true}}, blocking: ["kept_uses_removed", "bind_missing"], mode: "block", ...changes};
}

test("the scope check is said class by class, with what each means and which of them hold a submission back", () => {
  const shown = graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection()}));
  assert.equal(shown.heading, "Scope check");
  assert.deepEqual(shown.lines, ["Made from the import table and the structure index, for the selection this page opened with.",
    "This review holds a submission back while a class marked so holds, unless the submission carries a written reason."]);
  assert.deepEqual(shown.rows.map(row => [row.name, row.sentence, row.blocks]), [
    ["kept_uses_removed", "In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it.",
      "Holds a submission back until a written reason is given."],
    ["init_imports_removed_module", "3 imports in a kept package's __init__.py bring in a whole module that is left out. A candidate without the module cannot keep the statement.", ""],
    // A re-export is not "for information": its names leave the package, and what its module runs is the next class.
    ["init_reexports_removed", "A kept package's __init__.py re-exports names of a left-out module in 23 cases. The names leave the package with their capability; what the module runs when it is imported is said under code that runs at import.", ""],
    // Of an import in any form: one that takes a name from a module runs it as one that imports it whole does.
    ["runs_at_import", "2 imports of left-out modules by kept code run code when the module is imported, whatever the form of the import (whole, by a star, or by names): 8 calls, 2 imports with calls that register something. If kept code or kept tests rely on what is registered, keep the module's capability.", ""],
    ["undeclared_dependencies", "27 pairs of kept capabilities have a reference without a declared dependency. An author is lent the files of declared dependencies only.", ""],
    ["interface_gaps", "9 symbols of 7 kept capabilities are used by other kept capabilities and not named in the owner's declared interface.", ""],
    ["hints", "2 pairs of files that the index matched by a name or a guessed type, 1 of them without a fact beside. Inferred, may be wrong: for information only.", ""],
    ["unreachable_resources", "157 configuration or data files that no route brings into a candidate; kept code or kept tests name 46 of them (10 by full name). Add the ones that are needed to the manifest's carry list.", ""],
    ["readiness", "The readiness audit of this selection: main job ready, draft job blocked.", ""],
    ["bind_missing", "The manifest could be bound to the structure index and is not.", "Holds a submission back until a written reason is given."]]);
  assert.equal(shown.quiet, "");
  // What no finding of the check can say stands with it in one line: it reads imports and references, so a
  // selection that passes it can still fail in the freeze. Said of every check that was made, whatever it found.
  const limit = "The check reads imports and references only, so passing it is necessary and not sufficient: a selection that passes can still fail when its job freezes the contract.";
  assert.equal(shown.limit, limit);
  const nothing = Object.fromEntries(graph.SCOPE_CLASSES.map(name => [name, {}]));
  const clean = graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({classes: nothing, blocking: []})}));
  assert.deepEqual([clean.rows, clean.limit], [[], limit]);
  assert.equal(graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({index: "none", mode: "report"})})).limit, limit);
  // The two classes that can hold a submission back are the scope check's own (scope_check.BLOCKING).
  assert.deepEqual(graph.SCOPE_BLOCKING, ["kept_uses_removed", "bind_missing"]);
  assert.deepEqual(shown.rows.filter(row => row.blocks).map(row => row.name), graph.SCOPE_BLOCKING);
  // What the switch says of them: a review that only reports refuses nothing, and a page that is no review says what a review would do.
  const blocks = mode => graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({mode})})).rows[0].blocks;
  assert.deepEqual([blocks("report"), blocks(undefined), blocks("anything")],
    ["Reported only: this review refuses no submission for it.", "A review that blocks holds a submission back for this.", "A review that blocks holds a submission back for this."]);
  assert.equal(graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({mode: "report"})})).lines[1], "This review reports only: it refuses no submission for the check.");
  assert.equal(graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({mode: undefined})})).lines.length, 1);
  // One of each reads as one.
  const single = graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({classes: {...scopeProjection().classes,
    init_imports_removed_module: {imports: 1}, init_reexports_removed: {pairs: 1}, runs_at_import: {imports: 1, with_registrations: 1, calls: 1},
    undeclared_dependencies: {pairs: 1}, interface_gaps: {capabilities: 1, symbols: 1}, hints: {pairs: 1, pairs_without_fact: 0},
    unreachable_resources: {files: 1, named: 0, named_by_name: 0}, kept_uses_removed: {pairs: 2, sites: 1}, readiness: {status: "run", main: "ready"}}})}));
  assert.deepEqual(single.rows.map(row => row.sentence.split(". ")[0]), [
    "In 2 pairs of files, a kept file uses a file that only left-out capabilities own (1 place)", "1 import in a kept package's __init__.py brings in a whole module that is left out",
    "A kept package's __init__.py re-exports names of a left-out module in 1 case",
    "1 import of a left-out module by kept code runs code when the module is imported, whatever the form of the import (whole, by a star, or by names): 1 call, 1 import with calls that register something",
    "1 pair of kept capabilities has a reference without a declared dependency", "1 symbol of 1 kept capability is used by other kept capabilities and not named in the owner's declared interface.",
    "1 pair of files that the index matched by a name or a guessed type, 0 of them without a fact beside",
    "1 configuration or data file that no route brings into a candidate; kept code or kept tests name 0 of them (0 by full name)",
    "The readiness audit of this selection: main job ready.", "The manifest could be bound to the structure index and is not."]);
  // What holds a submission back, in words, for the page's request of a reason.
  assert.deepEqual(graph.scopeHeld(graph.scopeCheck({scope_check: scopeProjection()})), [
    "In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it.",
    "The manifest could be bound to the structure index and is not."]);
  assert.deepEqual(graph.scopeHeld(graph.scopeCheck({scope_check: scopeProjection({classes: {...scopeProjection().classes, kept_uses_removed: {pairs: 0, sites: 0}, bind_missing: {holds: false}}})})), []);
  assert.deepEqual([graph.scopeHeld(null), graph.scopeHeld({status: "unavailable"})], [[], []]);
});

test("the pairs whose every use is guarded are counted in words, apart from the pairs that hold a submission back", () => {
  // Before: a class row was shown only where ``pairs`` was above none, so a check with guarded findings alone read
  // "Nothing found: kept files that use left-out files", and one with both said nothing of the guarded ones.
  const guard = "an import the kept code is written to do without (under TYPE_CHECKING, or in a try that catches the failed import)";
  const uses = (pairs, guarded, sites, changes = {}) => graph.scopeCheck({scope_check: scopeProjection({...changes, classes: {...scopeProjection().classes,
    kept_uses_removed: {pairs, guarded_pairs: guarded, sites}, bind_missing: {holds: false}}})});
  const row = check => graph.scopeSummary(check).rows.find(entry => entry.name === "kept_uses_removed");
  const holding = "The kept code cannot keep such a use: keep the capability that owns the file, or expect the kept code to lose it.";
  // Both kinds: the pairs that count, what the switch does with them, then the guarded ones.
  const both = row(uses(2, 1, 5));
  assert.deepEqual([both.sentence, both.blocks, both.apart], [
    "In 2 pairs of files, a kept file uses a file that only left-out capabilities own (5 places). " + holding,
    "Holds a submission back until a written reason is given.",
    "In 1 more pair every use goes through " + guard + ": no submission is held back for it."]);
  assert.equal(row(uses(1, 3, 1)).apart, "In 3 more pairs every use goes through " + guard + ": no submission is held back for them.");
  // Guarded pairs alone: a row all the same, which holds nothing back under any switch, and no "nothing found".
  for (const mode of ["block", "report", undefined]) {
    const alone = graph.scopeSummary(uses(0, 2, 0, {mode}));
    assert.deepEqual([alone.rows[0].name, alone.rows[0].sentence, alone.rows[0].blocks, alone.rows[0].apart], ["kept_uses_removed",
      "In 2 pairs of files, a kept file uses a file that only left-out capabilities own, and every such use goes through " + guard + ". No submission is held back for them.", "", ""], String(mode));
    assert.doesNotMatch(alone.quiet, /kept files that use left-out files/);
  }
  assert.match(row(uses(0, 1, 0)).sentence, /^In 1 pair of files, .* No submission is held back for it\.$/);
  // None of either kind: nothing found, as before; and a record older than the count reads as having none.
  assert.equal(row(uses(0, 0, 0)), undefined);
  assert.match(graph.scopeSummary(uses(0, 0, 0)).quiet, /^Nothing found: kept files that use left-out files\./);
  const older = graph.scopeCheck({scope_check: scopeProjection()});
  assert.deepEqual([row(older).apart, row(older).sentence], ["", "In 1 pair of files, a kept file uses a file that only left-out capabilities own (3 places). " + holding]);
  // A count that is no whole number counts as none.
  for (const [index, odd] of ["2", -1, 1.5, null, {toString: null}, true].entries())
    assert.deepEqual([row(uses(1, odd, 1)).apart, row(uses(0, odd, 0))], ["", undefined], "odd count " + index);
  // What holds a submission back names the pairs that count and nothing of the guarded ones: they are no part of a refusal.
  assert.deepEqual(graph.scopeHeld(uses(2, 1, 5)), ["In 2 pairs of files, a kept file uses a file that only left-out capabilities own (5 places). " + holding]);
  assert.deepEqual(graph.scopeHeld(uses(0, 4, 0)), []);
});

test("a re-export says where what its module runs is told, and a check without an index that it is not told", () => {
  const without = {missing: ["runs_at_import", "interface_gaps", "hints"], reduced: ["init_reexports_removed"]};
  const sentence = changes => graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection(changes)})).rows.find(row => row.name === "init_reexports_removed").sentence;
  assert.match(sentence({}), /; what the module runs when it is imported is said under code that runs at import\.$/);
  // The class it points to is missing from a check made without a structure index (scope_check.REMEDIES_WITHOUT_INDEX).
  assert.match(sentence({index: "none", without_index: without}), /; what the module runs when it is imported is not in this check, which was made without a structure index\.$/);
  assert.match(sentence({index: "none", without_index: {missing: ["hints"], reduced: []}}), /is said under code that runs at import\.$/);
  // A check that found no such call has no row of that class (its label is among "Nothing found"): the sentence
  // says that, and sends the reader nowhere.
  const none = {...scopeProjection().classes, runs_at_import: {imports: 0, with_registrations: 0, calls: 0}};
  assert.match(sentence({classes: none}), /with their capability; the check found no call that a left-out module makes when kept code imports it\.$/);
  assert.match(graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({classes: none})})).quiet, /^Nothing found: code that runs at import\.$/);
  // The words name the class by the page's own label of it.
  assert.equal(graph.SCOPE_LABELS.runs_at_import, "Code that runs at import");
});

test("a scope check made without an index says so and names what is missing and what has less", () => {
  const classes = {...scopeProjection().classes, kept_uses_removed: {pairs: 0, sites: 0}, runs_at_import: {imports: 0, with_registrations: 0, calls: 0},
    interface_gaps: {capabilities: 0, symbols: 0}, hints: {pairs: 0, pairs_without_fact: 0}, readiness: {status: "not_run"}, bind_missing: {holds: false}};
  const without = {missing: ["runs_at_import", "interface_gaps", "hints"],
    reduced: ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "undeclared_dependencies"]};
  const shown = graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({index: "none", without_index: without, classes, mode: "report"})}));
  assert.equal(shown.lines[0], "Made from the import table alone, for the selection this page opened with: no structure index was found. " +
    "Not checked without an index: code that runs at import; symbols outside the declared interface; hints. " +
    "Checked with less: kept files that use left-out files; whole-module imports of what is left out; re-exports of what is left out; undeclared dependencies among kept capabilities.");
  // A class that was not checked is not said to have found nothing.
  assert.deepEqual(shown.rows.map(row => row.name), ["init_imports_removed_module", "init_reexports_removed", "undeclared_dependencies", "unreachable_resources"]);
  assert.equal(shown.quiet, "Nothing found: kept files that use left-out files.");
  for (const [index, said] of [["index_unreadable", "the structure index could not be read"], ["index_version_mismatch", "the structure index was built by another version of its tool"],
    ["index_not_current", "the structure index is not current for this tree"], ["index_missing", "no structure index was found"],
    ["index_empty", "the structure index holds none of this tree's source files"], ["index_too_large", "the structure index is larger than is read"],
    ["something_new", "no usable structure index was there"]])
    assert.ok(graph.scopeSummary(graph.scopeCheck({scope_check: scopeProjection({index, without_index: without, classes})})).lines[0].includes(": " + said + "."), index);
  // A check that could not be made, and a plan without one.
  assert.deepEqual(graph.scopeSummary(graph.scopeCheck({scope_check: {operation: "scope_check", status: "unavailable", reason: "ValueError: /private/path"}})),
    {heading: "Scope check", lines: ["The scope check could not be made for the selection this page opened with."], rows: [], quiet: "", limit: ""});
  for (const none of [{}, {scope_check: null}, {scope_check: "checked"}, {scope_check: {operation: "capability_plan"}}, null])
    assert.deepEqual([graph.scopeCheck(none), graph.scopeSummary(graph.scopeCheck(none))], [null, null]);
  // A report or a receipt (a page opened from a file may hold one) is read by its counts, like the projection.
  const report = {operation: "scope_check", index: "read", without_index: {missing: [], reduced: []}, counts: scopeProjection().classes,
    kept_uses_removed: [{source: "private/a.py", target: "private/b.py"}]};
  assert.deepEqual(graph.scopeSummary(graph.scopeCheck({scope_check: report})).rows.map(row => row.name), graph.SCOPE_CLASSES);
  assert.deepEqual(graph.SCOPE_CLASSES, ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "runs_at_import",
    "undeclared_dependencies", "interface_gaps", "hints", "unreachable_resources", "readiness", "bind_missing"]);
});

test("the findings of a class, as a review's own service lists them, read as lines of files, lines and names", () => {
  const details = {schema_version: 1, available: false, reason: "no_block", scope_check: {mode: "block", index: "read", classes: {
    kept_uses_removed: {count: 3, entries: [{source: "pkg/core.py", target: "pkg/viz.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 3,
      places: [{line: 103, kind: "imports", name: "pkg.viz import Visualizer"}, {line: 111, kind: "instantiates", name: "Visualizer"}]}]},
    init_imports_removed_module: {count: 1, entries: [{source: "pkg/__init__.py", target: "pkg/data/__init__.py", source_capabilities: ["core"], target_capabilities: ["data"],
      total: 1, places: [{line: 17, kind: "imports", note: "whole_module"}]}]},
    init_reexports_removed: {count: 1, entries: [{source: "pkg/__init__.py", target: "pkg/build.py", source_capabilities: ["core"], target_capabilities: ["data"], total: 6,
      names: ["build_a", "build_b"], places: [{line: 4, kind: "imports"}]}]},
    runs_at_import: {count: 1, entries: [{source: "pkg/__init__.py", target: "pkg/data/__init__.py", source_capabilities: ["core"], target_capabilities: ["data"], total: 2,
      places: [{file: "pkg/data/builtin.py", line: 251, name: "__name__.endswith"}, {file: "pkg/data/builtin.py", line: 254, name: "register_all", note: "registration"}]}]},
    undeclared_dependencies: {count: 1, entries: [{source_capabilities: ["core"], target_capabilities: ["tools"], total: 2,
      places: [{file: "pkg/core.py", to: "pkg/tools.py", line: 5, kind: "imports", name: ".tools"}]}]},
    interface_gaps: {count: 1, entries: [{source_capabilities: ["tools"], total: 1,
      places: [{file: "pkg/tools.py", name: "_helper", note: "function", capabilities: ["core", "data"], uses: 4}]}]},
    hints: {count: 1, entries: [{source: "pkg/core.py", target: "pkg/viz.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 1, also_fact: true,
      places: [{line: 85, kind: "calls", name: "Tracker::update", note: "exact-match"}]}]},
    unreachable_resources: {count: 46, files: 157, entries: [{source: "configs/base.yaml", total: 3, places: [{file: "pkg/core.py", note: "name"}, {file: "tests/test_core.py", note: "stem"}]}]}},
    readiness: {status: "run", main: {status: "blocked", refuses_submission: true, issues: [{note: "leaf_without_direct_check", name: "answer", capabilities: ["tools"]}]},
      draft: {status: "ready", refuses_submission: false, issues: []}},
    bind_missing: {holds: true, state: "unbound"}}};
  const label = id => ({core: "Core", viz: "Viz", data: "Data", tools: "Tools"})[id] || id;
  const lines = name => { const found = graph.scopeFindings(details, name, label); return found && {count: found.count, rest: found.rest, entries: found.entries.map(entry => [entry.title, entry.lines, entry.more])}; };
  assert.deepEqual(lines("kept_uses_removed"), {count: 3, rest: 2, entries: [["pkg/core.py -> pkg/viz.py [Core -> Viz]",
    ["line 103 imports pkg.viz import Visualizer", "line 111 instantiates Visualizer"], 1]]});
  assert.deepEqual(lines("init_imports_removed_module").entries, [["pkg/__init__.py -> pkg/data/__init__.py [Core -> Data]", ["line 17 imports (whole module)"], 0]]);
  assert.deepEqual(lines("init_reexports_removed").entries, [["pkg/__init__.py -> pkg/build.py [Core -> Data]", ["names: build_a, build_b and 4 more", "line 4 imports"], 0]]);
  assert.deepEqual(lines("runs_at_import").entries, [["pkg/__init__.py -> pkg/data/__init__.py [Core -> Data]",
    ["pkg/data/builtin.py:251 __name__.endswith", "pkg/data/builtin.py:254 register_all (registers something)"], 0]]);
  assert.deepEqual(lines("undeclared_dependencies").entries, [["Core -> Tools", ["pkg/core.py:5 imports .tools -> pkg/tools.py"], 1]]);
  assert.deepEqual(lines("interface_gaps").entries, [["Tools", ["pkg/tools.py _helper (function), used by Core, Data, 4 uses"], 0]]);
  assert.deepEqual(lines("hints").entries, [["pkg/core.py -> pkg/viz.py [Core -> Viz] (a fact is beside it)", ["line 85 calls Tracker::update (exact-match)"], 0]]);
  assert.deepEqual(lines("unreachable_resources"), {count: 46, rest: 45, entries: [["configs/base.yaml",
    ["named in pkg/core.py (by its full name)", "named in tests/test_core.py (by its name without the ending)"], 1]]});
  // The readiness audit lists the audits that found something; the manifest's binding has nothing to list.
  assert.deepEqual(lines("readiness"), {count: 1, rest: 0, entries: [["Main job: blocked (a submission is refused for it)", ["leaf without direct check: answer (Tools)"], 0]]});
  // What is counted is what the audits found: an audit lists its first issues and says how many it has, and a
  // status that is no word is not read as one.
  const audits = {scope_check: {readiness: {status: "run",
    main: {status: "blocked", total: 70, issues: [{note: "unmapped_check", name: "a"}, {note: "unmapped_check", name: "b"}, {name: "no code"}, null]},
    draft: {status: {toString: null}, issues: [{note: "leaf_without_direct_check"}]}}}};
  const audited = graph.scopeFindings(audits, "readiness");
  assert.deepEqual([audited.count, audited.entries.map(entry => [entry.title, entry.lines, entry.more])],
    [71, [["Main job: blocked", ["unmapped check: a", "unmapped check: b"], 68], ["Draft job: unknown", ["leaf without direct check"], 0]]]);
  assert.equal(lines("bind_missing"), null);
  // The marks the check puts on a finding, each in a few words where the finding is listed: a use that is guarded
  // and how each of its places is (a place that is no import carries the mark of its import), how a statement
  // brings in a module that runs code, and what a declared dependency would do to a pair.
  const marked = {scope_check: {classes: {
    kept_uses_removed: {count: 3, guarded: 2, entries: [
      {source: "pkg/core.py", target: "pkg/viz.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 1, places: [{line: 8, kind: "imports", name: ".viz"}]},
      {source: "pkg/core.py", target: "pkg/fancy.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 2, guarded: true,
        places: [{line: 3, kind: "imports", name: ".fancy", guarded: "import_error"}, {line: 24, kind: "calls", name: "go", guarded: "import_error"}]},
      {source: "pkg/core.py", target: "pkg/types.py", source_capabilities: ["core"], target_capabilities: ["viz"], total: 2, guarded: true,
        places: [{line: 7, kind: "imports", name: ".types", guarded: "type_checking"}, {line: 30, kind: "references", name: "T", guarded: "type_checking"}]}]},
    runs_at_import: {count: 3, entries: ["whole", "star", "names"].map(form => ({source: "pkg/__init__.py", target: "pkg/" + form + ".py",
      source_capabilities: ["core"], target_capabilities: ["data"], total: 1, form, places: [{file: "pkg/" + form + ".py", line: 2, name: "register", note: "registration"}]}))},
    undeclared_dependencies: {count: 3, entries: [
      {source_capabilities: ["core"], target_capabilities: ["tools"], total: 1, init_only: true, places: [{file: "pkg/__init__.py", to: "pkg/tools.py", line: 5, kind: "imports", name: "helper"}]},
      {source_capabilities: ["core"], target_capabilities: ["data"], total: 1, mutual: true, places: []},
      {source_capabilities: ["data"], target_capabilities: ["core"], total: 1, init_only: true, mutual: true, places: []}]}}}};
  const said = name => graph.scopeFindings(marked, name, label);
  assert.deepEqual([said("kept_uses_removed").count, said("kept_uses_removed").guarded, said("kept_uses_removed").entries.map(entry => [entry.title, entry.lines])], [3, 2, [
    ["pkg/core.py -> pkg/viz.py [Core -> Viz]", ["line 8 imports .viz"]],
    ["pkg/core.py -> pkg/fancy.py [Core -> Viz] (guarded: holds no submission back)",
      ["line 3 imports .fancy (in a try that catches the failed import)", "line 24 calls go (its import is in a try that catches the failed import)"]],
    ["pkg/core.py -> pkg/types.py [Core -> Viz] (guarded: holds no submission back)",
      ["line 7 imports .types (under TYPE_CHECKING)", "line 30 references T (its import is under TYPE_CHECKING)"]]]]);
  assert.deepEqual(said("runs_at_import").entries.map(entry => entry.title), ["pkg/__init__.py -> pkg/whole.py [Core -> Data] (imported whole)",
    "pkg/__init__.py -> pkg/star.py [Core -> Data] (imported by a star)", "pkg/__init__.py -> pkg/names.py [Core -> Data] (imported by names)"]);
  assert.deepEqual(said("undeclared_dependencies").entries.map(entry => entry.title), ["Core -> Tools (only a re-export in an __init__.py: no dependency to declare)",
    "Core -> Data (listed both ways: not to be declared in both directions)",
    "Data -> Core (only a re-export in an __init__.py: no dependency to declare) (listed both ways: not to be declared in both directions)"]);
  // The number of guarded findings is the service's, counted over all its findings: of a list that was cut it
  // is not the number of the guarded ones among those listed.
  const cut = (count, guarded) => graph.scopeFindings({scope_check: {classes: {kept_uses_removed: {count, guarded, entries: [
    {source: "a.py", target: "b.py"}, {source: "a.py", target: "c.py", guarded: true}, {source: "a.py", target: "d.py", guarded: true}]}}}}, "kept_uses_removed");
  assert.deepEqual([cut(60, 35), cut(60, 60), cut(60, 0)].map(found => [found.count, found.guarded, found.rest, found.entries.length]),
    [[60, 35, 57, 3], [60, 60, 57, 3], [60, 0, 57, 3]]);
  // A findings list without the count, or of another class, says no number of guarded findings; the number
  // never exceeds the findings.
  assert.deepEqual([lines("kept_uses_removed") && graph.scopeFindings(details, "kept_uses_removed").guarded, "guarded" in said("runs_at_import")], [0, false]);
  assert.equal(graph.scopeFindings({scope_check: {classes: {kept_uses_removed: {count: 1, guarded: 9, entries: [{source: "a.py", target: "b.py", guarded: true}]}}}}, "kept_uses_removed").guarded, 1);
  // A mark is one of the check's own words, on the class that has it, or it is not said: anything else of an
  // answer (a page opened on another version's service, a corrupt record) is no mark and no text.
  const odd = {scope_check: {classes: {
    kept_uses_removed: {count: 1, guarded: "all", entries: [{source: "a.py", target: "b.py", guarded: "yes", form: "whole", init_only: true, mutual: true,
      places: [{line: 1, kind: "imports", guarded: "<b>always</b>"}, {line: 2, kind: "calls", guarded: true}, {line: 3, kind: "calls", guarded: "constructor"},
        {line: 5, kind: "imports", guarded: ["type_checking"]}, {line: 6, kind: "imports", guarded: {toString: () => "import_error"}}]}]},
    runs_at_import: {count: 2, entries: [{source: "a.py", target: "b.py", form: "constructor", guarded: true, places: []}, {source: "a.py", target: "c.py", form: ["whole"], places: []}]},
    undeclared_dependencies: {count: 1, entries: [{source_capabilities: ["core"], target_capabilities: ["tools"], init_only: "true", mutual: 1, form: "star", guarded: true, places: []}]},
    hints: {count: 1, entries: [{source: "a.py", target: "b.py", guarded: true, form: "names", init_only: true, places: [{line: 4, kind: "calls", guarded: "import_error", note: "exact-match"}]}]},
    interface_gaps: {count: 1, entries: [{source_capabilities: ["tools"], places: [{file: "t.py", name: "helper", guarded: "type_checking"}]}]},
    unreachable_resources: {count: 1, entries: [{source: "base.yaml", places: [{file: "a.py", note: "name", guarded: "type_checking"}]}]}}}};
  const plain = name => graph.scopeFindings(odd, name, label).entries.map(entry => [entry.title, entry.lines]);
  assert.deepEqual([graph.scopeFindings(odd, "kept_uses_removed").guarded, plain("kept_uses_removed")],
    [0, [["a.py -> b.py", ["line 1 imports", "line 2 calls", "line 3 calls", "line 5 imports", "line 6 imports"]]]]);
  assert.deepEqual(plain("runs_at_import"), [["a.py -> b.py", []], ["a.py -> c.py", []]]);
  assert.deepEqual(plain("undeclared_dependencies"), [["Core -> Tools", []]]);
  // The mark of a place is a use's: on a place of any other class it is not said, whatever it says.
  assert.deepEqual([plain("hints"), plain("interface_gaps"), plain("unreachable_resources")], [[["a.py -> b.py", ["line 4 calls (exact-match)"]]],
    [["Tools", ["t.py helper"]]], [["base.yaml", ["named in a.py (by its full name)"]]]]);
  // No findings without the service's answer, for a class it lists nothing of, and for odd answers.
  for (const none of [[null, "hints"], [{}, "hints"], [{scope_check: "x"}, "hints"], [{scope_check: {classes: {}}}, "hints"], [{scope_check: {classes: {hints: {entries: []}}}}, "hints"],
    [{scope_check: {classes: {hints: {entries: "many"}}}}, "hints"], [{scope_check: {readiness: {main: {status: "ready", issues: []}}}}, "readiness"], [details, "made_up"]])
    assert.equal(graph.scopeFindings(...none), null);
  assert.deepEqual(graph.scopeFindings({scope_check: {classes: {hints: {count: 1, entries: [null, {places: [null, "x", {}]}]}}}}, "hints").entries, [{title: "", lines: [], more: 0}]);
});
