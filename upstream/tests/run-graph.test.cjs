// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict"), {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path");
const g = require("../src/nanolize/assets/run-graph.js"), d = require("../src/nanolize/assets/run-dashboard.js");

const graph = {
  nodes: [
    {id: "app", label: "App", parent: null},
    {id: "core", label: "Core", parent: "app", in_scope: true, features: [{id: "core.0", label: "Read"}]},
    {id: "io", label: "IO", parent: "core", in_scope: true},
    {id: "extra", label: "Extra", parent: "app", in_scope: false},
    {id: "loop-a", label: "A", parent: "loop-b"},
    {id: "loop-b", label: "B", parent: "loop-a"},
  ],
  checks: [
    {name: "core-tests", group: "retained", capabilities: ["core"], tests_total: 2, tests: ["t.py::a", "t.py::b"], baseline: "passed"},
    {name: "io-tests", group: "retained", capabilities: ["io"], tests_total: 1, tests: ["io.py"], baseline: "failed"},
    {name: "global", group: "retained", capabilities: [], tests_total: 0, baseline: null},
    {name: "io-output", group: "retained", capabilities: ["io"], tests_total: 0, baseline: "unstable"},
    {name: "extra-tests", group: "retired", capabilities: ["extra"], tests_total: 1},
    {name: "ghost", group: "retained", capabilities: ["missing"]},
  ],
  rounds: [
    {n: 1, complete: true, checks: {"core-tests": {status: "failed", failed_tests: ["t.py::a"]}, "io-tests": {status: "passed"},
      global: {status: "untested"}}},
    {n: 2, complete: true, checks: {"core-tests": {status: "passed"}, "io-tests": {status: "passed"}}},
    {n: 3, complete: false, checks: {}},
  ],
};

test("the forest keeps every node, cuts parent cycles and assigns project-wide checks to roots", () => {
  const index = g.graphIndex(graph);
  assert.deepEqual(index.roots.map(node => node.id), ["app", "loop-a"]);
  assert.deepEqual(index.children.get("loop-a").map(node => node.id), ["loop-b"]);
  assert.deepEqual(index.children.get("loop-b"), []);
  assert.deepEqual(index.children.get("app").map(node => node.id), ["core", "extra"]);
  assert.deepEqual(index.assigned.get("app").map(check => check.name), ["global"]);
  assert.deepEqual(index.assigned.get("loop-a").map(check => check.name), ["global"]);
  assert.ok(![...index.assigned.values()].flat().some(check => check.name === "ghost"), "unknown capabilities assign nothing");
  assert.equal(g.graphIndex({}).nodes.length, 0);
});

test("stage 03 colours capabilities by their assigned checks' frozen baseline", () => {
  const index = g.graphIndex(graph);
  const core = g.nodeAssignment(index, "core");
  assert.equal(core.status, "passed");
  assert.equal(core.tests, 2);
  assert.equal(g.nodeAssignment(index, "io").status, "failed", "a failing original shows even beside an unstable one");
  assert.equal(g.nodeAssignment(index, "extra").status, "retired", "excluded capabilities are out of scope");
  assert.equal(g.nodeAssignment(index, "app").status, "pending", "a check without a baseline is still being captured");
  assert.equal(g.nodeAssignment(index, "loop-b").status, "untested");
});

test("stages 04-05 colour capabilities per round and keep their history", () => {
  const index = g.graphIndex(graph), [first, second, running] = index.rounds;
  const core = g.nodeRound(index, "core", first);
  assert.equal(core.status, "failed");
  assert.deepEqual(core.counts, {passed: 0, failed: 1, untested: 0, pending: 0});
  // io-tests passed but io-output was not run: a partial result, never a pass.
  assert.equal(g.nodeRound(index, "io", first).status, "partial");
  assert.deepEqual(g.nodeRound(index, "io", first).counts, {passed: 1, failed: 0, untested: 1, pending: 0});
  assert.equal(g.nodeRound(index, "app", first).status, "untested");
  assert.equal(g.nodeRound(index, "app", second).status, "untested", "a check missing from a finished round was not tested");
  assert.equal(g.nodeRound(index, "core", running).status, "pending", "a running round has no results yet");
  assert.equal(g.nodeRound(index, "core", null).status, "pending");
  assert.equal(g.nodeRound(index, "extra", first).status, "retired");
  assert.deepEqual(g.nodeHistory(index, "core"), [{n: 1, status: "failed"}, {n: 2, status: "passed"}]);
  assert.deepEqual(g.rollup(index, "app", id => g.nodeAssignment(index, id)),
    {passed: 1, partial: 0, failed: 1, untested: 0, retired: 1, pending: 0});
  assert.equal(g.roundState(index, first), "failed");
  assert.equal(g.roundState(index, second), "partial", "checks a round did not run keep its state below a pass");
  assert.equal(g.roundState(index, running), "pending");
});

test("an unusable original oracle and a targeted screen never read as passed", () => {
  const nodes = [{id: "app", label: "App", parent: null}];
  const unstable = g.graphIndex({nodes, checks: [{name: "out", group: "retained", capabilities: ["app"], baseline: "unstable"}]});
  assert.equal(g.nodeAssignment(unstable, "app").status, "untested");
  const mixed = g.graphIndex({nodes, checks: [
    {name: "a", group: "retained", capabilities: ["app"], baseline: "passed"},
    {name: "b", group: "retained", capabilities: ["app"], baseline: "unstable"},
    {name: "c", group: "retained", capabilities: ["app"], baseline: "passed"}],
    rounds: [{n: 4, complete: false, checks: {a: {status: "passed"}}}]});
  assert.equal(g.nodeAssignment(mixed, "app").status, "partial");
  const screen = mixed.rounds[0];
  assert.equal(g.checkState(mixed.checks[2], screen), "untested", "a check the screen skipped was not tested");
  assert.equal(g.nodeRound(mixed, "app", screen).status, "partial");
  assert.equal(g.roundState(mixed, screen), "partial");
});

test("an original check replaced by its adapted version counts only through that version", () => {
  const nodes = [{id: "app", label: "App", parent: null}, {id: "core", label: "Core", parent: "app", in_scope: true}];
  const checks = [
    {name: "original", group: "needs_adaptation", capabilities: ["core"], baseline: "not_run", baseline_status: "not_run"},
    {name: "adapted", group: "retained", capabilities: ["core"], adapts: "original", baseline: "passed", baseline_status: "passed"},
    {name: "orphan", group: "needs_adaptation", capabilities: ["app"], baseline: "not_run", baseline_status: "not_run"}];
  const rounds = [{n: 1, complete: true, checks: {adapted: {status: "passed"}}}];
  const index = g.graphIndex({nodes, checks, rounds});
  assert.equal(index.checks.find(check => check.name === "original").replaced_by, "adapted");
  assert.equal(g.nodeAssignment(index, "core").status, "passed", "a check never run on the original is not a failing baseline");
  assert.deepEqual(g.nodeAssignment(index, "core").live.map(check => check.name), ["adapted"]);
  assert.equal(g.nodeRound(index, "core", rounds[0]).status, "passed");
  // Without an adapted version the behavior stays unverified, but still not failed.
  assert.equal(g.nodeAssignment(index, "app").status, "untested");
  assert.equal(g.roundState(index, rounds[0]), "partial");
  assert.equal(checks[0].replaced_by, undefined, "the graph data itself is not modified");
});

test("a round whose comparison was too large to read is not the running one", () => {
  // run_dashboard._function_graph: the round is there without results, and says why (`unreadable`).
  const rounds = [{n: 1, complete: true, status: "regressed", checks: {a: {status: "failed"}}},
    {n: 2, complete: true, status: null, checks: {}, unreadable: {reason: "too_large", bytes: 301234567}}];
  assert.equal(g.runningRound(rounds, rounds[0]), undefined);
  assert.equal(g.runningRound([...rounds, {n: 3, checks: {}}], rounds[0]).n, 3);
  assert.equal(g.ZH["record too large ({bytes} bytes)"], "记录过大（{bytes} 字节）");
});

test("an unverified round proves no pass and a rejected round is never the running one", () => {
  const nodes = [{id: "app", label: "App", parent: null}];
  const rounds = [{n: 1, complete: true, status: "unverified", checks: {a: {status: "passed"}}},
    {n: 2, complete: true, status: "regressed", checks: {a: {status: "passed"}}}, {n: 3, rejected: true, checks: {}}, {n: 4, checks: {}}];
  const index = g.graphIndex({nodes, checks: [{name: "a", group: "retained", capabilities: ["app"], baseline: "passed"}], rounds});
  // For example the environment changed during the checks: every listed check passed, yet nothing is proven.
  assert.equal(g.nodeRound(index, "app", index.rounds[0]).status, "partial");
  assert.equal(g.roundState(index, index.rounds[0]), "partial");
  assert.equal(g.nodeRound(index, "app", index.rounds[1]).status, "passed", "a regression elsewhere does not void these passes");
  assert.equal(g.runningRound(index.rounds, index.rounds[1]).n, 4);
});

test("helpers: combined state, tests grouped by file and stage modes", () => {
  assert.equal(g.combine(["passed", "failed"]), "failed");
  assert.equal(g.combine(["untested", "passed"]), "partial");
  assert.equal(g.combine(["partial", "passed"]), "partial");
  assert.equal(g.combine(["passed", "passed"]), "passed");
  assert.equal(g.combine(["untested", "pending"]), "pending");
  assert.equal(g.combine(["failed", "pending", "passed"]), "failed");
  assert.equal(g.combine([]), "untested");
  assert.deepEqual(g.testsByFile(["a.py::t1", "a.py::C::t2", "b.py"]),
    [{file: "a.py", names: ["t1", "C::t2"]}, {file: "b.py", names: []}]);
  assert.deepEqual(["discover", "scope", "freeze", "rewrite", "verify", "deliver"].map(g.stageMode),
    [null, "scope", "assign", "results", "results", null]);
  // By the stage's id and nothing else: no number, no stage of an earlier version's page, no name of Object's.
  assert.deepEqual([2, 3, 4, 5, "4", "tasks", "effort", "toString", null, undefined].map(g.stageMode), Array(10).fill(null));
});

/* The graph took its mode from the number printed in the open panel ("04", "05"), the one place where the
   page still knew a stage by its position: under a page that numbers its stages otherwise it stood under
   the wrong ones. It reads the stage's id, which run-dashboard.js puts on the panel's head. */
test("the graph under a stage's panel goes by the stage's id, whatever number the panel prints", () => {
  const element = tag => {
    const node = {tag, dataset: {}, children: [], className: "", hidden: false,
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; }};
    return node;
  };
  const text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(text).join("");
  const box = element("div"), head = element("div");
  let printed = "";
  const main = {querySelector: selector => selector === ".detail-h" ? head : selector === ".detail-h .n" ? {textContent: printed} : null};
  let changed = null;
  const win = {document: {documentElement: {lang: "en"}, getElementById: id => ({"detail-graph": box, "detail-main": main})[id] || null,
      createElement: element, createElementNS: (_, tag) => element(tag), createTextNode: value => ({text: value})},
    MutationObserver: class { constructor(callback) { changed = callback; } observe() {} },
    setTimeout() { return 0; }, clearTimeout() {}, fetch: () => new Promise(() => {})};
  const started = g.start(win);
  const under = (id, number) => { head.dataset.stage = id; printed = number; changed(); return box.hidden ? null : text(box.children[0]); };
  try {
    const results = "Function graph · test results by round", assigned = "Function graph · assigned tests";
    // The six stages, numbered as the page numbers them.
    assert.deepEqual([["discover", "01"], ["scope", "02"], ["freeze", "03"], ["rewrite", "04"], ["verify", "05"], ["deliver", "06"]]
      .map(([id, number]) => under(id, number)), [null, null, assigned, results, results, null]);  // 02 has no graph before a job has one
    // The same stages under other numbers (a page of eight stages), and the two stages only such a page has.
    assert.deepEqual([["freeze", "03"], ["tasks", "04"], ["rewrite", "05"], ["verify", "06"], ["effort", "07"], ["deliver", "08"]]
      .map(([id, number]) => under(id, number)), [assigned, null, results, results, null, null]);
    // A panel that names no stage has no graph.
    delete head.dataset.stage; printed = "04"; changed();
    assert.equal(box.hidden, true);
  } finally { started.stop(); }
});

test("a page that feeds the graph itself asks the panel to read again, and tests no record lists are counted from the checks", async () => {
  /* The trajectory page draws the function graph of a chosen moment with this panel: it answers the panel's one
     request itself and asks it to read again when the moment has another graph. A record that names no test still
     says how many each check has. */
  const element = tag => {
    const node = {tag, dataset: {}, style: {}, children: [], className: "", hidden: false, classList: {add() {}, remove() {}, toggle() {}},
      append: (...items) => node.children.push(...items), appendChild: item => node.children.push(item), replaceChildren: (...items) => { node.children = items; },
      setAttribute() {}, removeAttribute() {}, addEventListener() {}, querySelector: () => null, querySelectorAll: () => [], scrollIntoView() {}};
    return node;
  };
  const text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(text).join("");
  const box = element("div"), head = element("div");
  head.dataset.stage = "freeze";
  const main = {querySelector: selector => selector === ".detail-h" ? head : selector === ".detail-h .n" ? {textContent: "03"} : null};
  const asked = [], planned = {schema_version: 1, available: true, stage: "freeze", job: {status: "running"}, rounds: [],
    nodes: [{id: "app", label: "App", parent: null}, {id: "core", label: "Core", parent: "app", in_scope: true},
      {id: "io", label: "IO", parent: "app", in_scope: true, leaf_test: "missing", leaf_test_problems: ["no_valid_test"]}]};
  let served = {...planned, version: "listed", checks: [
    {name: "core-tests", group: "retained", capabilities: ["core"], tests_total: 2, tests: ["t.py::a", "t.py::b"], baseline: "passed"},
    {name: "io-tests", group: "retained", capabilities: ["io"], tests_total: 3, tests: ["t.py::a", "io.py::c"], baseline: "passed"}]};
  const win = {document: {documentElement: {lang: "en"}, getElementById: id => ({"detail-graph": box, "detail-main": main})[id] || null,
      createElement: element, createElementNS: (_, tag) => element(tag), createTextNode: value => ({text: value})},
    MutationObserver: class { observe() {} }, setTimeout() { return 0; }, clearTimeout() {}, localStorage: null,
    fetch: async (url, options) => {
      asked.push([url, options.headers["If-None-Match"] || null]);
      return options.headers["If-None-Match"] === '"' + served.version + '"' ? {status: 304, json: async () => ({})} : {status: 200, json: async () => served};
    }};
  const started = g.start(win);
  try {
    assert.deepEqual(asked, []);  // the panel's own first reading waits for its timer, which this page never runs
    await started.refresh();
    assert.deepEqual(asked, [["/api/graph", null]]);
    assert.ok(text(box).includes("assigned checks 2 over 3 tests"), text(box).slice(0, 300));  // the tests listed, each once
    // A leaf whose checks pass but that has no valid test of its own is marked in the tree, once, and no other leaf is.
    assert.equal(text(box).split("No valid leaf test").length - 1, 1);
    assert.ok(/IO[^C]*No valid leaf test/.test(text(box)), text(box).slice(0, 600));
    // Nothing of this plan is kept as the original's: no node and no legend says so.
    assert.equal(text(box).includes("Kept as the original’s"), false);
    // Nothing changed: asked again, the panel keeps what it drew.
    await started.refresh();
    assert.deepEqual(asked[1], ["/api/graph", '"listed"']);
    // Another moment's graph, of a record that names no test.
    served = {...planned, version: "counted", checks: served.checks.map(check => ({...check, tests: []}))};
    await started.refresh();
    assert.deepEqual(asked[2], ["/api/graph", '"listed"']);
    assert.ok(text(box).includes("assigned checks 2 over 5 tests"), text(box).slice(0, 300));
    await started.refresh();
    assert.deepEqual(asked[3], ["/api/graph", '"counted"']);
    /* A capability the plan keeps as the original's code (the node's `kept`: whole, or a part of it): its node says
       so, once, and the legend names the mark where a node is kept whole. One the selection left out says nothing. */
    served = {...planned, version: "kept", checks: served.checks, nodes: [...planned.nodes.map(node => node.id === "core" ? {...node, kept: {state: "whole", reason: "owner_choice"}}
      : node.id === "io" ? {...node, kept: {state: "part", reason: "owner_choice"}} : node), {id: "gone", label: "Gone", parent: "app", in_scope: false, kept: {state: "whole", reason: "kept_by_rule"}}]};
    await started.refresh();
    const said = text(box);
    // (In a word: "Kept". The sentence, "Kept as the original’s: no author rewrites it", is what the legend's entry says when pointed at.)
    assert.ok(/Core[^I]*Kept/.test(said) && /IO[^G]*Kept in part/.test(said), said.slice(0, 900));
    assert.equal(said.split("Kept").length - 1, 3, "the legend, the whole one and the part: not the one left out");
  } finally { started.stop(); }
  // Loaded where there is no page, the script starts no panel.
  assert.equal(g.panel, undefined);
  assert.equal(g.start({document: {documentElement: {lang: "en"}, getElementById: () => null}, MutationObserver: class {}}), null);
});

test("the top row is the capabilities with none under them, then the groups, and the styles let them use the panel's width", async () => {
  /* Every capability of the top row was a column 230px wide: on a real run three groups took three fifths of the
     panel and stood eleven cards high, and a capability of one card stood between groups with nothing under it. */
  const element = tag => {
    const node = {tag, dataset: {}, style: {}, children: [], className: "", hidden: false, classList: {add() {}, remove() {}, toggle() {}},
      append: (...items) => node.children.push(...items), replaceChildren: (...items) => { node.children = items; },
      setAttribute() {}, removeAttribute() {}, addEventListener: (kind, handler) => { node["on" + kind] = handler; }, querySelector: () => null, querySelectorAll: () => []};
    return node;
  };
  const text = node => node.text ?? (node.textContent ?? "") + (node.children || []).map(text).join("");
  const all = node => [node, ...(node.children || []).flatMap(all)];
  const box = element("div"), head = element("div");
  const main = {querySelector: selector => selector === ".detail-h" ? head : null};
  const served = {schema_version: 1, available: true, version: "v1", job: {status: "running"}, rounds: [], checks: [], nodes: [
    {id: "app", label: "App", parent: null, in_scope: true},
    {id: "one", label: "One", parent: "app", in_scope: true},
    {id: "group", label: "Group", parent: "app", in_scope: true},
    {id: "leaf-a", label: "Leaf A", parent: "group", in_scope: true}, {id: "leaf-b", label: "Leaf B", parent: "group", in_scope: true},
    {id: "two", label: "Two", parent: "app", in_scope: true},
    {id: "gone", label: "Gone", parent: "app", in_scope: false},
    {id: "old", label: "Old", parent: "app", in_scope: false}, {id: "old-a", label: "Old A", parent: "old", in_scope: false}]};
  const win = {document: {documentElement: {lang: "en"}, getElementById: id => ({"detail-graph": box, "detail-main": main})[id] || null,
      createElement: element, createTextNode: value => ({text: value})},
    MutationObserver: class { observe() {} }, setTimeout() { return 0; }, clearTimeout() {}, localStorage: null,
    fetch: async () => ({status: 200, json: async () => served})};
  // The blocks of the tree, each as its class and the capabilities of its columns in their order.
  const blocks = () => box.children.find(node => node.className === "fg-tree").children
    .map(block => [block.className, block.children.map(column => column.className + ":" + text(column.children[0].children[1]))]);
  head.dataset.stage = "freeze";
  let started = g.start(win);
  try {
    await started.refresh();
    // The root, then the two capabilities with none under them (in the plan's order), then the group.
    assert.deepEqual(blocks().slice(1), [["fg-cols fg-plain", ["fg-col:One", "fg-col:Two"]], ["fg-cols", ["fg-col:Group"]]]);
    assert.equal(blocks()[0][0], "fg-rootrow");
    assert.ok(text(box).indexOf("Leaf A") > text(box).indexOf("Group") && text(box).indexOf("Leaf B") > text(box).indexOf("Leaf A"));
  } finally { started.stop(); }
  // Stage 02, before the selection: what it removed follows what it kept, in the same two blocks.
  head.dataset.stage = "scope";
  started = g.start(win);
  try {
    await started.refresh();
    all(box).find(node => node.className === "fg-seg-b" && text(node) === "Before selection").onclick();
    assert.deepEqual(blocks().slice(1), [["fg-cols fg-plain", ["fg-col:One", "fg-col:Two"]], ["fg-cols", ["fg-col:Group"]],
      ["fg-cols fg-plain", ["fg-col out:Gone"]], ["fg-cols", ["fg-col out:Old"]]]);
  } finally { started.stop(); }
  // A graph of groups alone has no block of plain capabilities, and one of a root and its leaves no block of groups.
  for (const [nodes, classes] of [[served.nodes.filter(node => !["one", "two", "gone", "old", "old-a"].includes(node.id)), ["fg-rootrow", "fg-cols"]],
    [served.nodes.filter(node => ["app", "one", "two"].includes(node.id)), ["fg-rootrow", "fg-cols fg-plain"]]]) {
    head.dataset.stage = "freeze";
    const panel = g.start({...win, fetch: async () => ({status: 200, json: async () => ({...served, nodes})})});
    try { await panel.refresh(); assert.deepEqual(blocks().map(block => block[0]), classes); } finally { panel.stop(); }
  }
  // The styles: the groups stand in rows that wrap and fill, the plain capabilities and a group's cards in grids that
  // fill; no script sets a width. They read no name of their own, since the trajectory page holds them with its theme alone.
  const css = fs.readFileSync(path.join(__dirname, "..", "src", "nanolize", "assets", "run-dashboard.css"), "utf8");
  const styles = css.slice(css.indexOf("/* Function graph (run-graph.js)"), css.indexOf("/* A table of the stage's detail"));
  assert.match(styles, /\.fgraph \.fg-cols, [^{]*\{ display: flex; flex-wrap: wrap;/);
  assert.match(styles, /\.fgraph \.fg-plain \{ display: grid; grid-template-columns: repeat\(auto-fill, minmax\(min\(100%, 200px\), 1fr\)\);/);
  assert.match(styles, /\.fgraph \.fg-list:has\(> li > \.fg-node\.leaf\):not\([^{]*\{ grid-template-columns: repeat\(auto-fill, minmax\(min\(100%, 200px\), 1fr\)\);/);
  // A group asks for one column of cards more from four, nine and sixteen capabilities in a list under it: at the
  // top (framed) and inside another group. k columns, 6px apart, are k x 206 - 6 wide.
  const asks = (selector, columns) => new RegExp("\\n" + selector.replace(/[.>]/g, "\\$&") + "(?::where\\((.*)\\))? \\{ (?:[a-z-]+: [a-z0-9 ]+; )*flex: " + columns + " 1 (\\d+)px; \\}").exec(styles);
  for (const [selector, edge] of [[".fgraph .fg-col", 20], [".fgraph .fg-list > li", 6]]) {
    for (const [cards, columns] of [[1, 1], [4, 2], [9, 3], [16, 4]]) {
      const found = asks(selector, columns);
      assert.ok(found, selector + " " + columns);
      assert.equal(Number(found[2]), columns * 206 + edge, selector + " " + columns);
      if (cards > 1) assert.ok(found[1].startsWith(":has(li:nth-child(" + cards + " of :not(.fg-trow, .fg-feat)))"), found[1]);
    }
  }
  assert.doesNotMatch(styles, /--[a-z0-9-]+\s*:/, "the graph's styles define no name");
  assert.doesNotMatch(styles, /repeat\(auto-fill, minmax\(230px/);
  assert.doesNotMatch(fs.readFileSync(path.join(__dirname, "..", "src", "nanolize", "assets", "run-graph.js"), "utf8"), /\.style\.(width|flex|grid)/);
});

test("stage 02 draws everything that was mapped, or only what the selection kept", () => {
  const index = g.graphIndex(graph);
  assert.deepEqual([...g.scopeNodes(index, "before")].sort(), ["app", "core", "extra", "io", "loop-a", "loop-b"]);
  assert.deepEqual([...g.scopeNodes(index, "after")].sort(), ["app", "core", "io", "loop-a", "loop-b"], "what was removed is not drawn");
  // A kept capability under a removed one keeps the ones above it, so that the tree stays whole.
  const nested = g.graphIndex({nodes: [{id: "root", parent: null, in_scope: false}, {id: "group", parent: "root", in_scope: false},
    {id: "leaf", parent: "group", in_scope: true}, {id: "gone", parent: "root", in_scope: false}], checks: []});
  assert.deepEqual([...g.scopeNodes(nested, "after")].sort(), ["group", "leaf", "root"]);
  assert.deepEqual([...g.scopeNodes(g.graphIndex({nodes: [{id: "a", parent: null, in_scope: false}], checks: []}), "after")], []);
});

test("each test of a check has its own result, read from what the check reported", () => {
  // The tests a check lists: those it names; of a file it names whole, the tests the design's record or a failure names in it.
  const check = {name: "c", tests: ["a.py::t1", "a.py::C::t2", "b.py", "c.py"], named: ["b.py::n1"]};
  assert.deepEqual(g.checkTests(check), ["a.py::t1", "a.py::C::t2", "b.py::n1", "c.py"]);
  assert.deepEqual(g.checkTests(check, ["b.py::f1", "a.py::t1[x]", "d.py::other"]),
    ["a.py::t1", "a.py::C::t2", "b.py::n1", "b.py::f1", "c.py", "d.py::other"], "a case stands under its test; an undeclared failure is listed");
  assert.deepEqual(g.checkTests({name: "none"}), []);
  // Every test of a passing check passed. Of a failing one the named tests failed and the others passed.
  assert.equal(g.testState("a.py::t1", "passed", []), "passed");
  assert.deepEqual(["a.py::t1", "a.py::C::t2", "c.py"].map(test => g.testState(test, "failed", ["a.py::t1[x]", "c.py::inner"])), ["failed", "passed", "failed"]);
  assert.equal(g.testState("a.py::t10", "failed", ["a.py::t1"]), "passed", "a longer name is another test");
  assert.equal(g.testState("a.py::t1", "failed", []), "unknown", "a check that named no failing test did not say which");
  for (const state of ["untested", "pending", "partial", "retired"]) assert.equal(g.testState("a.py::t1", state, ["a.py::t1"]), state);
  // On the original, and in a round; a pass in a round that is not verified proves none.
  const index = g.graphIndex(graph), core = index.checks[0];
  assert.deepEqual(g.checkResult(core, "assign", null), {state: "passed", failing: []});
  assert.deepEqual(g.checkResult(index.checks[1], "assign", null), {state: "failed", failing: []});
  assert.deepEqual(g.checkResult(core, "results", graph.rounds[0]), {state: "failed", failing: ["t.py::a"]});
  assert.deepEqual(g.checkResult(core, "results", {...graph.rounds[1], status: "unverified"}), {state: "partial", failing: []});
  assert.deepEqual(g.checkResult(core, "results", graph.rounds[2]), {state: "pending", failing: []});
});

test("a test is described by its own name read as words, a scenario case by its case name", () => {
  // Before: a sentence that said what the test pins (a fact of the test) stood here when there was one.
  const check = {named: ["t.py::test_a", "s.py::two_files_are_merged"], notes: {"t.py::test_a": "A stored 0 is returned as it is."}};
  assert.equal(g.describeTest(check, "t.py::test_a"), "a", "no sentence is read, whatever a record holds");
  assert.equal(g.describeTest(check, "t.py::test_cases[zero]"), "cases [zero]");
  assert.equal(g.describeTest(check, "t.py::test_keeps_zero"), "keeps zero");
  assert.equal(g.describeTest(check, "s.py::two_files_are_merged"), "two files are merged", "a scenario case is named by its function");
  assert.deepEqual(g.checkTests({name: "designed", tests: ["t.py", "s.py"], named: check.named}), ["t.py::test_a", "s.py::two_files_are_merged"]);
  assert.equal(g.describeTest({}, "tests/test_io.py::TestReader::test_readsNestedKeys[utf8]"), "reader: reads nested keys [utf8]");
  assert.equal(g.describeTest({}, "t.py::test_"), "test_", "a name that says nothing is shown as it is");
  assert.equal(g.describeTest({}, "t.py"), null, "a whole file has no name to read");
});

test("a capability lists every test of its live checks, the failing ones first", () => {
  const index = g.graphIndex(graph);
  const rows = (id, mode, round, whole) => g.nodeTests(index, id, mode, round, whole).map(row => [row.check, row.test, row.state, row.note]);
  assert.deepEqual(rows("core", "assign", null), [["core-tests", "t.py::a", "passed", "a"], ["core-tests", "t.py::b", "passed", "b"]]);
  assert.deepEqual(rows("core", "results", graph.rounds[0]), [["core-tests", "t.py::a", "failed", "a"], ["core-tests", "t.py::b", "passed", "b"]]);
  // A check without test ids is one row, the check itself; one that failed without naming a test says "unknown" for its file.
  assert.deepEqual(rows("io", "assign", null), [["io-tests", "io.py", "unknown", null], ["io-output", null, "untested", null]]);
  assert.deepEqual(rows("io", "results", graph.rounds[2]), [["io-tests", "io.py", "pending", null], ["io-output", null, "pending", null]]);
  // What the selection removed has no tests of its own after it; before it, they are listed as out of scope.
  assert.deepEqual(rows("extra", "assign", null), []);
  assert.deepEqual(rows("extra", "assign", null, true), [["extra-tests", null, "retired", null]]);
  assert.deepEqual(rows("missing", "assign", null), []);
});

test("a capability somebody works on now has one look, the liveliest of its marks", () => {
  /* The run's flow says which capabilities a designer or an author works on right now (run-flow.js liveLeaves); the
     panel frames each one once, by the mark that is furthest from done, and says every mark in words. */
  const live = new Map([["core", [{look: "good", word: "completed"}, {look: "running", word: "Draft job · writing"}]],
    ["extra", [{look: "planned", word: "not started yet"}]], ["fmt", [{look: "bad", word: "not completed"}, {look: "good", word: "completed"}]]]);
  assert.deepEqual(g.liveMarks(live, "core"), {look: "running", marks: live.get("core"), words: "completed · Draft job · writing"});
  assert.deepEqual([g.liveMarks(live, "extra").look, g.liveMarks(live, "fmt").look], ["planned", "bad"]);
  assert.deepEqual([g.liveMarks(live, "none"), g.liveMarks(null, "core"), g.liveMarks(new Map([["core", []]]), "core")], [null, null, null]);
  // What the page hands over is kept until the panel draws; anything but a Map is nothing.
  assert.equal(g.live("nothing"), undefined);
});

test("the graph opens on the capabilities alone, and lists their tests for a reader who chose so in this browser", () => {
  /* Before, every capability stood with all of its tests under it as the page opened: the graph of a real project was
     screens long, and what is worked on now was lost in it. */
  const kept = new Map(), storage = {getItem: key => kept.has(key) ? kept.get(key) : null, setItem: (key, value) => kept.set(key, value)};
  assert.equal(g.testsShown({localStorage: storage}), false);
  g.keepTests({localStorage: storage}, true);
  assert.deepEqual([...kept], [["nanolize.run.graph.tests", "shown"]]);
  assert.equal(g.testsShown({localStorage: storage}), true);
  g.keepTests({localStorage: storage}, false);
  assert.equal(g.testsShown({localStorage: storage}), false);
  // A browser that keeps nothing, or refuses to: no tests listed, and the choice is simply not kept.
  const refusing = {get localStorage() { throw new Error("denied"); }};
  for (const win of [{}, {localStorage: null}, refusing]) {
    assert.equal(g.testsShown(win), false);
    assert.doesNotThrow(() => g.keepTests(win, true));
  }
});

test("Chinese strings fill slots once and fall back to English", () => {
  try {
    assert.equal(g.setLocale("zh-CN"), "zh-CN");
    assert.equal(g.T("{n} tests", {n: 3}), "3 个测试");
    assert.equal(g.T("adapts {name}", {name: "{n}"}), "改写自 {n}", "inserted data is never expanded again");
    assert.equal(g.T("not a translated key"), "not a translated key");
    assert.equal(g.setLocale("fr"), "en");
    assert.equal(g.T("{n} tests", {n: 3}), "3 tests");
  } finally { g.setLocale("en"); }
});

test("every string the panel shows has a Chinese translation", () => {
  const source = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-graph.js"), "utf8");
  const keys = new Set();
  for (const match of source.matchAll(/\bT\("((?:[^"\\]|\\.)*)"/g)) keys.add(JSON.parse('"' + match[1] + '"'));
  for (const match of source.matchAll(/counted\([^,]+, "([^"]+)", "([^"]+)"\)/g)) { keys.add(match[1]); keys.add(match[2]); }
  const {LEGEND, SHORT, GROUPS, MODES, PROBLEMS, TEST_STATE} = g.STRINGS;
  for (const table of [LEGEND.assign, LEGEND.results, SHORT, GROUPS, MODES, PROBLEMS, TEST_STATE.assign, TEST_STATE.results])
    for (const value of Object.values(table)) keys.add(value);
  for (const key of ["Root capability", "Capability group", "Capability", "original", "adapted", "contract", "check", "exit", "output",
    "Round", "Next round", "After selection", "Before selection", "timed_out", "not_run"]) keys.add(key);
  assert.ok(keys.size > 60, "the source scan found the panel's strings");
  // The panel adds its own strings to the page's shared table and translates through it.
  const missing = [...keys].filter(key => !Object.hasOwn(d.ZH, key));
  assert.deepEqual(missing, []);
});

test("the panel reuses the dashboard's helpers, states and mode names instead of copies", () => {
  assert.equal(g.STRINGS.MODES, d.MODES);
  assert.equal(g.T, d.T);
  const source = fs.readFileSync(path.join(__dirname, "../src/nanolize/assets/run-graph.js"), "utf8");
  for (const copy of ["const TERMINAL", "const MODES", "const text =", "function T(", "Initial rewrite"]) assert.ok(!source.includes(copy), copy);
});
