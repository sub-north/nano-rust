// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The overview page's reading of a run (run-progress.js): each capability's state, the scene and the bar.
   First over records written by hand, one for each workflow and corner case; then over every frame of every
   run the repository's replay pages hold (docs/run-page-demo.html: real runs; docs/run-page-cases.html: four
   timelines), which are what /api/run and /api/graph answered at each moment. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const fs = require("node:fs"), path = require("node:path"), zlib = require("node:zlib");
const P = require("../src/nanolize/assets/run-progress.js");
const F = require("../src/nanolize/assets/run-flow.js");
const G = require("../src/nanolize/assets/run-graph.js");
const D = require("../src/nanolize/assets/run-dashboard.js");

const STAGES = P.STAGE_IDS.map(id => ({id, title: id, role: "worker"}));
const MILESTONES = ["mapped", "submitted", "sealed", "candidate", "accepted", "delivered"];
const milestones = (...ids) => MILESTONES.map(id => ({id, reached: ids.includes(id)}));
const upTo = id => milestones(...MILESTONES.slice(0, MILESTONES.indexOf(id) + 1));
const JOB = "a".repeat(32);

/* A small plan: a root, a group with two leaves, and leaves of every kind. */
const check = (name, capabilities, more = {}) => ({name, group: "retained", capabilities, tests_total: 2, tests: [name + ".py::a", name + ".py::b"],
  baseline: "passed", ...more});
function plan(more = {}) {
  return {schema_version: 1, available: true, job_id: JOB, truncated: false, provisional: false,
    nodes: [
      {id: "app", label: "App", parent: null, in_scope: true},
      {id: "core", label: "Core", parent: "app", in_scope: true},
      {id: "io", label: "IO", parent: "core", in_scope: true},
      {id: "parse", label: "Parse", parent: "core", in_scope: true},
      {id: "cli", label: "CLI", parent: "app", in_scope: true},
      {id: "docs", label: "Docs", parent: "app", in_scope: true},                        // no check at all
      {id: "plug", label: "Plugins", parent: "app", in_scope: true, leaf_test: "missing"},  // checks pass, none is a valid leaf test
      {id: "opt", label: "Optional", parent: "app", in_scope: true, leaf_test: "exempted"},
      {id: "extra", label: "Extra", parent: "app", in_scope: false},                      // the selection removed it
    ],
    checks: [check("io-tests", ["io"]), check("parse-tests", ["parse"]), check("cli-tests", ["cli"]),
      check("cli-output", ["cli"], {tests_total: 0, tests: []}), check("plug-tests", ["plug"]), check("opt-tests", ["opt"]),
      check("extra-tests", ["extra"], {group: "retired"}), check("old-io", ["io"], {group: "retired"}), check("global", [])],
    rounds: [], ...more};
}
const LEAVES = ["io", "parse", "cli", "docs", "plug", "opt"];
const all = status => Object.fromEntries(["io-tests", "parse-tests", "cli-tests", "cli-output", "plug-tests", "opt-tests", "global"].map(name => [name, {status}]));
const round = (n, checks, more = {}) => ({n, mode: n === 1 ? "initial" : "behavior_repair", complete: true, status: "regressed", rejected: false, checks, ...more});

/* A view of a controller job at work; `over` replaces its parts. */
function view(over = {}) {
  return {schema_version: 1, project: "demo",
    stages: {discover: {status: "done", steps: []}, scope: {status: "done"}},
    review: {review_id: "b".repeat(32), status: "ready"},
    job: {job_id: JOB, status: "running", phase: "baseline", events: []},
    progress: {freeze: {checkpoint: null}, attempts: [], counters: {}, ledger: {candidates: [], operations: []}},
    model: {stages: STAGES, states: ["done", "done", "active", "pending", "pending", "pending"], current: 2, terminal: false, paused: false},
    flow: {strategy: "controller", steps: [], focus: {state: "active", actor: "worker", stage: "freeze", what: "capture_baseline"},
      milestones: milestones("mapped", "submitted")},
    ...over};
}
const withLedger = (ledger, reached = "sealed", more = {}) => view({  // `reached`: the last milestone, or the list of them
  progress: {freeze: {checkpoint: {phase: "frozen"}}, attempts: [], counters: {}, ledger: {candidates: [], operations: [], ...ledger}},
  flow: {strategy: "controller", steps: [], focus: {state: "active", stage: "rewrite", what: "run_agent"}, milestones: Array.isArray(reached) ? milestones(...reached) : upTo(reached)}, ...more});
const stateOf = (graph, seen, live) => Object.fromEntries([...P.states(graph, seen, live)].map(([id, item]) => [id, item.state]));
const sorted = set => [...set].sort();

test("the index: leaves in scope, checks by capability, the newest round with results", () => {
  const ix = P.index(plan({rounds: [round(1, all("passed")), round(2, {"io-tests": {status: "failed"}}, {complete: false}), round(3, {})]}));
  assert.deepEqual(ix.leaves, LEAVES);
  assert.deepEqual(ix.children.get("app"), ["core", "cli", "docs", "plug", "opt", "extra"]);
  assert.deepEqual(ix.children.get("io"), []);
  assert.equal(ix.nodes.get("cli").label, "CLI");
  assert.deepEqual(ix.checksOf("cli").map(item => item.name), ["cli-tests", "cli-output"]);
  assert.deepEqual(ix.checksOf("app").map(item => item.name), ["global"], "a check naming no capability applies to every root");
  assert.deepEqual(ix.checksOf("nobody"), []);
  assert.equal(ix.latest.n, 2, "the newest round with results, a targeted screen too");
  assert.equal(ix.full.n, 1, "the newest full comparison with results");
  assert.equal(P.index(plan()).latest, null);
});

test("the index takes a plan of one node, a parent that does not exist, a cycle, and no graph at all", () => {
  const one = P.index({nodes: [{id: "only", parent: null}], checks: [check("t", [])]});
  assert.deepEqual(one.leaves, ["only"]);
  assert.deepEqual(one.checksOf("only").map(item => item.name), ["t"]);
  assert.equal(P.states({nodes: [{id: "only", parent: null}], checks: [check("t", [])]}, view(), null).get("only").state, "ready");
  const orphan = P.index({nodes: [{id: "a", parent: "ghost"}, {id: "b", parent: "a"}, {id: "self", parent: "self"}]});
  assert.deepEqual(orphan.roots, ["a", "self"]);
  assert.deepEqual(orphan.leaves, ["b", "self"]);
  const loop = P.index({nodes: [{id: "x", parent: "y"}, {id: "y", parent: "x"}, {id: "z", parent: "y"}]});
  assert.deepEqual(loop.roots, ["x"]);
  assert.deepEqual(sorted(loop.leaves), ["z"]);
  assert.equal(P.states({nodes: [{id: "x", parent: "y"}, {id: "y", parent: "x"}, {id: "z", parent: "y"}]}, view(), null).size, 3);
  // A group whose children were all removed is a leaf; what stands under a removed capability is its own.
  const cut = P.index({nodes: [{id: "g", parent: null}, {id: "c", parent: "g", in_scope: false}, {id: "d", parent: "c"}]});
  assert.deepEqual(cut.leaves, ["g", "d"]);
  for (const junk of [undefined, null, {}, [], "x", 3, {available: false}, {nodes: "no", checks: 4, rounds: {}},
    {nodes: [null, 3, {}, {id: "a"}, {id: "a"}], checks: [null, {name: "c"}, {name: "d", capabilities: "a"}], rounds: [null, {n: 1}, {n: 2, checks: null}]}]) {
    const ix = P.index(junk);
    assert.ok(ix.nodes instanceof Map && ix.children instanceof Map && Array.isArray(ix.leaves));
    assert.equal(ix.latest, null);
    assert.ok(P.states(junk, view(), null) instanceof Map);
    assert.ok(P.written(view(), junk) instanceof Set);
    assert.equal(typeof P.progress(view(), junk).percent, "number");
    assert.ok(P.SCENES.includes(P.scene(view(), junk, junk).name));
  }
});

test("nodeAssignment and nodeRound say what the function graph's say", () => {
  const graph = plan({rounds: [round(1, {...all("passed"), "cli-tests": {status: "failed", failed_tests: ["cli-tests.py::a"]}}),
    round(2, all("passed"), {status: "environment_changed"}), round(3, {})]});
  graph.checks.push({name: "adapted", group: "retained", capabilities: ["parse"], adapts: "legacy", baseline: "unstable"},
    {name: "legacy", group: "needs_adaptation", capabilities: ["parse"], baseline: "not_run"}, {name: "ghost", group: "retained", capabilities: ["missing"]});
  same(graph);
  const ix = P.index(graph);
  assert.equal(P.nodeAssignment(ix, "io").status, "passed");
  assert.equal(P.nodeAssignment(ix, "parse").status, "partial", "an unstable oracle beside a pass");
  assert.equal(P.nodeAssignment(ix, "docs").status, "untested");
  assert.equal(P.nodeAssignment(ix, "extra").status, "retired");
  assert.equal(P.nodeRound(ix, "cli", graph.rounds[0]).status, "failed");
  assert.equal(P.nodeRound(ix, "io", graph.rounds[1]).status, "partial", "a pass of a round that is not verified");
  assert.equal(P.nodeRound(ix, "io", graph.rounds[2]).status, "pending");
  assert.equal(P.nodeRound(ix, "io", null).status, "pending");
});

/* Every capability of ``graph`` in every round, and with no round: the two modules agree, and the function
   graph's own functions read this module's index (which is how run-graph.js can call these). */
function same(graph) {
  const mine = P.index(graph), theirs = G.graphIndex(graph);
  const names = found => ({...found, checks: found.checks.map(item => item.name), live: found.live.map(item => item.name)});
  for (const id of [...mine.nodes.keys(), "no-such-capability"]) {
    assert.deepEqual(names(P.nodeAssignment(mine, id)), names(G.nodeAssignment(theirs, id)), "assignment of " + id);
    assert.deepEqual(names(G.nodeAssignment(mine, id)), names(G.nodeAssignment(theirs, id)), "their assignment over this index: " + id);
    for (const item of [...theirs.rounds, null]) {
      assert.deepEqual(names(P.nodeRound(mine, id, item)), names(G.nodeRound(theirs, id, item)), "round of " + id);
      assert.deepEqual(names(P.nodeRound(theirs, id, item)), names(G.nodeRound(theirs, id, item)), "this round over their index: " + id);
    }
  }
  const finished = theirs.rounds.filter(item => Object.keys(item.checks).length > 0);
  assert.equal(mine.latest, finished.length ? mine.rounds[theirs.rounds.indexOf(finished[finished.length - 1])] : null);
}

test("a leaf's state: selected, tests ready, written, passing, failing", () => {
  const pending = plan();
  for (const item of pending.checks) item.baseline = null;
  assert.deepEqual(stateOf(pending, view()), {app: "dim", core: "dim", io: "dim", parse: "dim", cli: "dim", docs: "dim", plug: "dim", opt: "dim", extra: "out"},
    "before the baseline every selected capability is dim");
  const ready = P.states(plan(), view(), null);
  assert.deepEqual(stateOf(plan(), view()), {app: "dim", core: "ready", io: "ready", parse: "ready", cli: "ready", docs: "dim", plug: "dim", opt: "dim", extra: "out"});
  // While the tests are still designed (the contract is not sealed) a leaf without a valid test is not ready, which is no gap.
  assert.deepEqual(["docs", "plug", "io", "core"].map(id => ready.get(id).gap), [false, false, false, false]);
  assert.deepEqual([ready.get("opt").gap, ready.get("opt").ready], [true, false], "an exempted leaf is settled from the start: it cannot be verified, and no test of it will ever be ready");
  assert.equal(ready.get("app").gap, true, "a group has the gaps of its leaves");
  // Sealed: what a leaf lacks is settled.
  const sealed = P.states(plan(), withLedger({}), null);
  assert.equal(sealed.get("docs").gap, true, "a leaf with no check cannot be verified");
  assert.equal(sealed.get("plug").gap, true, "nor one without a valid leaf test, though its checks pass on the original");
  assert.deepEqual([sealed.get("opt").gap, sealed.get("io").gap, sealed.get("core").gap, sealed.get("docs").state, sealed.get("plug").state], [true, false, false, "dim", "dim"]);
  // Tests a designer added wait for their first run on the original: what was ready stays ready; a check that
  // failed on the original, or no result at all, is not ready.
  const designing = plan();
  designing.checks.push(check("io-designed", ["io"], {baseline: null}), check("parse-broken", ["parse"], {baseline: "failed"}), check("docs-designed", ["docs"], {baseline: null}));
  assert.deepEqual(["io", "parse", "docs"].map(id => P.states(designing, view(), null).get(id).state), ["ready", "dim", "dim"]);
  assert.deepEqual(ready.get("io").tests, {total: 2, passed: 0}, "retired checks are not counted");
  assert.deepEqual(ready.get("cli").tests, {total: 3, passed: 0}, "a check without test ids is one test");
  assert.deepEqual(ready.get("core").tests, {total: 4, passed: 0});
  assert.deepEqual(ready.get("app").tests, {total: 13, passed: 0}, "a group's tests: its own checks and those under it, each once");
  assert.deepEqual(ready.get("extra"), {state: "out", gap: false, live: null, tests: {total: 0, passed: 0}, leaf: false});

  const wrote = withLedger({candidates: [{id: "candidate-1", made: {by: "author"}}]}, "candidate");
  assert.deepEqual(stateOf(plan(), wrote), {app: "wrote", core: "wrote", io: "wrote", parse: "wrote", cli: "wrote", docs: "wrote", plug: "wrote", opt: "wrote", extra: "out"});
  const first = plan({rounds: [round(1, {...all("passed"), "cli-tests": {status: "failed", failed_tests: ["cli-tests.py::a"]}})]});
  const after = P.states(first, wrote, null);
  assert.deepEqual(stateOf(first, wrote), {app: "fail", core: "pass", io: "pass", parse: "pass", cli: "fail", docs: "wrote", plug: "wrote", opt: "wrote", extra: "out"});
  assert.equal(after.get("plug").gap, true, "written and passing its checks, without a valid leaf test: never a pass");
  assert.equal(after.get("docs").gap, true);
  assert.equal(after.get("io").gap, false);
  assert.deepEqual(after.get("cli").tests, {total: 3, passed: 2}, "of a failed check the tests it named failed");
  assert.deepEqual(after.get("io").tests, {total: 2, passed: 2});
  assert.equal(after.get("cli").result, "failed");
  for (const item of P.states(first, wrote, null).values()) assert.ok(P.STATES.includes(item.state));
});

test("the color follows the newest full comparison: a repair that regresses, a screen, an unreadable record", () => {
  const wrote = withLedger({candidates: [{id: "candidate-1"}]}, "candidate");
  const rounds = [round(1, {...all("passed"), "cli-tests": {status: "failed"}}), round(2, all("passed"), {status: "checks_passed"})];
  assert.equal(stateOf(plan({rounds}), wrote).cli, "pass");
  const worse = [...rounds, round(3, {...all("passed"), "io-tests": {status: "failed"}, "parse-tests": {status: "failed"}})];
  assert.deepEqual(stateOf(plan({rounds: worse}), wrote), {app: "fail", core: "fail", io: "fail", parse: "fail", cli: "pass", docs: "wrote", plug: "wrote", opt: "wrote", extra: "out"});
  // The bar keeps the best comparison; the counts are of now.
  const best = P.progress(wrote, plan({rounds})), now = P.progress(wrote, plan({rounds: worse}));
  assert.equal(now.percent, best.percent);
  assert.deepEqual([best.counts.pass, now.counts.pass, now.counts.fail], [3, 1, 2]);
  // A targeted screen ran one check: what it did not run is not taken back. A record too large to read and a
  // round that still runs have no results, and a rejected round neither.
  const screen = [...rounds, round(3, {"io-tests": {status: "failed"}}, {complete: false}), round(4, {}, {status: null, unreadable: {reason: "too_large", bytes: 1}}),
    round(5, {}, {rejected: true}), round(6, {}, {status: null})];
  assert.deepEqual(stateOf(plan({rounds: screen}), wrote), stateOf(plan({rounds}), wrote));
  assert.equal(P.index(plan({rounds: screen})).latest.n, 3);
  // A comparison that left a part of a leaf's checks untested, or a round that is not verified: written, a gap.
  const partly = P.states(plan({rounds: [round(1, {"io-tests": {status: "passed"}, "cli-tests": {status: "passed"}})]}), wrote, null);
  assert.deepEqual([partly.get("io").state, partly.get("cli").state, partly.get("cli").gap, partly.get("parse").state, partly.get("parse").gap],
    ["pass", "wrote", true, "wrote", true]);
  const unverified = P.states(plan({rounds: [round(1, all("passed"), {status: "environment_changed"})]}), wrote, null);
  assert.deepEqual([unverified.get("io").state, unverified.get("io").gap, unverified.get("io").tests.passed], ["wrote", true, 0]);
  // A comparison that names its own conclusion of each capability decides: unverified as a whole (one capability
  // has no criterion), it still says which ones passed, and those are passing, their tests counted as they ran.
  const named = P.states(plan({rounds: [round(1, all("passed"), {status: "unverified", capabilities: {io: "passed", cli: "unverified"}})]}), wrote, null);
  assert.deepEqual([named.get("io").state, named.get("io").gap, named.get("io").verdict], ["pass", false, "passed"]);
  assert.ok(named.get("io").tests.passed > 0, "the tests of a capability the comparison passed are counted");
  assert.deepEqual([named.get("cli").state, named.get("cli").gap], ["wrote", true], "one the comparison could not verify is a gap");
  const fell = P.states(plan({rounds: [round(1, all("passed"), {status: "regressed", capabilities: {io: "regressed"}})]}), wrote, null);
  assert.equal(fell.get("io").state, "fail", "the comparison's own regression shows");
});

test("written: one author call writes everything (a fixed job, a controller job), by the first candidate", () => {
  const graph = plan();
  // A fixed job has no ledger: its first attempt's saved output is the first candidate.
  const fixed = over => view({progress: {freeze: {checkpoint: {phase: "frozen"}}, attempts: over, counters: {}}, flow: undefined,
    job: {job_id: JOB, status: "running", phase: "refactoring", events: []}});
  assert.deepEqual(sorted(P.written(fixed([{n: 1, head: null}]), graph)), []);
  assert.deepEqual(sorted(P.written(fixed([{n: 1, head: "0584a6005c"}]), graph)), sorted(LEAVES));
  assert.equal(P.progress(fixed([{n: 1, head: null}]), graph).percent, 45, "sealed, by the freeze's checkpoint where the view has no flow");
  assert.equal(P.progress(fixed([{n: 1, head: "0584a6005c"}]), graph).percent, 70);
  // A controller job: its ledger's candidates.
  assert.deepEqual(sorted(P.written(withLedger({}), graph)), []);
  assert.deepEqual(sorted(P.written(withLedger({candidates: [{id: "candidate-1"}]}, "candidate"), graph)), sorted(LEAVES));
  assert.deepEqual(sorted(P.written(view({job: null}), graph)), [], "no job has written anything");
});

test("written: scope by scope, from a parallel group's requests and from author calls that run by themselves", () => {
  const graph = plan();
  const layers = (a, b) => [{number: 1, scopes: ["scope-1"], state: a}, {number: 2, scopes: ["scope-2", "scope-3"], state: b}];
  const request = (scope, capabilities, state, status, more = {}) => ({scope, capabilities, state, status, role: "implement", ...more});
  const group = (status, requests) => ({id: "op-9", kind: "split", status, requests});
  const going = withLedger({layers: layers("active", "pending"), groups: [group("running", [
    request("scope-1", ["io", "parse", "core"], "ended", "completed"), request("scope-2", ["cli"], "running", null),
    request("scope-3", ["docs"], "ended", "failed"), request(null, ["plug"], "ended", "completed", {role: "reviewer"})])]});
  assert.deepEqual(sorted(P.written(going, graph)), ["io", "parse"], "the requests whose author completed, leaves only; a reviewer writes nothing");
  assert.deepEqual(stateOf(graph, going), {app: "dim", core: "wrote", io: "wrote", parse: "wrote", cli: "ready", docs: "dim", plug: "dim", opt: "dim", extra: "out"});
  assert.equal(P.progress(going, graph).percent, 12 + 6 + 27 + Math.round(25 * 2 / 6));
  // Every layer written: everything is, also what no request named (the page is told twenty ids of a scope).
  const done = withLedger({layers: layers("done", "done"), candidates: [{id: "candidate-1"}], groups: going.progress.ledger.groups}, "candidate");
  assert.deepEqual(sorted(P.written(done, graph)), sorted(LEAVES));
  // A first candidate is not the whole job where it writes by layers: a workspace's candidate holds one scope.
  const partial = withLedger({layers: layers("done", "active"), candidates: [{id: "candidate-1"}], groups: going.progress.ledger.groups}, "candidate");
  assert.deepEqual(sorted(P.written(partial, graph)), ["io", "parse"]);
  // Author calls that run by themselves (parallel off): the page's ledger says what each writes, the flow how it ended.
  const step = (id, state, outcome, more = {}) => ({kind: "tool", id, tool: "run_agent", state, outcome, detail: {role: "implement", ...more}});
  const calls = steps => withLedger({layers: layers("active", "pending"), writes: {"op-1": ["io", "parse"], "op-2": ["cli"], "op-3": ["docs"], "op-4": ["opt"]},
    operations: [{id: "op-4", tool: "run_agent", status: "running"}]}, "sealed",
  {flow: {strategy: "controller", steps, focus: {state: "active", stage: "rewrite", what: "run_agent"}, milestones: upTo("sealed")}});
  assert.deepEqual(sorted(P.written(calls([step("op-1", "done", "completed"), step("op-2", "done", "failed"), step("op-3", "active", "running")]), graph)),
    ["io", "parse"], "a call that failed, one that runs and one whose step is gone while it still runs wrote nothing");
  assert.deepEqual(sorted(P.written(calls([step("op-3", "done", "completed", {role: "reviewer"})]), graph)), ["cli", "io", "parse"],
    "a call the flow no longer lists counts once it does not run; a reviewer's does not");
  // A layer that is written, whose scope a step names: the draft job's steps name it too.
  const named = withLedger({layers: layers("done", "pending")}, "sealed",
    {draft: {status: "running", steps: [{kind: "tool", tool: "run_parallel_agents", state: "done", detail: {authors: [{scope: "scope-1", capabilities: ["io", "parse"]}]}}]}});
  assert.deepEqual(sorted(P.written(named, graph)), ["io", "parse"]);
});

test("a pair: what the draft job's authors completed is written as they end, and the main job's import makes it whole", () => {
  const graph = plan();
  const group = (state, second) => ({kind: "tool", id: "op-5", tool: "run_parallel_agents", state, detail: {group: "split", role: "implement", authors: [
    {scope: "scope-1", state: "ended", status: "completed", capabilities: ["io", "parse"]}, second]}});
  const draft = {job_id: "d".repeat(32), status: "running", phase: "workspace_agents", steps: [group("active", {scope: "scope-2", state: "running", capabilities: ["cli"]})]};
  const main = view({draft, progress: {freeze: {checkpoint: null}, attempts: [], counters: {}, ledger: {candidates: [], operations: [],
    layers: [{number: 1, scopes: ["scope-1"], state: "pending"}, {number: 2, scopes: ["scope-2"], state: "pending"}]}}});
  const live = F.liveLeaves(main), found = P.states(graph, main, live);
  assert.deepEqual(sorted(P.written(main, graph)), ["io", "parse"], "the author of the draft job's group that completed; the one that still runs has written nothing");
  assert.deepEqual(stateOf(graph, main, live), {...stateOf(graph, view()), io: "wrote", parse: "wrote", core: "wrote"}, "the draft job writes in the main job's place");
  assert.equal(found.get("io").live, live.get("io"));
  assert.deepEqual(found.get("cli").live.map(mark => [mark.job, mark.look]), [["draft", "running"]]);
  assert.equal(found.get("docs").live, null);
  assert.deepEqual(P.liveLook(found.get("cli").live), {look: "running", words: found.get("cli").live[0].word, draft: true});
  assert.equal(P.liveLook(null), null);
  const bar = P.progress(main, graph, found);
  assert.deepEqual([bar.counts.wrote, bar.parts.rewrite], [2, 2 / 6], "the bar moves as the draft job's authors end");
  // Every author of the draft job ended and the main job has not imported yet: all of it is written, and the
  // rewrite's share is short of full until the main job holds it.
  const ready = {...draft, status: "draft_ready", steps: [group("done", {scope: "scope-2", state: "ended", status: "completed", capabilities: ["cli", "docs", "plug", "opt"]})]};
  const waiting = {...main, draft: ready};
  assert.deepEqual(sorted(P.written(waiting, graph)), sorted(LEAVES));
  assert.equal(P.progress(waiting, graph).parts.rewrite, .95);
  // An author of the group that failed wrote nothing; neither did a reviewer's group.
  assert.deepEqual(sorted(P.written({...main, draft: {...draft, steps: [group("done", {scope: "scope-2", state: "ended", status: "failed", capabilities: ["cli"]})]}}, graph)), ["io", "parse"]);
  const reviewing = group("done", {scope: "scope-2", state: "ended", status: "completed", capabilities: ["cli"]});
  assert.deepEqual(sorted(P.written({...main, draft: {...draft, steps: [{...reviewing, detail: {...reviewing.detail, role: "reviewer"}}]}}, graph)), []);
  // A draft job that writes with one author call at a time (parallel off): each call that completed.
  const call = (state, outcome, more = {}) => ({kind: "tool", id: "impl-scope-1", tool: "run_agent", state, outcome, detail: {role: "implement", scope: "scope-1", writes: ["io", "parse"], ...more}});
  const serial = steps => ({...main, draft: {...draft, steps}});
  assert.deepEqual(sorted(P.written(serial([call("active", "running")]), graph)), []);
  assert.deepEqual(sorted(P.written(serial([call("done", "completed")]), graph)), ["io", "parse"]);
  assert.deepEqual(sorted(P.written(serial([call("done", "failed")]), graph)), []);
  assert.deepEqual(sorted(P.written(serial([call("done", "completed", {role: "reviewer"})]), graph)), []);
  // A draft job that failed or was cancelled gives nothing: the main job writes the first implementation itself.
  for (const status of ["failed", "cancelled"]) assert.deepEqual(sorted(P.written({...main, draft: {...draft, status}}, graph)), [], status);
  // The import saves a candidate and fills the layers: everything is written.
  const imported = withLedger({candidates: [{id: "candidate-1", made: {by: "draft"}}],
    layers: [{number: 1, scopes: ["scope-1"], state: "done"}, {number: 2, scopes: ["scope-2"], state: "done"}]}, "candidate", {draft: {...draft, status: "draft_ready", steps: []}});
  assert.deepEqual(sorted(P.written(imported, graph)), sorted(LEAVES));
  assert.equal(P.progress(imported, graph).parts.rewrite, 1);
  // An import that integration refused: the layers are gaps, nothing is written.
  const refused = withLedger({layers: [{number: 1, scopes: ["scope-1"], state: "gap"}, {number: 2, scopes: ["scope-2"], state: "gap"}]});
  assert.deepEqual(sorted(P.written(refused, graph)), []);
  // The main job's own marks pass through as well, and a map that is no map marks nothing.
  assert.equal(P.states(graph, main, {io: []}).get("io").live, null);
});

test("while tests are designed a leaf is ready once its own designer ended; an exempted leaf never is", () => {
  const graph = plan(), STEPS = ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"];
  const at = (freeze, step, steps = STEPS) => view({job: {job_id: JOB, status: "running", phase: "baseline", events: [], ...(step ? {step_progress: step} : {})},
    progress: {freeze: {checkpoint: null, workspace: {freeze_steps: steps}, baseline: {status: "ready"}, ...freeze}, attempts: [], counters: {}, ledger: {candidates: [], operations: []}}});
  const ready = seen => LEAVES.filter(id => P.states(graph, seen, null).get(id).ready);
  const session = (leaf, state, round = 1) => ({leaf, round, batch: 1, state, status: state === "ended" ? "completed" : null});
  const designers = (more = {}) => ({tool: "design_leaf_tests", stage: "designers", round: 1, ...more});
  const VALID = ["io", "parse", "cli"];   // the leaves whose checks passed on the original (docs has none, plug no valid one, opt is exempted)
  // The first baseline is captured and the design has not named its sessions: which leaves it writes tests for is not known.
  assert.deepEqual(ready(at({})), []);
  assert.deepEqual(ready(at({}, designers(), [])), [], "a design call that runs says that this freeze designs");
  // A freeze that designs no tests: the baseline says it all. So does a view that says nothing of its steps.
  assert.deepEqual(ready(at({}, null, ["create_workspace", "capture_baseline", "seal_contract"])), VALID);
  assert.deepEqual(ready(view()), VALID);
  // Two sessions, both listed: the leaves the design left alone are ready, the designed ones as their sessions end.
  const two = [session("io", "running"), session("docs", "running")];
  assert.deepEqual(ready(at({design_sessions: {sessions: two}}, designers({leaves: 2, sessions: 2}))), ["parse", "cli"]);
  assert.deepEqual(ready(at({design_sessions: {sessions: [session("io", "ended"), session("docs", "running")]}}, designers({leaves: 2, sessions: 2}))), VALID);
  // A session waits for a free slot (two of three are listed), or the step does not say how many there are: a
  // leaf with no session listed may still get one, and is not ready yet.
  assert.deepEqual(ready(at({design_sessions: {sessions: two}}, designers({leaves: 3, sessions: 3}))), []);
  assert.deepEqual(ready(at({design_sessions: {sessions: [session("io", "ended"), session("docs", "running")]}}, designers())), ["io"]);
  // A leaf with two sessions is ready when both ended.
  assert.deepEqual(ready(at({design_sessions: {sessions: [session("io", "ended"), {...session("io", "running"), batch: 2}]}}, designers({leaves: 1, sessions: 2}))), ["parse", "cli"]);
  // After the designers (the trial, the review) the list is whole.
  assert.deepEqual(ready(at({design_sessions: {sessions: [session("io", "ended"), session("docs", "ended")]}}, {tool: "design_leaf_tests", stage: "trial", round: 1})), VALID);
  // A later round mends what the first wrote: nothing is taken back.
  assert.deepEqual(ready(at({design_sessions: {sessions: [session("io", "running", 2)]}}, designers({round: 2, sessions: 1}))), VALID);
  // The designed tests are recorded, a design call is done, the contract is sealed: nothing is awaited.
  assert.deepEqual(ready(at({designed_tests: {recorded: true}, design_sessions: {sessions: two}})), VALID);
  assert.deepEqual(ready(at({design_calls: [{outcome: "done"}], design_sessions: {sessions: two}})), VALID);
  assert.deepEqual(ready(withLedger({})), VALID);
  // The count under the bar never goes back through these moments.
  const course = [at({}), at({design_sessions: {sessions: two}}, designers({sessions: 2})), at({design_sessions: {sessions: [session("io", "ended"), session("docs", "running")]}}, designers({sessions: 2})),
    at({design_sessions: {sessions: [session("io", "ended"), session("docs", "ended")]}}, {tool: "design_leaf_tests", stage: "trial", round: 1}), withLedger({})].map(seen => P.progress(seen, graph).counts.ready);
  assert.deepEqual(course, [0, 2, 3, 3, 3]);
  // An exempted leaf has no test and none will come: never ready, and settled from the start as one that cannot be verified.
  for (const seen of [view(), at({}), withLedger({})]) assert.deepEqual([P.states(graph, seen, null).get("opt").ready, P.states(graph, seen, null).get("opt").gap], [false, true]);
});

test("the scene: mapping, cloud, select, kept, done", () => {
  const none = {available: false}, there = {available: true};
  const before = (over = {}) => view({job: null, review: null, stages: {discover: {status: "active", steps: []}, scope: {status: "pending"}},
    model: {stages: STAGES, states: ["active", "pending", "pending", "pending", "pending", "pending"], current: 0, terminal: false, paused: false},
    flow: {steps: [], focus: {state: "active", actor: "host", stage: "discover", what: "graph"}, milestones: milestones()}, ...over});
  const plain = (name, more = {}) => ({name, outcome: null, attention: false, unattended: false, waits: null, ...more});
  // No review yet.
  assert.deepEqual(P.scene(before(), none, null), plain("mapping"));
  assert.deepEqual(P.scene(before(), undefined, undefined), plain("mapping"));
  assert.deepEqual(P.scene(before({stages: {discover: {status: "done"}, scope: {status: "pending"}}}), there, {available: false}), plain("cloud"),
    "the plan is there and nobody is asked yet");
  // The review waits for Submit.
  const asked = before({review: {status: "ready"}, stages: {discover: {status: "done"}, scope: {status: "active"}},
    flow: {steps: [], focus: {state: "attention", actor: "owner", stage: "scope", what: "submit"}, milestones: milestones("mapped")}});
  assert.deepEqual(P.scene(asked, there, null), plain("select", {attention: true, waits: {what: "submit", stage: "scope"}}));
  assert.deepEqual(P.scene(asked, none, null), plain("mapping", {attention: true, waits: {what: "submit", stage: "scope"}}),
    "nothing to select from: the notice leads to the detail page");
  // A run nobody attends: the host agent submits, nobody is asked.
  const alone = {...asked, review: {status: "ready", unattended: true}};
  assert.deepEqual(P.scene(alone, there, null), plain("cloud", {unattended: true}));
  assert.deepEqual(P.scene({...alone, flow: {steps: [], focus: {state: "active", actor: "host", stage: "scope", what: "submit"}}}, there, null), plain("cloud", {unattended: true}));
  // A job: queued, preparing with a provisional graph, at work.
  const queued = view({job: {job_id: JOB, status: "queued", phase: "queued", events: []}, flow: {steps: [], focus: {state: "waiting", actor: "worker", stage: "freeze", what: "queued"}}});
  assert.deepEqual(P.scene(queued, there, {available: true, provisional: true, nodes: []}), plain("kept"));
  assert.deepEqual(P.scene(view(), none, null), plain("kept"));
  assert.deepEqual(P.scene(view({review: {status: "ready", unattended: true}}), there, plan()), plain("kept", {unattended: true}));
  assert.deepEqual(P.scene(view({job: {status: "unavailable", events: []}}), there, null), plain("kept"), "a job whose record cannot be read is not ended");
  assert.deepEqual(P.scene(view({job: null}), there, {available: true, job_id: JOB}), plain("kept"), "the graph already has the job");
  // Paused: for its owner's answer, and by its owner.
  const paused = (reason, what) => view({job: {job_id: JOB, status: "paused", phase: "awaiting_owner", pause: {reason, awaiting: ["q-1"]}, events: []},
    model: {stages: STAGES, states: ["done", "done", "done", "paused", "pending", "pending"], current: 3, terminal: false, paused: true},
    flow: {steps: [], focus: what ? {state: "attention", actor: "owner", stage: "rewrite", what} : {}}});
  assert.deepEqual(P.scene(paused("awaiting_clarification", "awaiting_clarification"), there, plan()),
    plain("kept", {attention: true, waits: {what: "awaiting_clarification", stage: "rewrite"}}));
  assert.deepEqual(P.scene(paused("owner_hold", "owner_hold"), there, plan()), plain("kept", {attention: true, waits: {what: "owner_hold", stage: "rewrite"}}));
  assert.deepEqual(P.scene(paused("budget", null), there, plan()), plain("kept", {attention: true, waits: {what: "budget", stage: null}}), "without a flow, by the job's own record");
  // Ended.
  const ended = status => view({job: {job_id: JOB, status, phase: "completed", events: []}, model: {stages: STAGES, states: [], current: 5, terminal: true, paused: false},
    flow: {steps: [], focus: {state: "ended", actor: null, stage: "deliver", what: status}}});
  const outcomes = {succeeded: "ok", completed_with_gaps: "gaps", delivered_with_failures: "failed", failed: "failed", cancelled: "stopped"};
  for (const [status, outcome] of Object.entries(outcomes)) assert.deepEqual(P.scene(ended(status), there, plan()), plain("done", {outcome}), status);
  // A discovery or a review that failed before any job.
  assert.deepEqual(P.scene(before({stages: {discover: {status: "failed"}, scope: {status: "pending"}}}), none, null), plain("mapping", {outcome: "failed"}));
  assert.deepEqual(P.scene({...asked, review: {status: "stopped"}, model: {states: ["done", "failed"]}}, there, null), plain("cloud", {outcome: "failed"}));
  for (const junk of [undefined, null, {}, [], "x", {job: "x"}, {job: {}, model: null, flow: 4, review: []}]) {
    const found = P.scene(junk, junk, junk);
    assert.ok(P.SCENES.includes(found.name) && typeof found.attention === "boolean" && typeof found.unattended === "boolean");
  }
});

test("the bar: each stage's share, and what it says of a run that ended", () => {
  const graph = plan(), none = {schema_version: 1, available: false};
  const steps = (...statuses) => statuses.map((status, at) => ({id: "s" + at, status}));
  const discover = list => view({job: null, review: null, stages: {discover: {status: "active", steps: list}, scope: {status: "pending"}},
    model: {stages: STAGES, states: ["active", "pending", "pending", "pending", "pending", "pending"], current: 0, terminal: false, paused: false},
    flow: {steps: [], focus: {state: "active", stage: "discover"}, milestones: milestones()}});
  assert.deepEqual(P.progress(discover([]), none), {percent: 0, stage: {n: 1, id: "discover", of: 6}, counts: {leaves: 0, kept: 0, all: 0, ready: 0, wrote: 0, pass: 0, fail: 0, gap: 0, unlisted: 0},
    tone: "run", job: null, parts: {discover: 0, scope: 0, freeze: 0, rewrite: 0, verify: 0, deliver: 0}});
  assert.equal(P.progress(discover(steps("done", "done", "skipped", "active", "pending", "pending", "pending", "pending", "pending")), none).percent, 4);
  assert.equal(P.progress(discover(steps("done", "done", "done", "done", "done", "done", "done", "done", "failed")), none).percent, 11);
  // The records list a step once it began: the share is counted of the discovery's nine steps, not of those listed,
  // so it does not fall when the next step begins. A step that runs again after a later one was done still counts.
  assert.equal(P.DISCOVER_STEPS, D.DISCOVER_STEPS.length);
  assert.deepEqual([steps("done", "done", "done", "active"), steps("done", "done", "done", "done", "skipped", "active"), steps("done", "done", "done", "done", "skipped", "done", "done", "active", "active")]
    .map(list => P.progress(discover(list), none).percent), [4, 7, 9]);
  assert.equal(P.progress(discover(steps("done", "active", "done", "done")), none).percent, P.progress(discover(steps("done", "done", "done", "done")), none).percent);
  assert.equal(P.progress(discover(steps("pending", "active", "done")), none).percent, Math.round(12 * 2 / 9), "a step that has not begun is not done because a later one is");
  const mapped = view({job: null, model: {stages: STAGES, states: ["done", "active"], current: 1}, flow: {steps: [], milestones: milestones("mapped")}});
  assert.deepEqual([P.progress(mapped, none).percent, P.progress(mapped, none).stage.n], [12, 2]);
  // Submitted: queued, then preparing with the submitted plan (provisional: no baseline yet).
  const provisional = plan({provisional: true});
  for (const item of provisional.checks) item.baseline = null;
  const queued = view({job: {job_id: JOB, status: "queued", phase: "queued", events: []}, model: {stages: STAGES, states: ["done", "done"], current: 1}});
  assert.deepEqual([P.progress(queued, provisional).percent, P.progress(queued, provisional).counts.ready], [18, 0]);
  assert.equal(P.progress(queued, none).percent, 18);
  // Freeze, in a view without the freeze's own account: the leaves whose tests are ready (an exempted leaf among
  // them, which is the one gap that is settled before the contract is sealed); sealed fills it.
  assert.equal(P.progress(view(), graph).percent, 12 + 6 + Math.round(27 * 3 / 6), "an exempted leaf is no part of what the freeze prepares");
  assert.deepEqual(P.progress(view(), graph).counts, {leaves: 6, kept: 0, all: 7, ready: 3, wrote: 0, pass: 0, fail: 0, gap: 1, unlisted: 0});
  // Designed tests that wait for their first run on the original take nothing back: not the count, not the bar.
  const designing = plan();
  designing.checks.push(check("io-designed", ["io"], {baseline: null}));
  assert.deepEqual([P.progress(view(), designing).counts.ready, P.progress(view(), designing).percent], [3, 12 + 6 + Math.round(27 * 3 / 6)]);
  assert.equal(P.progress(withLedger({}), graph).percent, 45);
  assert.deepEqual(P.progress(withLedger({}), graph).counts, {leaves: 6, kept: 0, all: 7, ready: 3, wrote: 0, pass: 0, fail: 0, gap: 3, unlisted: 0}, "sealed: the gaps are settled");
  // Rewrite and verify.
  const wrote = withLedger({candidates: [{id: "candidate-1"}]}, "candidate");
  assert.equal(P.progress(wrote, graph).percent, 70);
  const failing = plan({rounds: [round(1, {...all("passed"), "cli-tests": {status: "failed"}})]});
  assert.equal(P.progress(wrote, failing).percent, 70 + Math.round(25 * 2 / 6));
  assert.deepEqual(P.progress(wrote, failing).counts, {leaves: 6, kept: 0, all: 7, ready: 3, wrote: 6, pass: 2, fail: 1, gap: 3, unlisted: 0});
  const accepted = withLedger({candidates: [{id: "candidate-1", accepted: true}]}, "accepted");
  assert.equal(P.progress(accepted, failing).percent, 95, "accepted: the verification's share is full, whatever cannot be verified");
  // Performance acceptance on: its phases are the verification's, and its records change nothing here.
  const measured = withLedger({candidates: [{id: "candidate-1"}]}, "candidate", {job: {job_id: JOB, status: "running", phase: "performance_repair", events: []},
    model: {stages: STAGES, states: ["done", "done", "done", "looped", "active", "pending"], current: 4, loops: {repair: 1, optimize: 0, performance_repair: 2}}});
  measured.progress.attempts = [{n: 1, head: "abc", performance: {status: "slower", benchmarks: 3}}];
  measured.progress.counters = {performance_repair_attempts: 2};
  measured.progress.limits = {performance: {max_repairs: 3}};
  assert.deepEqual([P.progress(measured, failing).percent, P.progress(measured, failing).stage], [78, {n: 5, id: "verify", of: 6}]);
  // A lap back to the freeze or to the rewrite keeps the bar and names the stage the run is in.
  const lap = (current, states) => ({...wrote, model: {stages: STAGES, states, current, terminal: false, paused: false}});
  assert.deepEqual([P.progress(lap(2, ["done", "done", "active", "looped", "looped", "pending"]), failing).percent,
    P.progress(lap(2, ["done", "done", "active", "looped", "looped", "pending"]), failing).stage.id], [78, "freeze"]);
  assert.deepEqual([P.progress(lap(3, ["done", "done", "done", "active", "looped", "pending"]), failing).percent,
    P.progress(lap(3, ["done", "done", "done", "active", "looped", "pending"]), failing).stage.id], [78, "rewrite"]);
  const refrozen = plan({rounds: failing.rounds});
  for (const item of refrozen.checks) item.baseline = null;  // the baseline is captured again
  assert.equal(P.progress(lap(2, ["done", "done", "active", "looped", "looped", "pending"]), refrozen).percent, 78);
  // The ends.
  const ended = (status, states, reached, ledger = {candidates: [{id: "candidate-1"}]}) => withLedger(ledger, reached, {
    job: {job_id: JOB, status, phase: "completed", events: []}, model: {stages: STAGES, states, current: 5, terminal: true, paused: false}});
  const passing = plan({rounds: [...failing.rounds, round(2, all("passed"), {status: "checks_passed"})]});
  const ok = P.progress(ended("succeeded", ["done", "done", "done", "done", "done", "done"], "delivered"), passing);
  assert.deepEqual([ok.percent, ok.tone, ok.stage.n], [100, "ok", 6]);
  const gaps = P.progress(ended("completed_with_gaps", ["done", "done", "done", "done", "done", "gap"], "delivered"), passing);
  assert.deepEqual([gaps.percent, gaps.tone, gaps.counts.pass, gaps.counts.gap], [100, "warn", 3, 3]);
  // A delivery with failures: no candidate's behavior was accepted.
  const unaccepted = MILESTONES.filter(id => id !== "accepted");
  const delivered = P.progress(ended("delivered_with_failures", ["done", "done", "done", "done", "failed", "gap"], unaccepted), failing);
  assert.deepEqual([delivered.percent, delivered.tone, delivered.stage.id], [83, "bad", "deliver"], "it delivered: the delivery's share, and the checks that pass");
  const allPass = plan({nodes: plan().nodes.filter(node => ["app", "io", "cli"].includes(node.id)).map(node => ({...node, parent: node.id === "app" ? null : "app"})),
    rounds: [round(1, all("passed"), {status: "checks_passed"})]});
  assert.equal(P.progress(ended("delivered_with_failures", [], unaccepted), allPass).percent, 99, "100 is said of a delivery that was accepted alone");
  const failed = P.progress(ended("failed", ["done", "done", "done", "done", "failed", "failed"], "candidate"), failing);
  assert.deepEqual([failed.percent, failed.tone, failed.stage], [78, "bad", {n: 5, id: "verify", of: 6}], "the bar stays where it was; the stage is where the job stopped");
  const cancelled = P.progress(ended("cancelled", ["done", "done", "stopped", "notrun", "notrun", "stopped"], "submitted", {}), graph);
  assert.deepEqual([cancelled.percent, cancelled.tone, cancelled.stage.id], [12 + 6 + Math.round(27 * 3 / 6), "bad", "freeze"], "cancelled in the freeze, before the contract was sealed");
  // A second job after a cancelled one: the bar is the new job's, and the old one's is not held for it.
  const second = view({job: {job_id: "c".repeat(32), status: "queued", phase: "queued", events: []}});
  assert.equal(P.progress(second, provisional, null, cancelled).percent, 18);
  assert.equal(P.progress(view(), graph, null, {percent: 60, job: JOB}).percent, 60, "the same job's last answer holds the bar");
  assert.equal(P.progress(view(), graph, null, 60).percent, 60);
  assert.equal(P.progress(ended("succeeded", [], "delivered"), passing, null, {percent: 60, job: JOB}).percent, 100);
  // Paused: the bar and the tone of a run that goes on.
  const paused = withLedger({candidates: [{id: "candidate-1"}]}, "candidate", {job: {job_id: JOB, status: "paused", phase: "awaiting_owner", events: []},
    model: {stages: STAGES, states: ["done", "done", "done", "done", "paused", "pending"], current: 4, terminal: false, paused: true}});
  assert.deepEqual([P.progress(paused, failing).percent, P.progress(paused, failing).tone, P.progress(paused, failing).stage.id], [78, "run", "verify"]);
  // A review that stopped before any job.
  assert.equal(P.progress(view({job: null, review: {status: "stopped"}, model: {stages: STAGES, states: ["done", "failed"], current: 1}}), none).tone, "bad");
  for (const junk of [undefined, null, {}, [], "x", {job: {}}, {job: {status: "running"}, model: {current: 99, states: "x"}, progress: {ledger: {layers: [null, 3], groups: [null, {requests: [null, 4]}], writes: [1]}}, flow: {steps: [null, 4], milestones: [null]}}]) {
    const found = P.progress(junk, graph);
    assert.ok(Number.isInteger(found.percent) && found.percent >= 0 && found.percent <= 100, JSON.stringify(junk));
    assert.ok(found.stage.n >= 1 && found.stage.n <= 6 && P.STAGE_IDS.includes(found.stage.id));
    assert.ok(P.written(junk, graph) instanceof Set && P.states(graph, junk, junk) instanceof Map);
  }
});

test("the freeze's share moves with what its steps report, and the verification's with a comparison that runs", () => {
  const graph = plan(), near = (actual, expected, what) => assert.ok(Math.abs(actual - expected) < 1e-9, what + ": " + actual + " for " + expected);
  const STEPS = ["create_workspace", "capture_baseline", "design_leaf_tests", "seal_contract"];
  const frozenAt = (freeze, step, steps = STEPS) => view({job: {job_id: JOB, status: "running", phase: "baseline", events: [], ...(step ? {step_progress: step} : {})},
    progress: {freeze: {checkpoint: null, workspace: {freeze_steps: steps}, ...freeze}, attempts: [], counters: {}, ledger: {candidates: [], operations: []}}});
  const at = (...given) => P.progress(frozenAt(...given), graph).parts.freeze;
  const sessions = (ended, total, round = 1) => Array.from({length: total}, (_, n) => ({leaf: "l" + n, round, batch: 1, state: n < ended ? "ended" : "running"}));
  const ready = {baseline: {status: "ready"}};
  // The first baseline: its checks are the first half of it, its knockouts most of the rest. It is a quarter of the stage.
  near(at({}, {tool: "capture_baseline", stage: "checks"}), 0, "a baseline that reports no count");
  near(at({}, {tool: "capture_baseline", stage: "checks", checks: {done: 11, total: 22}}), .25 * .25, "half its checks");
  near(at({}, {tool: "capture_baseline", stage: "knockouts", knockouts: {leaves: 10, leaves_done: 5}}), .25 * .7, "half its knockouts");
  near(at({}, {tool: "capture_baseline", stage: "scope_baseline"}), .25 * .9, "its scope baseline");
  near(at(ready), .25, "captured");
  // The design, half the stage: the sessions that ended of those that started, then the trial's knockouts; a round has
  // half the room of the one before, by its number (the records list the newest call's sessions alone).
  const design = (list, step) => at({...ready, design_sessions: {operation: "op-6", sessions: list}}, step);
  near(design(sessions(0, 4), {tool: "design_leaf_tests", stage: "designers", round: 1}), .25, "designers started");
  near(design(sessions(2, 4), {tool: "design_leaf_tests", stage: "designers", round: 1}), .25 + .5 * .7 * .5 / 2, "half of round 1's designers");
  near(design(sessions(4, 4), {tool: "design_leaf_tests", stage: "trial", round: 1, knockouts: {leaves: 10, leaves_done: 5}}), .25 + .5 * (.7 + .3 * .5) / 2, "its trial's knockouts");
  near(design(sessions(4, 4), {tool: "design_leaf_tests", stage: "review", round: 1}), .25 + .5 / 2, "its review");
  near(design([...sessions(4, 4), ...sessions(0, 2, 2)], {tool: "design_leaf_tests", stage: "designers", round: 2}), .25 + .5 / 2, "round 2 starts: nothing is taken back");
  near(design(sessions(1, 2, 3), {tool: "design_leaf_tests", stage: "designers", round: 3}), .25 + .5 * (.75 + .7 * .5 / 8), "a call that lists round 3 alone: rounds 1 and 2 are done");
  // Designed: the baseline is captured again for the new tests (a fifth), then the contract is sealed.
  const designed = {...ready, designed_tests: {recorded: true}};
  near(at({...designed, design_calls: [{outcome: "done", recapture_owed: true}]}, {tool: "capture_baseline", stage: "checks", checks: {done: 20, total: 80}}), .75 + .2 * .5 * .25, "captured again, a quarter of its checks");
  near(at({...designed, design_calls: [{outcome: "done", baseline: "baseline-2"}]}), .95, "everything but the seal");
  assert.equal(P.progress(withLedger({}), graph).parts.freeze, 1);
  // A freeze that designs no tests: the baseline is nearly all of it. One whose records do not say is read as one that may.
  near(at(ready, null, ["create_workspace", "capture_baseline", "seal_contract"]), .9, "no design in this freeze");
  near(P.progress(view({progress: {freeze: {checkpoint: null, baseline: {status: "ready"}}, attempts: [], counters: {}, ledger: {candidates: [], operations: []}}}), graph).parts.freeze, .25, "not said");
  // The percentage follows: 18 at Submit, and it moves through the design.
  const percents = [frozenAt({}, {tool: "capture_baseline", stage: "checks"}), frozenAt(ready), frozenAt({...ready, design_sessions: {sessions: sessions(4, 4)}}, {tool: "design_leaf_tests", stage: "review", round: 1}),
    frozenAt({...designed, design_calls: [{outcome: "done", recapture_owed: true}]}, {tool: "capture_baseline", stage: "checks"}), withLedger({})].map(seen => P.progress(seen, graph).percent);
  assert.deepEqual(percents, [18, 25, 32, 38, 45]);
  // The verification: while the first comparison runs, the checks that have their result move its share.
  const wrote = withLedger({candidates: [{id: "candidate-1"}]}, "candidate");
  const comparing = {...wrote, job: {job_id: JOB, status: "running", events: [], step_progress: {tool: "compare_behavior", checks: {done: 30, total: 60, at_once: 4}}}};
  near(P.progress(comparing, graph).parts.verify, .3 * .5, "half the checks of a running comparison");
  assert.equal(P.progress(comparing, graph).percent, 70 + Math.round(25 * .15));
  // A step that is not the one asked about, and records that are no records, count for nothing.
  for (const junk of [{tool: "compare_behavior"}, {tool: "capture_baseline", checks: {done: "3", total: 0}}, {tool: 4}, "x", null])
    assert.ok(P.progress(frozenAt({}, junk), graph).parts.freeze >= 0 && P.progress({...wrote, job: {...wrote.job, step_progress: junk}}, graph).parts.verify === 0);
});

test("a comparison that names its conclusions fills the verification's share, and the counts never contradict each other", () => {
  // The real case: all checks passed, one capability has no criterion, so the comparison is unverified as a whole
  // and says of every other capability that it passed; three leaves are exempted from a leaf test.
  const nodes = plan().nodes.map(node => node.id === "plug" ? {...node, leaf_test: "exempted"} : node.id === "docs" ? {...node, leaf_test: "missing", uncovered: true} : node);
  const verdicts = {app: "unverified", core: "passed", io: "passed", parse: "passed", cli: "passed", docs: "unverified", plug: "passed", opt: "passed"};
  const graph = plan({nodes, rounds: [round(1, all("passed"), {status: "unverified", capabilities: verdicts})]});
  const delivering = withLedger({candidates: [{id: "candidate-1"}]}, "candidate", {model: {stages: STAGES, states: ["done", "done", "done", "done", "done", "active"], current: 5, terminal: false, paused: false}});
  const bar = P.progress(delivering, graph);
  assert.deepEqual(bar.counts, {leaves: 6, kept: 0, all: 7, ready: 3, wrote: 6, pass: 3, fail: 0, gap: 3, unlisted: 0},
    "the comparison says passed of the two exempted leaves as well, because nothing of them failed: they have no valid test, and are no pass");
  assert.deepEqual([bar.stage.id, bar.parts.verify, bar.percent], ["deliver", 3 / 6, 70 + Math.round(25 * 3 / 6)], "the stage before the one the run is in is not empty");
  // A leaf the comparison passed that has no check at all (code carried as it was): written, a gap, never a pass.
  const carried = plan({checks: plan().checks.filter(item => item.name !== "parse-tests"), rounds: [round(1, all("passed"), {status: "unverified", capabilities: verdicts})]});
  const held = P.states(carried, delivering, null);
  assert.deepEqual([held.get("parse").state, held.get("parse").gap, held.get("parse").verdict, held.get("io").state], ["wrote", true, "passed", "pass"]);
  assert.equal(held.get("core").state, "wrote", "a group is as far as its least advanced leaf");
  // Without the conclusions the same record is read by its checks: an unverified comparison proves no pass.
  const bare = plan({nodes, rounds: [round(1, all("passed"), {status: "unverified"})]});
  assert.deepEqual([P.progress(delivering, bare).counts.pass, P.progress(delivering, bare).parts.verify], [0, 0]);
  // Over every moment of the freeze and after it: ready is never less than passing, and passing never more than written.
  for (const seen of [view(), withLedger({}), delivering]) for (const drawn of [plan(), graph, bare]) {
    const counts = P.progress(seen, drawn).counts;
    assert.ok(counts.pass <= counts.ready && counts.pass + counts.fail <= counts.wrote && counts.ready <= counts.leaves, JSON.stringify(counts));
  }
  // The gap of a leaf whose tests are still designed is not said before the contract is sealed; an exempted one's is.
  assert.deepEqual([P.progress(view(), plan({nodes})).counts.gap, P.progress(withLedger({}), plan({nodes})).counts.gap], [2, 3]);
  // A graph made of the submitted plan alone (provisional) holds no record of the job: nothing is ready in it.
  assert.equal(P.progress(view(), plan({nodes, provisional: true, checks: []})).counts.ready, 0);
});

test("a graph that shows a part of a large plan: four hundred capabilities, checks that are not listed", () => {
  const nodes = [{id: "root", parent: null, in_scope: true}];
  for (let at = 0; at < 399; at += 1) nodes.push({id: "n" + at, parent: at < 19 ? "root" : "n" + (at % 19), in_scope: at % 7 !== 0});
  const checks = nodes.filter((node, at) => at % 3 === 0).map(node => check("t-" + node.id, [node.id]));
  const graph = {available: true, truncated: true, nodes, checks, rounds: [round(1, Object.fromEntries(checks.map(item => [item.name, {status: "passed"}])), {status: "checks_passed"})]};
  same(graph);
  const wrote = withLedger({candidates: [{id: "candidate-1"}]}, "candidate"), found = P.states(graph, wrote, null), ix = P.index(graph);
  assert.equal(found.size, 400);
  const leaves = ix.leaves.map(id => found.get(id));
  assert.ok(leaves.length > 200);
  assert.ok(leaves.some(item => item.unlisted && item.state === "wrote" && !item.gap), "a leaf whose checks are not listed is written, not a pass and not a gap");
  assert.ok(leaves.some(item => item.state === "pass"));
  assert.ok(!leaves.some(item => item.unlisted && (item.state === "pass" || item.ready)));
  const bar = P.progress(wrote, graph, found);
  assert.equal(bar.counts.leaves, leaves.length);
  assert.equal(bar.counts.unlisted + bar.counts.pass, leaves.length);
  assert.equal(P.states({...graph, truncated: false}, wrote, null).get(ix.leaves.find(id => found.get(id).unlisted)).gap, true, "in a whole graph, no check is a gap");
});

/* ---- The runs the replay pages hold ---- */

function scenarios(name) {
  const html = fs.readFileSync(path.join(__dirname, "..", "docs", name), "utf8");
  const held = JSON.parse(html.match(/<script>\nwindow\.NANOLIZE_DEMO = (\{.*?\});\n<\/script>/s)[1]);
  return held.scenarios.map(item => ({id: name.replace(".html", "") + ":" + item.id,
    ...JSON.parse(zlib.gunzipSync(Buffer.from(item.data, "base64")).toString("utf8"))}));
}
const RUNS = [...scenarios("run-page-demo.html"), ...scenarios("run-page-cases.html")];
/* What the page would be given at frame ``at`` (from 0), as the replay's player answers its requests. */
function moment(run, at) {
  const view = run.frames[at].view, usable = run.graphs.filter(item => item.frame <= at + 1).pop();
  const graph = usable ? usable.graph : {schema_version: 1, available: false, version: "none"};
  // The replay holds no /api/plan: a plan exists once the repository is mapped.
  const mapped = Boolean(view.job) || ((view.stages || {}).discover || {}).status === "done";
  return {view, graph, plan: {schema_version: 1, available: mapped}};
}

test("the replay pages hold the runs this test walks", () => {
  assert.deepEqual(RUNS.map(run => run.id), ["run-page-demo:run-1", "run-page-demo:run-2", "run-page-demo:tqdm-3",
    "run-page-cases:single", "run-page-cases:parallel", "run-page-cases:pair", "run-page-cases:pair-par", "run-page-cases:local-pair"]);
  for (const run of RUNS) assert.ok(run.frames.length >= 50 && run.graphs.length >= 8, run.id);
});

test("over every graph of every replayed run, nodeAssignment and nodeRound say what the function graph's say", () => {
  let graphs = 0;
  for (const run of RUNS) for (const item of run.graphs) if (item.graph.available) { same(item.graph); graphs += 1; }
  assert.ok(graphs > 150);
});

for (const run of RUNS) {
  test("every frame of " + run.id + ": a scene, a bar that never goes back, counts that agree", () => {
    let last = null, job = null, raw = -1, seen = new Set();
    run.frames.forEach((frame, at) => {
      const {view, graph, plan: plans} = moment(run, at), where = run.id + " frame " + (at + 1);
      const live = F.liveLeaves(view), found = P.states(graph, view, live), ix = P.index(graph);
      const scene = P.scene(view, plans, graph), bar = P.progress(view, graph, found, last), pure = P.progress(view, graph, found);
      seen.add(scene.name);
      // The scene.
      assert.ok(P.SCENES.includes(scene.name), where);
      assert.equal(scene.name === "done", view.model.terminal === true, where);
      assert.equal(scene.outcome !== null, view.model.terminal === true, where + ": a run that ended, and only one, has an outcome");
      assert.equal(["kept", "done"].includes(scene.name), Boolean(view.job), where);
      assert.equal(scene.attention, view.flow.focus.state === "attention" && !(scene.unattended && !view.job), where);
      assert.equal(scene.unattended, Boolean(view.review && view.review.unattended), where);
      if (scene.name === "select") assert.ok(!view.job && !scene.unattended && plans.available, where);
      // The bar.
      for (const answer of [bar, pure]) {
        assert.ok(Number.isInteger(answer.percent) && answer.percent >= 0 && answer.percent <= 100, where);
        assert.deepEqual([answer.stage.of, answer.stage.id], [6, P.STAGE_IDS[answer.stage.n - 1]], where);
      }
      const id = view.job ? view.job.job_id : null;
      if (id !== job) { job = id; raw = -1; if (last && last.job !== id) last = null; }
      if (last) assert.ok(bar.percent >= last.percent, where + ": " + last.percent + " -> " + bar.percent);
      // Without the last answer the bar holds by itself once a job exists (before one, a discovery step that is
      // made again takes a point back, which the last answer holds). Inside the freeze it may step back where a round
      // of the test design gives way to the next, and by the design's whole part (half the stage) where a design
      // starts again after a pause; the last answer holds that too.
      if (view.job) assert.ok(pure.percent >= raw - (pure.stage.id === "freeze" ? 14 : 0), where + ": by itself " + raw + " -> " + pure.percent);
      raw = pure.percent; last = bar;
      assert.equal(bar.percent === 100, ["succeeded", "completed_with_gaps"].includes(view.job && view.job.status), where);
      assert.equal(bar.tone !== "run", view.model.terminal === true, where);
      if (!view.model.terminal || !["failed", "cancelled"].includes(view.job.status)) assert.equal(bar.stage.n, view.model.current + 1, where);
      // The counts and the states.
      const counts = bar.counts, leaves = ix.leaves.map(leaf => found.get(leaf));
      assert.equal(counts.leaves, ix.leaves.length, where);
      assert.ok(0 <= counts.pass && counts.pass + counts.fail <= counts.wrote && counts.wrote <= counts.leaves, where);
      assert.ok(0 <= counts.ready && counts.ready <= counts.leaves && counts.gap + counts.unlisted <= counts.leaves, where);
      assert.equal(found.size, ix.nodes.size, where);
      const wrote = P.written(view, graph);
      assert.equal(wrote.size, counts.wrote, where);
      for (const leaf of wrote) assert.ok(ix.leaves.includes(leaf), where);
      for (const [node, item] of found) {
        assert.ok(P.STATES.includes(item.state), where);
        assert.equal(item.state === "out", ix.nodes.get(node).in_scope === false, where);
        assert.equal(item.live, live.has(node) ? live.get(node) : null, where);
        assert.ok(item.tests.passed >= 0 && item.tests.passed <= item.tests.total, where);
        if (item.state === "pass") assert.ok(!item.gap && item.wrote && item.tests.passed === item.tests.total && item.tests.total > 0, where);
        if (["wrote", "pass", "fail"].includes(item.state) && item.leaf) assert.ok(item.wrote, where);
      }
      if (!view.job) assert.equal(counts.wrote + counts.ready, 0, where);
      // The rewrite's share is full only once the main job holds a first implementation: what a pair's draft job
      // wrote counts as its authors end, short of all of it until the import.
      if (view.job && !P.implemented(view, graph)) assert.ok(pure.parts.rewrite <= .95, where);
      if (leaves.length && view.model.terminal && view.job.status === "succeeded") assert.equal(counts.pass + counts.unlisted, counts.leaves, where);
    });
    assert.ok(seen.has("kept"), run.id);
  });
}

test("how the replayed runs end", () => {
  const end = id => { const run = RUNS.find(item => item.id === id), {view, graph, plan: plans} = moment(run, run.frames.length - 1);
    return {scene: P.scene(view, plans, graph), bar: P.progress(view, graph)}; };
  for (const id of ["run-page-cases:single", "run-page-cases:parallel", "run-page-cases:pair", "run-page-cases:pair-par"]) {
    const {scene, bar} = end(id);
    assert.deepEqual([scene.name, scene.outcome, bar.percent, bar.tone, bar.stage.n], ["done", "ok", 100, "ok", 6], id);
    assert.deepEqual(bar.counts, {leaves: 7, kept: 0, all: 7, ready: 7, wrote: 7, pass: 7, fail: 0, gap: 0, unlisted: 0}, id + ": the whole tree lights");
  }
  const gaps = end("run-page-demo:run-2");
  assert.deepEqual([gaps.scene.outcome, gaps.bar.percent, gaps.bar.tone, gaps.bar.counts.pass, gaps.bar.counts.leaves], ["gaps", 100, "warn", 22, 22]);
  const failures = end("run-page-demo:tqdm-3");
  assert.deepEqual([failures.scene.outcome, failures.scene.unattended, failures.bar.tone, failures.bar.counts.fail, failures.bar.counts.gap], ["failed", true, "bad", 2, 2]);
  assert.ok(failures.bar.percent > 90 && failures.bar.percent < 100);
  const running = end("run-page-demo:run-1");
  assert.deepEqual([running.scene.name, running.scene.outcome, running.bar.tone, running.bar.percent], ["kept", null, "run", 95]);
  // The first run's course: a job that was cancelled and another submitted, a pause, a failure that was resumed.
  const run = RUNS.find(item => item.id === "run-page-demo:run-1"), course = [];
  run.frames.forEach((frame, at) => { const {view, graph, plan: plans} = moment(run, at), scene = P.scene(view, plans, graph);
    const word = scene.name + (scene.outcome ? "/" + scene.outcome : "") + (scene.attention ? "!" : "");
    if (course[course.length - 1] !== word) course.push(word); });
  assert.deepEqual(course, ["mapping", "cloud", "kept", "done/stopped", "kept", "kept!", "kept", "done/failed", "kept"]);
  // The unattended run never asks for a selection; the attended timelines do.
  const names = id => new Set(RUNS.find(item => item.id === id).frames.map((frame, at) => { const {view, graph, plan: plans} = moment(RUNS.find(item => item.id === id), at); return P.scene(view, plans, graph).name; }));
  assert.ok(!names("run-page-demo:tqdm-3").has("select") && names("run-page-demo:tqdm-3").has("cloud"));
  assert.ok(names("run-page-cases:single").has("select"));
});

test("a capability that is kept as the original's code is none of the states of what is written, and has a count of its own", () => {
  /* Before: the page knew nothing of code kept as the original's. A leaf nobody writes read "selected", then
     "written" once the job held its first implementation, and counted among what waits for tests and for an
     author. Now the graph's node says that it is kept whole and why (run_dashboard._kept_shape), and the leaf is
     "kept" from the Submit to the delivery. */
  const kept = (id, reason) => node => node.id === id ? {...node, kept: {state: "whole", reason}} : node;
  const graph = plan(), nodes = graph.nodes.map(kept("io", "owner_choice")).map(kept("docs", "no_valid_test"))
    .map(node => node.id === "parse" ? {...node, kept: {state: "part", reason: "owner_choice"}} : node);
  const held = {...graph, nodes};
  // Before the seal: kept, with no ring yet (what a leaf lacks is not settled).
  const before = P.states(held, view(), null);
  assert.deepEqual(["io", "docs", "parse"].map(id => [before.get(id).state, before.get(id).gap, before.get(id).kept === true]),
    [["kept", false, true], ["kept", false, true], ["ready", false, false]]);
  assert.equal(before.get("io").reason, "owner_choice");
  // Sealed: the leaf its owner chose to keep has no ring; the one kept because nothing verifies it has.
  const sealed = P.states(held, withLedger({}), null);
  assert.deepEqual([sealed.get("io").gap, sealed.get("docs").gap], [false, true]);
  // Written and compared: kept stays kept, whatever the comparison says of the others; a part kept is written like any leaf.
  const wrote = withLedger({candidates: [{id: "c1", accepted: false}]}, "candidate");
  const compared = {...held, rounds: [round(1, all("passed"), {status: "checks_passed"})]};
  const after = P.states(compared, wrote, null);
  assert.deepEqual(["io", "docs", "parse", "cli"].map(id => after.get(id).state), ["kept", "kept", "pass", "pass"]);
  assert.deepEqual([after.get("io").wrote, after.get("io").ready], [false, false]);
  // A check of kept code that fails in a full comparison still shows: what is written round it broke it.
  const broken = {...held, rounds: [round(1, {...all("passed"), "io-tests": {status: "failed"}})]};
  assert.equal(P.states(broken, wrote, null).get("io").state, "fail");
  // The counts: kept apart, and the shares of what is written are of the leaves an author writes.
  const counts = P.progress(wrote, compared).counts;
  assert.deepEqual([counts.leaves, counts.kept, counts.wrote, counts.pass], [6, 2, 4, 2]);
  // A group that holds nothing but kept code is kept; one that holds written code beside it follows that code.
  const group = {...graph, nodes: graph.nodes.map(kept("io", "owner_choice")).map(kept("parse", "kept_by_rule"))};
  const shown = P.states(group, view(), null);
  assert.deepEqual([shown.get("core").state, shown.get("app").state], ["kept", "dim"]);
  // A run whose every selected leaf is kept has nothing to write: its rewrite share is whole once a job exists.
  const only = {...graph, nodes: graph.nodes.map(node => LEAVES.includes(node.id) ? {...node, kept: {state: "whole", reason: "owner_choice"}} : node)};
  assert.equal(P.progress(wrote, only).counts.kept, 6);
  assert.ok(P.STATES.includes("kept"));
});
