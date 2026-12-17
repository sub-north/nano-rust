// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");

// A plan with a capability that owns no file and only groups another, as a reviewed manifest may
// have one. `bound` adds the block a bind writes: every node is a capability, relations are counts.
function fixture(bound = true, kind = "capability") {
  const capabilities = [
    {id: "root", label: "Project", required: true, parent: null, files: [], depends_on: [], depth: 0},
    {id: "core", label: "Core capability", required: true, parent: "root", files: ["core.py"], depends_on: [], depth: 1},
    {id: "outputs", label: "Optional outputs", parent: "root", files: [], depends_on: [], depth: 1},
    {id: "report", label: "Optional report", parent: "outputs", files: ["report.py"], depends_on: [], depth: 2}
  ];
  const plan = {mode: "rewrite", scope_policy: "explicit", capabilities,
    inventory: {"core.py": {lines: 10}, "report.py": {lines: 10}},
    protected_files: [], baseline: {source_lines: 20}, retain_percent: 50, manifest: {checks: []}};
  if (bound) {
    plan.manifest.understanding = {schema_version: 2, provider: "codegraph", review_status: "owner_reviewed",
      nodes: capabilities.map(node => ({capability_id: node.id, kind, files: node.files.length,
        indexed_files: node.files.length, symbols: node.files.length})),
      relations: [{source: "report", target: "core", kind: "related", evidence: "extracted",
        counts: {imports: 2, calls: 1}, from_init: 0, modules: 0}]};
    plan.understanding = plan.manifest.understanding;
  }
  return plan;
}

const OPTIONS = [
  {retainPercent: 100}, {retainPercent: 100, excluded: ["report"]}, {retainPercent: 1, excluded: ["report"]},
  {retainPercent: 50, excluded: ["outputs"]}, {retainPercent: 50, locked: ["outputs"], excluded: ["report"]},
  {retainPercent: 50, locked: ["report"]}
];

test("a bound plan selects exactly what the unbound plan selects", () => {
  for (const options of OPTIONS) {
    const plan = fixture(), before = JSON.stringify(plan);
    const bound = planner.planCapabilities(plan, options), plain = planner.planCapabilities(fixture(false), options);
    assert.equal(JSON.stringify(plan), before, "planning changes nothing of the plan it is given");
    for (const key of ["selection", "steps", "minimum", "locked", "excluded", "checks", "unverified_capabilities"]) {
      assert.deepEqual(bound[key], plain[key], key + " for " + JSON.stringify(options));
    }
  }
});

test("a capability without files stays when its last child is left out, with a block and without", () => {
  for (const bound of [true, false]) {
    const result = planner.planCapabilities(fixture(bound), {retainPercent: 100, excluded: ["report"]});
    assert.deepEqual(result.selection.removed_now, ["report"]);
    assert.deepEqual(result.selection.kept, ["core", "outputs", "root"]);
    assert.equal(result.selection.source_lines, 10);
  }
});

test("no node kind of a block retires a capability: the kinds of an earlier version's import decide nothing", () => {
  // An earlier version retired an empty node of kind community or group with its last child.
  for (const kind of ["community", "group", "structural", "capability"]) {
    const result = planner.planCapabilities(fixture(true, kind), {retainPercent: 1, excluded: ["report"]});
    assert.deepEqual(result.selection.removed, ["report"], kind);
    assert(result.selection.kept.includes("outputs"), kind);
  }
});

test("leaving the grouping capability out takes its child with it, and a pin keeps both", () => {
  const removed = planner.planCapabilities(fixture(), {retainPercent: 50, excluded: ["outputs"]});
  assert.deepEqual(removed.selection.removed, ["outputs", "report"]);
  assert.deepEqual(removed.selection.kept, ["core", "root"]);
  const pinned = planner.planCapabilities(fixture(), {retainPercent: 1, locked: ["report"]});
  assert(pinned.selection.kept.includes("outputs") && pinned.selection.kept.includes("report"));
  assert(pinned.protected.includes("outputs"));
  assert.throws(() => planner.planCapabilities(fixture(), {retainPercent: 50, locked: ["report"], excluded: ["outputs"]}));
});
