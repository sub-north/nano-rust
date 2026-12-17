// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const {buildNodes} = require("../src/nanolize/assets/function-tree.js");
const {layoutTree} = require("../src/nanolize/assets/tree-layout.js");
const planner = require("../src/nanolize/assets/planner.js");

test("functional leaves have one owning module, no file/API children or independent cost", () => {
  const modules = [
    {id: "core", parent: null, required: true, label: "Inference", files: ["core.py"], depth: 0,
      features: [{label: "Decode results", description: "Return predictions"}]},
    {id: "extra", parent: "core", label: "Formatting", files: ["extra.py"], depth: 1,
      features: [{id: "json", label: "JSON output", description: "Machine-readable results"}]}
  ];
  const before = JSON.stringify(modules), nodes = buildNodes(modules);
  assert.equal(nodes.length, 4);
  for (const leaf of nodes.filter(node => node.detail)) {
    assert.equal(leaf.parent, leaf.owner);
    assert.deepEqual(leaf.files, []);
    assert.equal(leaf.own_lines, 0);
    assert.deepEqual(leaf.depends_on, []);
    assert(!nodes.some(node => node.parent === leaf.id));
  }
  const geometry = layoutTree(nodes);
  assert.equal(geometry.links.length, 3);
  assert.equal(JSON.stringify(modules), before);
});

test("optional ids cannot collide with generated index ids; supplied ids remain stable", () => {
  const features = [{label: "First"}, {id: "0", label: "Second"}];
  const first = buildNodes([{id: "core", features}]);
  assert.equal(new Set(first.map(node => node.id)).size, 3);
  features.reverse();
  const second = buildNodes([{id: "core", features}]);
  assert.equal(first.find(node => node.label === "Second").id,
    second.find(node => node.label === "Second").id);
});

test("budget exports and selection remain module-only when detailed descriptions exist", () => {
  const plan = {capabilities: [
    {id: "core", label: "Inference", required: true, parent: null, depends_on: [], depth: 0,
      files: ["core.py"], features: [{label: "Decode"}]},
    {id: "extra", label: "Formatting", parent: "core", depends_on: [], depth: 1,
      files: ["extra.py"], features: [{label: "Pretty print"}]}
  ], baseline: {source_lines: 10}, inventory: {"core.py": {lines: 3}, "extra.py": {lines: 7}},
  protected_files: [], retain_percent: 50, manifest: {checks: []}, mode: "rewrite", scope_policy: "explicit"};
  const result = planner.planCapabilities(plan, {excluded: ["extra"]}), display = buildNodes(plan.capabilities);
  assert.equal(display.length, 4);
  assert.deepEqual(result.selection.kept, ["core"]);
  assert.deepEqual(result.selection.removed, ["extra"]);
  assert.equal(result.selection.source_lines, 3);
  assert(display.filter(node => node.detail).every(node =>
    !result.selection.kept.includes(node.id) && !result.selection.removed.includes(node.id)));
});
