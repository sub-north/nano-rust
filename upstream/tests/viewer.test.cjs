// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");

function fixture() {
  const capabilities = [
    {id: "app", label: "App", required: true, parent: null, depends_on: [], files: [], depth: 0},
    {id: "core", label: "Core", required: true, parent: "app", depends_on: [], files: ["core"], depth: 1},
    {id: "cache", label: "Cache", parent: "app", depends_on: ["core"], files: ["cache", "shared"], depth: 1},
    {id: "metrics", label: "Metrics", parent: "app", depends_on: ["core"], files: ["metrics", "shared"], depth: 1},
    {id: "dashboard", label: "Dashboard", parent: "app", depends_on: ["metrics"], files: ["dashboard"], depth: 1}
  ];
  return {mode: "rewrite", scope_policy: "explicit", capabilities, baseline: {source_lines: 105}, inventory: Object.fromEntries([
    ["core", 40], ["cache", 20], ["metrics", 15], ["shared", 10], ["dashboard", 15], ["unmapped", 5]
  ].map(([path, lines]) => [path, {lines}])), protected_files: ["unmapped"], retain_percent: 50,
    manifest: {checks: [
      {name: "core", capabilities: ["core"], role: "original"},
      {name: "cache", capabilities: ["cache"], role: "original"},
      {name: "mixed", capabilities: ["cache", "metrics"], role: "original"},
      {name: "always", capabilities: [], role: "contract"}
    ]}};
}

test("shared and protected files are counted once in the selected scope", () => {
  const result = planner.planCapabilities(fixture(), {excluded: ["cache", "metrics"]});
  assert.deepEqual(result.steps.map(step => step.source_lines), [45]);
  assert.deepEqual(result.selection.kept, ["app", "core"]);
  assert.deepEqual(result.selection.retained_files, ["core", "unmapped"]);
  assert.equal(result.selection.step, 0);
  assert.equal(result.status, "rewrite_planned");
});

test("pins close over ancestors and dependencies without changing the explicit scope", () => {
  const result = planner.planCapabilities(fixture(), {locked: ["dashboard"]});
  assert.deepEqual(result.protected, ["app", "core", "dashboard", "metrics"]);
  assert.deepEqual(result.selection.removed, []);
  assert.equal(result.minimum.source_lines, 105);
});

test("exclusions propagate to reverse dependents and reject protected conflicts", () => {
  const result = planner.planCapabilities(fixture(), {retainPercent: 100, excluded: ["metrics"]});
  assert.deepEqual(result.selection.removed, ["dashboard", "metrics"]);
  assert.equal(result.selection.source_lines, 75);
  assert.throws(() => planner.planCapabilities(fixture(), {excluded: ["core"]}), /conflicts/);
  assert.throws(() => planner.planCapabilities(fixture(), {locked: ["dashboard"], excluded: ["metrics"]}), /conflicts/);
});

test("check groups are retained only if all mapped capabilities remain", () => {
  const result = planner.planCapabilities(fixture(), {retainPercent: 100, excluded: ["metrics"]});
  assert.deepEqual(result.checks.retained.map(check => check.name), ["core", "cache", "always"]);
  assert.deepEqual(result.checks.needs_adaptation.map(check => check.name), ["mixed"]);
  assert.equal(result.checks.retired.length, 0);
  const minimum = planner.planCapabilities(fixture(), {excluded: ["cache", "metrics"]});
  assert.deepEqual(minimum.checks.retired.map(check => check.name), ["cache", "mixed"]);
});

test("dependency cycles are removed as a group and survive if any member is pinned", () => {
  const plan = fixture();
  plan.capabilities.find(node => node.id === "metrics").depends_on.push("dashboard");
  const stages = planner.buildStages(plan, [], ["dashboard"]);
  assert.deepEqual(stages.steps[0].removed_now, ["dashboard", "metrics"]);
  const pinned = planner.planCapabilities(plan, {locked: ["metrics"]});
  assert(pinned.selection.kept.includes("dashboard"));
});

test("zero source retains the 100 percent convention", () => {
  const plan = fixture();
  for (const item of Object.values(plan.inventory)) item.lines = 0;
  plan.baseline.source_lines = 0;
  const result = planner.planCapabilities(plan, {retainPercent: 1});
  assert.equal(result.status, "rewrite_planned");
  assert.equal(result.selection.retained_percent, 100);
  assert.equal(result.selection.step, 0);
});

test("planner does not mutate the original plan and reports missing mapped coverage", () => {
  const plan = fixture(), before = JSON.stringify(plan);
  const result = planner.planCapabilities(plan, {retainPercent: 100});
  assert.deepEqual(result.unverified_capabilities, ["dashboard"]);
  assert.equal(JSON.stringify(plan), before);
  for (const retainPercent of [NaN, Infinity, -1, 101, "50"]) {
    assert.throws(() => planner.planCapabilities(plan, {retainPercent}), /Retention/);
  }
});
