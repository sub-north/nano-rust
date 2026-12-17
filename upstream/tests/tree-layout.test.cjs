// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {layoutTree} = require("../src/nanolize/assets/tree-layout.js");

const items = [
  {id: "$project", parent: null},
  {id: "core", parent: "$project"},
  {id: "extensions", parent: "$project"},
  {id: "data", parent: "core"},
  {id: "inference", parent: "core"},
  {id: "report", parent: "extensions"},
  {id: "export", parent: "extensions"},
  {id: "csv", parent: "export"},
  {id: "json", parent: "export"}
];

function mapping(layout) { return new Map(layout.nodes.map(node => [node.id, node])); }
function centerY(node) { return node.y + node.height / 2; }
function boundsOfSubtree(layout, id) {
  const ids = new Set([id]);
  for (let changed = true; changed;) {
    changed = false;
    for (const node of layout.nodes) {
      if (ids.has(node.parent) && !ids.has(node.id)) { ids.add(node.id); changed = true; }
    }
  }
  const nodes = layout.nodes.filter(node => ids.has(node.id));
  return {top: Math.min(...nodes.map(node => node.y)),
    bottom: Math.max(...nodes.map(node => node.y + node.height))};
}

test("parents sit left of their children, aligned with the first child", () => {
  const layout = layoutTree(items), nodes = mapping(layout);
  assert.equal(nodes.get("$project").x, 44);
  assert.equal(nodes.get("$project").y, 44);
  for (const parent of layout.nodes) {
    const children = layout.nodes.filter(node => node.parent === parent.id);
    if (!children.length) continue;
    assert.equal(parent.y, children[0].y);
    for (const child of children) {
      assert.equal(child.depth, parent.depth + 1);
      assert.equal(child.x - parent.x - parent.width, 76);
    }
  }
  assert.equal(layout.links.length, items.length - 1);
  for (const link of layout.links) {
    const source = nodes.get(link.source), target = nodes.get(link.target);
    const startX = source.x + source.width, middleX = (startX + target.x) / 2;
    assert.equal(link.path,
      `M ${startX} ${centerY(source)} C ${middleX} ${centerY(source)} ${middleX} ${centerY(target)} ${target.x} ${centerY(target)}`);
  }
});

test("whole sibling subtree blocks stay disjoint, with the requested gap", () => {
  const layout = layoutTree(items, {siblingGap: 31});
  for (const parent of layout.nodes) {
    const children = layout.nodes.filter(node => node.parent === parent.id);
    for (let index = 1; index < children.length; index++) {
      const before = boundsOfSubtree(layout, children[index - 1].id);
      const after = boundsOfSubtree(layout, children[index].id);
      assert.ok(after.top - before.bottom >= 31);
    }
  }
  for (const node of layout.nodes) {
    assert.ok(node.x >= 44 && node.y >= 44);
    assert.ok(node.x + node.width <= layout.width - 44);
    assert.ok(node.y + node.height <= layout.height - 44);
  }
});

test("a forest retains root order, independent depths, and separated blocks", () => {
  const forest = [
    {id: "child", parent: "second"}, {id: "first"},
    {id: "second", parent: null}, {id: "third", parent: null}
  ];
  const layout = layoutTree(forest, {nodeWidth: 100, nodeHeight: 60,
    levelGap: 20, siblingGap: 15, padding: 10});
  const nodes = mapping(layout);
  assert.deepEqual(layout.nodes.map(node => node.id), forest.map(node => node.id));
  assert.equal(nodes.get("first").y, 10);
  assert.equal(nodes.get("second").y, 85);
  assert.equal(nodes.get("third").y, 160);
  assert.equal(nodes.get("child").y, 85);
  assert.equal(nodes.get("child").x, 130);
  assert.equal(layout.width, 240);
  assert.equal(layout.height, 230);
  assert.deepEqual(layout.links.map(link => [link.source, link.target]), [["second", "child"]]);
});

test("layout is deterministic, preserves input ordering, and never mutates input", () => {
  const frozen = Object.freeze(items.map(item => Object.freeze({...item})));
  const options = Object.freeze({nodeWidth: 180, padding: 20});
  assert.deepEqual(layoutTree(frozen, options), layoutTree(frozen, options));
  assert.deepEqual(layoutTree(frozen).nodes.map(node => node.id), items.map(node => node.id));
  assert.equal(Object.keys(frozen[0]).length, 2);
});

test("collapsing a branch can use the visible-node subset without dangling links", () => {
  const visible = items.filter(node => !["report", "export", "csv", "json"].includes(node.id));
  const full = layoutTree(items), collapsed = layoutTree(visible);
  assert.ok(collapsed.height < full.height);
  assert.ok(collapsed.width <= full.width);
  assert.equal(collapsed.nodes[0].y, full.nodes[0].y);
  assert.equal(collapsed.nodes.length, visible.length);
  assert.equal(collapsed.links.length, visible.length - 1);
  assert.ok(collapsed.nodes.some(node => node.id === "extensions"));
  assert.ok(collapsed.links.every(link => visible.some(node => node.id === link.target)));
});

test("501-node deep and wide trees have finite, nonoverlapping geometry", () => {
  const chain = Array.from({length: 501}, (_, index) => ({
    id: String(index), parent: index ? String(index - 1) : null
  }));
  const deep = layoutTree(chain);
  assert.equal(deep.nodes.at(-1).depth, 500);
  assert.equal(deep.width, 88 + 224 + 500 * 300);
  assert.equal(deep.height, 124 + 88);
  assert.ok(deep.nodes.every(node => node.y === 44 && Number.isFinite(node.x)));
  const fan = chain.map((node, index) => ({id: node.id, parent: index ? "0" : null}));
  const wide = layoutTree(fan);
  assert.equal(wide.width, 88 + 224 + 300);
  assert.equal(wide.height, 88 + 500 * 124 + 499 * 28);
  assert.equal(wide.links.length, 500);
  for (let index = 2; index < wide.nodes.length; index++) {
    assert.equal(wide.nodes[index].y - wide.nodes[index - 1].y, 124 + 28);
  }
});

test("empty and single-node layouts include padding without phantom links", () => {
  assert.deepEqual(layoutTree([]), {nodes: [], links: [], width: 88, height: 88});
  assert.deepEqual(layoutTree([{id: "__proto__"}]), {
    nodes: [{id: "__proto__", parent: null, x: 44, y: 44, width: 224, height: 124, depth: 0}],
    links: [], width: 312, height: 212
  });
});

test("malformed graphs and invalid dimensions fail instead of hanging", () => {
  assert.throws(() => layoutTree([{id: "a"}, {id: "a"}]), /Duplicate/);
  assert.throws(() => layoutTree([{id: "a", parent: "missing"}]), /Missing/);
  assert.throws(() => layoutTree([{id: "a", parent: "a"}]), /cycle/);
  assert.throws(() => layoutTree([{id: "root"}, {id: "a", parent: "b"},
    {id: "b", parent: "a"}]), /cycle/);
  assert.throws(() => layoutTree([{id: ""}]), /id/);
  assert.throws(() => layoutTree([{id: "a", parent: false}]), /parent/);
  assert.throws(() => layoutTree(null), /array/);
  for (const options of [null, [], {nodeWidth: 0}, {nodeHeight: -1},
    {padding: Infinity}, {siblingGap: NaN}, {levelGap: "20"}]) {
    assert.throws(() => layoutTree([{id: "a"}], options));
  }
});

test("the same zero-dependency module can be loaded directly in a browser", () => {
  const context = vm.createContext({});
  vm.runInContext(fs.readFileSync(require.resolve("../src/nanolize/assets/tree-layout.js"), "utf8"), context);
  const layout = context.NanolizeTreeLayout.layoutTree([{id: "$project"}]);
  assert.equal(layout.nodes[0].id, "$project");
  assert.equal(layout.width, 312);
});
