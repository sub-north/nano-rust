// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// The overview page's sky: the pure parts (tree, quota, both layouts) and the view driven on a canvas that only
// records what is asked of it.
const assert = require("node:assert/strict"), {test} = require("node:test");
const sky = require("../src/nanolize/assets/run-sky.js");

// A repository of `groups` packages with `leaves` capabilities each, every one with `names` public names.
function plan(groups, leaves, names) {
  const capabilities = [{id: "root", label: "Project", parent: null, required: true, depends_on: [], interface: []}];
  for (let g = 0; g < groups; g++) {
    capabilities.push({id: "g" + g, label: "Group " + g, parent: "root", required: g === 0, depends_on: [], interface: new Array(3).fill("n")});
    for (let l = 0; l < leaves; l++) {
      capabilities.push({id: "g" + g + ".l" + l, label: "Leaf " + g + "." + l, parent: "g" + g, required: false,
        depends_on: l ? ["g" + g + ".l0"] : [], interface: new Array(names).fill("n")});
    }
  }
  return {schema_version: 1, available: true, project: "demo", capabilities, relations: [{source: "g0", target: "g1", kind: "uses"}]};
}
const small = () => sky.tree(plan(3, 4, 5));
const distance = (a, b) => Math.hypot(...a.map((value, i) => value - b[i]));
function nearest(points) {
  let least = Infinity;
  for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++) least = Math.min(least, distance(points[i], points[j]));
  return least;
}

// A canvas that records every call and every value set on its context; a second canvas (a sprite) is one more of the same.
function fakeCanvas(width, height, extra) {
  const calls = [], listeners = {};
  const context = new Proxy({}, {
    get(target, key) {
      if (key in target) return target[key];
      if (key === "createRadialGradient") return () => ({addColorStop() {}});
      if (key === "measureText") return text => ({width: String(text).length * 6.5});
      return (...args) => { calls.push([key, ...args]); };
    },
    set(target, key, value) { target[key] = value; return true; }
  });
  const canvas = {
    width: 0, height: 0, style: {}, clientWidth: width, clientHeight: height, calls, listeners,
    getBoundingClientRect: () => ({left: 0, top: 0, width, height}),
    getContext: () => context,
    addEventListener(type, fn) { listeners[type] = fn; },
    removeEventListener(type) { delete listeners[type]; },
    setPointerCapture() {}, releasePointerCapture() {},
    fire(type, x, y, more) { if (listeners[type]) listeners[type](Object.assign({type, clientX: x, clientY: y, pointerId: 1, pointerType: "mouse", button: 0}, more)); },
    ownerDocument: {createElement: () => fakeCanvas(64, 64), defaultView: {devicePixelRatio: 3}}
  };
  return Object.assign(canvas, extra);
}
const count = (canvas, name) => canvas.calls.filter(call => call[0] === name).length;

// A tree of n capabilities grown by a fixed rule: at most `deep` levels, at most `wide` children of one parent.
function grownPlan(n, seed, deep, wide) {
  let a = seed >>> 0;
  const rnd = () => { a = (Math.imul(a, 1664525) + 1013904223) >>> 0; return a / 4294967296; };
  const capabilities = [{id: "n0", label: "Root " + n, parent: null, interface: []}], level = [0], kids = [0], groups = [0];
  for (let i = 1; i < n; i++) {
    let parent = 0;
    for (let tries = 0; tries < 30; tries++) { const pick = groups[Math.floor(rnd() * groups.length)]; if (kids[pick] < wide) { parent = pick; break; } }
    const group = rnd() < .16 && level[parent] < deep - 2;
    capabilities.push({id: "n" + i, label: (group ? "Group " : "Leaf ") + i, parent: "n" + parent, interface: new Array(Math.floor(rnd() * 9)).fill("x"),
      depends_on: i % 7 === 3 ? ["n" + Math.floor(rnd() * i)] : []});
    level.push(level[parent] + 1); kids.push(0); kids[parent]++;
    if (group) groups.push(i);
  }
  return {capabilities, manifest_sha256: "seed-" + seed};
}
// The odd shapes of the layout bench and stand-ins for its repositories (their sizes, depths and widest groups).
function shapes() {
  const row = (id, parent, more) => Object.assign({id, label: id, parent, interface: ["a", "b"]}, more);
  const flat = n => [row("root", null)].concat(Array.from({length: n}, (_, i) => row("leaf" + i, "root", {label: "Leaf " + String(i).padStart(3, "0")})));
  const out = {
    one: [row("only", null)],
    three: flat(3),
    "flat-200": flat(200),
    "chain-12": Array.from({length: 12}, (_, i) => row("link" + i, i ? "link" + (i - 1) : null)),
    lopsided: [row("root", null), row("huge", "root")].concat(Array.from({length: 150}, (_, i) => row("member" + i, "huge")), Array.from({length: 20}, (_, i) => row("single" + i, "root"))),
    "balanced-4x4x4": [row("root", null)].concat(...Array.from({length: 4}, (_, a) => [row("a" + a, "root")].concat(...Array.from({length: 4}, (_, b) =>
      [row("a" + a + "b" + b, "a" + a)].concat(Array.from({length: 4}, (_, c) => row("a" + a + "b" + b + "c" + c, "a" + a + "b" + b))))))),
    "roots-5": [].concat(...[6, 0, 3, 12, 1].map((n, r) => [row("top" + r, null)].concat(Array.from({length: n}, (_, i) => row("top" + r + "." + i, "top" + r))))),
    orphan: flat(6).concat([row("lost", "nobody"), row("lost.child", "lost", {depends_on: ["nowhere"]})]),
    "stars-0-100": [row("root", null)].concat(Array.from({length: 12}, (_, i) => row("s" + i, "root", {interface: new Array(i % 2 ? 100 : 0).fill("x")}))),
    "long-labels": [row("root", null, {label: "一个非常长的中文项目名称-with-a-very-long-english-tail-that-goes-on-and-on"})].concat(...Array.from({length: 3}, (_, g) =>
      [row("g" + g, "root", {label: g ? "分组".repeat(9) : "x"})].concat(Array.from({length: 8}, (_, i) => row("g" + g + "." + i, "g" + g,
        {label: i % 3 ? "interplanetary_file_transfer_protocol_adapter_with_exponential_backoff_" + i : "很长的中文能力名称，写成了一整句话 " + i}))))),
    "mixed-400": grownPlan(400, 11, 8, 16),
    "like-sglang": grownPlan(398, 5, 7, 27), "like-networkx": grownPlan(289, 9, 4, 72), "like-deepinfer": grownPlan(176, 3, 7, 33),
    "like-detectron2": grownPlan(112, 2, 3, 14), "like-cactus": grownPlan(70, 8, 4, 20), "like-kombu": grownPlan(61, 6, 3, 18),
    "like-mini-swe-agent": grownPlan(46, 4, 3, 18), "like-tqdm": grownPlan(32, 7, 4, 7), "like-structlog": grownPlan(24, 12, 3, 7),
    "like-packaging": {capabilities: flat(19).concat([row("licenses", "root"), row("spdx", "licenses")])}, "like-bottle": flat(16)
  };
  // The bench's own fixtures (22 real, plausible and synthetic plans), where NANOLIZE_SKY_FIXTURES names their directory.
  const fs = require("node:fs"), path = require("node:path");
  const dir = process.env.NANOLIZE_SKY_FIXTURES;
  let files = [];
  if (dir) try { files = fs.readdirSync(dir).filter(file => file.endsWith(".json")); } catch (error) { files = []; }
  for (const file of files) out["bench:" + file.replace(/\.json$/, "")] = JSON.parse(fs.readFileSync(path.join(dir, file), "utf8"));
  return out;
}
const SHAPES = shapes();
// About half of the leaves (by their place in the list) with everything above them.
function halfOf(t) {
  const keep = new Set();
  t.nodes.filter(node => node.leaf).forEach((node, i) => { if (i % 2 === 0) for (let at = node; at; at = at.parent === null ? null : t.byId[at.parent]) keep.add(at.id); });
  if (t.root !== null) keep.add(t.root);
  return keep;
}
function flat(places) { return Object.keys(places).sort().map(id => [id, places[id].x, places[id].y, places[id].shown]); }
function apart(a, b) {
  let most = 0;
  for (const id of Object.keys(a)) if (b[id]) most = Math.max(most, Math.hypot(a[id].x - b[id].x, a[id].y - b[id].y));
  return most;
}

test("tree reads a plan answer: depth, leaves, weights, small stars, relations", () => {
  const t = sky.tree(plan(2, 3, 4));
  assert.equal(t.root, "root");
  assert.equal(t.nodes.length, 9);
  assert.equal(t.nodes[0].id, "root", "the root comes first, a parent before its children");
  for (const node of t.nodes) if (node.parent !== null) assert.ok(t.nodes.indexOf(t.byId[node.parent]) < t.nodes.indexOf(node));
  assert.deepEqual([t.byId.root.depth, t.byId.g1.depth, t.byId["g1.l2"].depth], [0, 1, 2]);
  assert.deepEqual([t.byId.root.leaf, t.byId.g0.leaf, t.byId["g0.l0"].leaf], [false, false, true]);
  assert.deepEqual([t.byId.root.weight, t.byId.g0.weight, t.byId["g0.l0"].weight], [6, 3, 1]);
  assert.deepEqual([t.byId.root.sats, t.byId.g0.sats, t.byId["g0.l0"].sats], [0, 3, 4]);
  assert.deepEqual([t.byId.root.required, t.byId.g0.required, t.byId.g1.required], [true, true, false]);
  assert.deepEqual(t.byId.g0.children, ["g0.l0", "g0.l1", "g0.l2"]);
  assert.equal(t.byId["g0.l1"].label, "Leaf 0.1");
  // one relation given, and each group's later leaves depend on its first: 1 + 2 * 2, none twice
  assert.equal(t.relations.length, 5);
  assert.ok(t.relations.some(pair => pair.includes("g0") && pair.includes("g1")));
});

test("tree reads a graph answer and a bare list", () => {
  const graph = {nodes: [{id: "app", label: "App", parent: null}, {id: "core", parent: "app", description: "The core.",
    features: [{id: "core.0", label: "Read"}, {id: "core.1", label: "Write"}], depends_on: ["io", "ghost"]}, {id: "io", parent: "app", n_interface: 7}], checks: [], rounds: []};
  const t = sky.tree(graph);
  assert.deepEqual(t.nodes.map(node => node.id), ["app", "core", "io"]);
  assert.equal(t.byId.core.sats, 2, "a graph node's features stand for its interface");
  assert.equal(t.byId.io.sats, 7);
  assert.equal(t.byId.core.label, "core", "a node with no label is called by its id");
  assert.equal(t.byId.core.description, "The core.");
  assert.deepEqual(t.relations, [["core", "io"]], "a dependency on something unknown ties nothing");
  assert.deepEqual(sky.tree(graph.nodes).nodes.map(node => node.id), ["app", "core", "io"]);
});

test("tree takes every odd input", () => {
  for (const nothing of [undefined, null, 0, 7, "text", true, [], {}, {capabilities: null}, {nodes: "no"}, {capabilities: []}]) {
    const t = sky.tree(nothing);
    assert.equal(t.root, null);
    assert.deepEqual(t.nodes, []);
    assert.deepEqual(t.relations, []);
  }
  // items that are no capability, a second item with an id, a parent that does not exist, a node that is its own parent
  const odd = sky.tree({project: "odd", capabilities: [null, 5, "x", {}, {id: ""}, {id: "a", parent: "nowhere"}, {id: "a", label: "again"},
    {id: "b", parent: "b"}, {id: 12, parent: "a", interface: "many", depends_on: "a"}, {id: "c", parent: "a", interface: -4, depends_on: [null, {}, "c", "a"]}]});
  assert.equal(odd.root, "$root", "several roots hang from one that is made up");
  assert.equal(odd.byId.$root.synthetic, true);
  assert.equal(odd.byId.$root.label, "odd");
  assert.deepEqual(odd.nodes.map(node => [node.id, node.parent, node.depth]), [["$root", null, 0], ["a", "$root", 1], ["12", "a", 2], ["c", "a", 2], ["b", "$root", 1]]);
  assert.equal(odd.byId.a.label, "a", "the first item with an id is kept");
  assert.deepEqual([odd.byId["12"].sats, odd.byId.c.sats], [0, 0]);
  assert.deepEqual(odd.relations, [["c", "a"]]);
  // cycles: each is cut once, and every node is still in the tree
  const loop = sky.tree({nodes: [{id: "app", parent: null}, {id: "x", parent: "z"}, {id: "y", parent: "x"}, {id: "z", parent: "y"}, {id: "p", parent: "q"}, {id: "q", parent: "p"}]});
  assert.equal(loop.nodes.length, 7);
  assert.deepEqual(loop.byId.$root.children, ["app", "x", "p"]);
  assert.deepEqual([loop.byId.y.parent, loop.byId.z.parent, loop.byId.q.parent], ["x", "y", "p"]);
  // an id that is the name of something every object has
  const named = sky.tree([{id: "constructor", parent: null}, {id: "__proto__", parent: "constructor"}, {id: "toString", parent: "__proto__"}]);
  assert.deepEqual(named.nodes.map(node => node.id), ["constructor", "__proto__", "toString"]);
  assert.equal(named.byId.toString.depth, 2);
  assert.equal(sky.tree({name: "old", capabilities: [{id: "a"}, {id: "b"}]}).byId.$root.label, "old");
});

test("tree takes four hundred capabilities and a chain as deep as that", () => {
  const wide = sky.tree(plan(19, 20, 30));
  assert.equal(wide.nodes.length, 400);
  assert.equal(wide.byId.root.weight, 380);
  const chain = sky.tree(Array.from({length: 400}, (_, i) => ({id: "n" + i, parent: i ? "n" + (i - 1) : null})));
  assert.equal(chain.nodes.length, 400);
  assert.equal(chain.byId.n399.depth, 399);
  assert.equal(chain.byId.n0.weight, 1);
});

test("quota thins the small stars by one share for every capability", () => {
  const few = sky.tree(plan(3, 4, 5)), all = sky.quota(few);
  assert.equal(all["g0.l0"], 5);
  assert.equal(all.root, 0);
  const many = sky.tree(plan(19, 20, 30)), share = sky.quota(many), total = Object.values(share).reduce((sum, n) => sum + n, 0);
  assert.ok(total <= 1200 && total > 1000, "about 1,200 in all: " + total);
  assert.equal(new Set(many.nodes.filter(node => node.leaf).map(node => share[node.id])).size, 1, "equal capabilities keep equal numbers");
  for (const node of many.nodes) assert.ok(node.sats === 0 ? share[node.id] === 0 : share[node.id] >= 1);
  assert.equal(sky.quota(sky.tree([{id: "a", interface: 500}])).a, 40, "no capability shows more than forty of its own");
  const kept = sky.quota(many, new Set(["root", "g0", "g0.l0"]));
  assert.deepEqual(Object.keys(kept).sort(), ["g0", "g0.l0", "root"]);
  assert.equal(kept["g0.l0"], 30, "what is left out leaves room for what stays");
  assert.deepEqual(sky.quota(sky.tree(null)), Object.create(null));
});

test("layout3d is the same for the same tree and seed, finite, and scaled to a unit extent", () => {
  for (const t of [small(), sky.tree(plan(9, 12, 8)), sky.tree(plan(19, 20, 30))]) {
    const a = sky.layout3d(t, {seed: "5f1d"}), b = sky.layout3d(t, {seed: "5f1d"});
    assert.deepEqual(a, b);
    assert.notEqual(a.pos[t.root], b.pos[t.root], "each answer is the caller's own to change");
    assert.deepEqual(Object.keys(a.pos).sort(), t.nodes.map(node => node.id).sort(), "every capability has a place and nothing else has");
    const points = Object.values(a.pos), stars = Object.values(a.sats).flat();
    for (const p of points.concat(stars)) assert.ok(p.length === 3 && p.every(Number.isFinite));
    assert.ok(nearest(points) > .01, "no two capabilities at one place: " + nearest(points));
    const reach = Math.max(...points.concat(stars).map(p => Math.hypot(...p)));
    assert.ok(Math.abs(reach - 1) < 1e-9 && a.extent === 1, "the farthest point is one extent from the origin");
    assert.ok(Math.hypot(...a.pos[t.root]) < .5, "the scene turns near its root: " + Math.hypot(...a.pos[t.root]));
    const share = sky.quota(t);
    for (const node of t.nodes) assert.equal(a.sats[node.id].length, share[node.id]);
    assert.ok(stars.length <= 1200);
    // limbs go outward: a group stands farther from the root than its parent, and so do most of its leaves (a tuft
    // of leaves stands round its group, so some of them look back)
    let outward = 0;
    for (const node of t.nodes) if (node.depth > 1 && distance(a.pos[node.id], a.pos[t.root]) > distance(a.pos[node.parent], a.pos[t.root])) outward++;
    assert.ok(outward >= t.nodes.filter(node => node.depth > 1).length * .6, "outward: " + outward);
  }
  const t = small();
  assert.ok(Math.hypot(...sky.layout3d(t, {seed: 1}).pos.root) < .25, "a small tree turns round its root, or nearly");
  assert.notDeepEqual(sky.layout3d(t, {seed: "one"}).pos, sky.layout3d(t, {seed: "two"}).pos);
  assert.deepEqual(sky.layout3d(t, {seed: 7}), sky.layout3d(t, {seed: 7}));
  assert.deepEqual(sky.layout3d(t), sky.layout3d(t, {}), "no seed is a seed too");
});

test("layout3d places the kept capabilities and no other", () => {
  const t = small(), keep = new Set(["root", "g0", "g0.l0", "g0.l1", "g2", "g2.l3"]);
  const kept = sky.layout3d(t, {seed: 1, keep});
  assert.deepEqual(Object.keys(kept.pos).sort(), Array.from(keep).sort());
  assert.deepEqual(Object.keys(kept.sats).sort(), Array.from(keep).sort());
  assert.ok(nearest(Object.values(kept.pos)) > .01);
  assert.deepEqual(sky.layout3d(t, {seed: 1, keep}), kept, "the same selection gives the same places");
  // a selection that keeps a child without its parent, or leaves the root out, is still laid out whole
  const loose = sky.layout3d(t, {seed: 1, keep: new Set(["g0.l0", "g1.l1", "g2", "nobody"])});
  assert.deepEqual(Object.keys(loose.pos).sort(), ["g0.l0", "g1.l1", "g2"]);
  assert.ok(nearest(Object.values(loose.pos)) > .01);
  assert.deepEqual(Object.keys(sky.layout3d(t, {keep: ["root", "g1"]}).pos).sort(), ["g1", "root"], "a list is taken for a set");
  assert.deepEqual(sky.layout3d(t, {keep: new Set()}), {pos: Object.create(null), sats: Object.create(null), extent: 1});
  assert.deepEqual(sky.layout3d(t, {seed: 1, keep: new Set(t.nodes.map(node => node.id))}), sky.layout3d(t, {seed: 1}), "everything kept is the whole tree");
});

test("a selection is derived from the whole layout: what is kept moves little and stays one picture", () => {
  let sum = 0, trees = 0;
  for (const [name, source] of Object.entries(SHAPES)) {
    const t = sky.tree(source), keep = halfOf(t);
    if (t.nodes.length < 12 || keep.size === t.nodes.length) continue;
    const whole = sky.layout3d(t, {seed: name}), kept = sky.layout3d(t, {seed: name, keep}), ids = Object.keys(kept.pos);
    assert.deepEqual(ids.slice().sort(), Array.from(keep).sort(), name);
    const moved = ids.reduce((total, id) => total + distance(whole.pos[id], kept.pos[id]), 0) / ids.length;
    assert.ok(moved < .34, name + ": the kept capabilities move " + moved.toFixed(3) + " of the scene's radius on average");
    assert.ok(nearest(Object.values(kept.pos)) > .003, name + ": none on another");
    const reach = Math.max(...Object.values(kept.pos).concat(Object.values(kept.sats).flat()).map(p => Math.hypot(...p)));
    assert.ok(Math.abs(reach - 1) < 1e-9, name + ": scaled to a unit extent again");
    sum += moved; trees++;
  }
  assert.ok(trees >= 15 && sum / trees < .2, "over the bench's shapes: " + (sum / trees).toFixed(3));
  // A group that keeps one leaf of twenty comes in toward its parent: what stays is not a few far clumps.
  const t = sky.tree(plan(4, 20, 2)), keep = new Set(["root", "g0", "g1", "g2", "g3", "g0.l0", "g1.l0", "g2.l0", "g3.l0"]);
  const whole = sky.layout3d(t, {seed: 3}), kept = sky.layout3d(t, {seed: 3, keep});
  const limb = lay => ["g0", "g1", "g2", "g3"].reduce((total, id) => total + distance(lay.pos[id], lay.pos.root), 0);
  const twig = lay => ["g0", "g1", "g2", "g3"].reduce((total, id) => total + distance(lay.pos[id + ".l0"], lay.pos[id]), 0);
  assert.ok(limb(kept) / twig(kept) < .8 * limb(whole) / twig(whole), "limbs shorten against their twigs when the tufts they carried are gone");
});

test("layout3d lays out every shape of the bench: all apart, inside one extent, the same twice", () => {
  for (const [name, source] of Object.entries(SHAPES)) {
    const t = sky.tree(source), a = sky.layout3d(t, {seed: name}), b = sky.layout3d(sky.tree(source), {seed: name});
    assert.deepEqual(a, b, name + ": the same twice, from a tree made afresh");
    assert.deepEqual(Object.keys(a.pos).sort(), t.nodes.map(node => node.id).sort(), name);
    const points = Object.values(a.pos), all = points.concat(Object.values(a.sats).flat());
    assert.ok(all.every(p => p.length === 3 && p.every(Number.isFinite)), name);
    assert.ok(all.every(p => Math.hypot(...p) <= 1 + 1e-9), name + ": inside one extent");
    if (points.length > 1) assert.ok(nearest(points) > .004, name + ": no two capabilities at one place: " + nearest(points));
    if (points.length > 1) assert.ok(Math.max(...all.map(p => Math.hypot(...p))) > 1 - 1e-9, name + ": and it fills the extent");
  }
});

test("layout3d shapes the scene to the stage: a disc for a wide one, a spindle for a tall one", () => {
  for (const name of ["like-detectron2", "like-tqdm", "like-sglang", "balanced-4x4x4"]) {
    const t = sky.tree(SHAPES[name]);
    const slim = lay => { const p = Object.values(lay.pos); return Math.max(...p.map(q => Math.abs(q[1]))) / Math.max(...p.map(q => Math.hypot(q[0], q[2]))); };
    const wide = sky.layout3d(t, {seed: name, aspect: 1.6}), tall = sky.layout3d(t, {seed: name, aspect: .47});
    assert.deepEqual(sky.layout3d(t, {seed: name}), wide, "a stage of sixteen to ten when none is told");
    assert.ok(slim(wide) < .75, name + ": flatter than it is wide: " + slim(wide));
    assert.ok(slim(tall) > 1.25 * slim(wide) && slim(tall) > .8, name + ": a tall stage gets a tall scene: " + slim(tall) + " against " + slim(wide));
    assert.ok(nearest(Object.values(tall.pos)) > .004);
    assert.deepEqual(sky.layout3d(t, {seed: name, aspect: .47}), tall);
  }
  // a chain is an open spiral, not a ring: its end is far from its start
  const chain = sky.layout3d(sky.tree(SHAPES["chain-12"]), {seed: 1});
  assert.ok(distance(chain.pos.link0, chain.pos.link11) > .6, "a chain does not close on itself: " + distance(chain.pos.link0, chain.pos.link11));
  // one capability alone: its small stars are a cluster round it, not specks at the stage's edges
  const one = sky.layout3d(sky.tree([{id: "only", interface: 7}]), {seed: 1});
  assert.ok(Math.max(...one.sats.only.map(p => Math.hypot(...p))) <= .35 + 1e-9);
});

test("a tiny tree is a small figure in the middle: a capped glow, short limbs, leaves never in one line, every name", () => {
  const halves = canvas => canvas.calls.filter(call => call[0] === "drawImage").map(call => call[4] / 2);
  for (const [width, height] of [[1440, 900], [400, 860]]) {
    // One capability, passing: its glow is no floodlight (it was 168 px to each side on a desktop).
    const lone = fakeCanvas(width, height), alone = sky.mount(lone, {seed: "s", auto: false, reduced: false});
    alone.set({tree: sky.tree(SHAPES.one), states: new Map([["only", {state: "pass"}]])}).frame(0);
    assert.ok(Math.max(...halves(lone)) <= 80, width + ": the widest sprite of one capability: " + Math.max(...halves(lone)));
    alone.destroy();
    // A root with one to six leaves: over a whole turn the figure stays well inside the stage, no two capabilities
    // on each other, every name written; three leaves are an open triangle at every turn.
    for (const leaves of [1, 2, 3, 4, 6]) {
      const canvas = fakeCanvas(width, height), view = sky.mount(canvas, {seed: "s", auto: false, reduced: false});
      const t = sky.tree([{id: "root", label: "root", parent: null, interface: ["a"]}].concat(Array.from({length: leaves}, (_, i) => ({id: "leaf" + i, label: "leaf" + i, parent: "root", interface: ["a", "b"]}))));
      view.set({tree: t});
      for (let turn = 0; turn < 16; turn++) {
        canvas.calls.length = 0;
        view.frame(turn * Math.PI / 8 / .07);
        const places = view.places(), all = Object.values(places), xs = all.map(p => p.x), ys = all.map(p => p.y), note = width + " px, " + leaves + " leaves, turn " + turn;
        assert.ok(Math.max(...xs) - Math.min(...xs) <= .62 * Math.min(width, height) && Math.max(...ys) - Math.min(...ys) <= .62 * Math.min(width, height), note + ": a small figure");
        assert.ok(Math.abs((Math.max(...xs) + Math.min(...xs)) / 2 - width / 2) < .2 * width, note + ": in the middle");
        assert.ok(nearest(all.map(p => [p.x, p.y])) > 30, note + ": none on another: " + nearest(all.map(p => [p.x, p.y])));
        assert.equal(canvas.calls.filter(call => call[0] === "fillText").length, leaves + 1, note + ": every name");
        if (leaves === 3) {
          const [a, b, c] = ["leaf0", "leaf1", "leaf2"].map(id => places[id]), long = Math.max(distance([a.x, a.y], [b.x, b.y]), distance([a.x, a.y], [c.x, c.y]), distance([b.x, b.y], [c.x, c.y]));
          assert.ok(Math.abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / (long * long) > .2, note + ": the leaves are not in one line");
        }
      }
      view.destroy();
    }
  }
  // A repository of twenty capabilities or more is not held back: it fills the stage as before.
  const canvas = fakeCanvas(1440, 900), view = sky.mount(canvas, {seed: "s", auto: false, reduced: false});
  view.set({tree: sky.tree(SHAPES["like-tqdm"])}).frame(0);
  const xs = Object.values(view.places()).map(p => p.x);
  assert.ok(Math.max(...xs) - Math.min(...xs) > .45 * 1440, "a small repository still fills the stage: " + (Math.max(...xs) - Math.min(...xs)));
  view.destroy();
});

test("a crowded scene is cleared on the screen: few capabilities stand in front of each other as the sky turns", () => {
  // Pairs nearer than a leaf's disc on the screen (seen as the camera sees a wide stage, without perspective), the mean of eight turns.
  const covered = lay => {
    const P = Object.values(lay.pos), ct = Math.cos(17 * Math.PI / 180), st = Math.sin(17 * Math.PI / 180);
    let pairs = 0;
    for (let turn = 0; turn < 8; turn++) {
      const a = turn * Math.PI / 4 + .2, c = Math.cos(a), s = Math.sin(a), q = P.map(p => [p[0] * c + p[2] * s, p[0] * s * st + p[1] * ct - p[2] * c * st]);
      for (let i = 0; i < q.length; i++) for (let j = i + 1; j < q.length; j++) if (distance(q[i], q[j]) < .012) pairs++;
    }
    return pairs / 8;
  };
  // (without the pass: 68, 97 and 20 pairs)
  for (const [name, most] of [["like-sglang", 28], ["mixed-400", 36], ["like-networkx", 8]]) {
    const t = sky.tree(SHAPES[name]), lay = sky.layout3d(t, {seed: name});
    assert.ok(covered(lay) <= most, name + ": " + covered(lay) + " pairs cover each other");
    assert.ok(nearest(Object.values(lay.pos)) > .004, name + ": and none is nearer in space for it");
  }
  // On a phone the scene is taller than it is wide, so the sky is filled downward too.
  for (const name of ["like-sglang", "like-detectron2", "like-tqdm"]) {
    const p = Object.values(sky.layout3d(sky.tree(SHAPES[name]), {seed: name, aspect: .7}).pos);
    const slim = Math.max(...p.map(q => Math.abs(q[1]))) / Math.max(...p.map(q => Math.hypot(q[0], q[2])));
    assert.ok(slim > 1.1, name + ": half as tall again as a phone's stage is wide: " + slim);
  }
});

test("layout3d takes an empty tree, one capability, twins and a flat four hundred", () => {
  assert.deepEqual(sky.layout3d(sky.tree(null), {seed: 1}), {pos: Object.create(null), sats: Object.create(null), extent: 1});
  assert.deepEqual(sky.layout3d(null), {pos: Object.create(null), sats: Object.create(null), extent: 1});
  const one = sky.layout3d(sky.tree([{id: "only", interface: 6}]), {seed: 1});
  assert.deepEqual(one.pos.only, [0, 0, 0]);
  assert.equal(one.sats.only.length, 6);
  const flat = sky.tree(Array.from({length: 400}, (_, i) => ({id: "n" + i, parent: i ? "n0" : null})));
  const wide = sky.layout3d(flat, {seed: 3}), points = Object.values(wide.pos);
  assert.equal(points.length, 400);
  assert.ok(points.every(p => p.every(Number.isFinite)));
  assert.ok(nearest(points) > .005, "four hundred leaves of one root are all apart: " + nearest(points));
  const chain = sky.layout3d(sky.tree(Array.from({length: 60}, (_, i) => ({id: "n" + i, parent: i ? "n" + (i - 1) : null}))), {seed: 3});
  assert.ok(nearest(Object.values(chain.pos)) > 1e-4, "a chain whose limbs grow ever shorter still has no two at one place");
});

// Two row boxes share some of the stage.
const overlap = (a, b) => a.x < b.x + b.w - .01 && b.x < a.x + a.w - .01 && a.y < b.y + b.h - .01 && b.y < a.y + a.h - .01;
function soundFlat(name, t, lay, width) {
  const ids = lay.rows.map(row => row.id);
  assert.deepEqual(ids.slice().sort(), Object.keys(lay.pos).sort(), name + ": a row for every capability that has a place");
  assert.equal(new Set(ids).size, ids.length, name + ": and one only");
  for (const row of lay.rows.concat(lay.continued)) {
    assert.ok([row.x, row.y, row.w, row.h].every(Number.isFinite) && row.w > 20 && row.h === lay.row, name + ": a row is a box");
    assert.ok(row.x >= 0 && row.x + row.w <= width + .01, name + ": inside the stage's width: " + row.id + " " + row.x + "+" + row.w);
    assert.ok(row.y >= 0 && row.y + row.h <= lay.size[1] + .01, name + ": inside the tree's height");
  }
  for (const row of lay.rows) {
    const at = lay.pos[row.id];
    assert.ok(at[0] > row.x && at[0] < row.x + row.w && Math.abs(at[1] - row.y - row.h / 2) < .01, name + ": the tick box stands in its row");
    assert.equal(row.depth, t.byId[row.id].depth, name);
    assert.equal(row.group, !t.byId[row.id].leaf, name);
    assert.equal(row.hidden > 0, row.folded, name);
  }
  const boxes = lay.rows.concat(lay.continued).slice().sort((a, b) => a.y - b.y);
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length && boxes[j].y < boxes[i].y + boxes[i].h; j++) {
    assert.ok(!overlap(boxes[i], boxes[j]), name + ": two rows overlap: " + boxes[i].id + " and " + boxes[j].id);
  }
  for (const line of lay.lines) assert.ok(line.length >= 4 && line.every(Number.isFinite) && line.every((value, i) => i % 2 || (value >= 0 && value <= width)), name + ": a hairline on the stage");
  assert.equal(lay.links.length, lay.rows.length - 1, name + ": a link to every row but the root's");
  for (const [parent, child] of lay.links) assert.ok(lay.pos[parent] && lay.pos[child], name);
  const hidden = lay.rows.reduce((sum, row) => sum + row.hidden, 0);
  assert.equal(lay.rows.length + hidden, t.nodes.length, name + ": every capability is on a row or counted under a folded group");
}

test("layout2d is an outline in columns under the root's row, with the lines of a tree", () => {
  const t = small(), a = sky.layout2d(t, {width: 1200, height: 700}), b = sky.layout2d(t, {width: 1200, height: 700});
  assert.deepEqual(a, b);
  assert.equal(a.kind, "outline");
  soundFlat("small", t, a, 1200);
  assert.deepEqual(Object.keys(a.pos).sort(), t.nodes.map(node => node.id).sort());
  assert.deepEqual(a.size, [1200, 700], "a tree shorter than the stage is given the whole stage");
  const rows = Object.fromEntries(a.rows.map(row => [row.id, row]));
  assert.ok(Math.abs(rows.root.x + rows.root.w / 2 - 600) <= 1, "the root's row stands in the middle");
  assert.ok(a.rows.every(row => row.id === "root" || row.y >= rows.root.y + rows.root.h), "above every other row");
  assert.ok(rows.root.y > 60 && Math.max(...a.rows.map(row => row.y + row.h)) < 640, "a small tree stands in the stage, not at its top: " + rows.root.y);
  assert.deepEqual([a.row, a.type], [32, 14], "with taller rows and larger names");
  for (const node of t.nodes) {
    if (node.parent === null) continue;
    assert.equal(rows[node.id].x > rows[node.parent].x || node.depth === 1, true, "a child stands a step to the right under its parent");
    if (node.depth > 1) assert.ok(rows[node.id].y > rows[node.parent].y && rows[node.id].column === rows[node.parent].column, "in its block");
  }
  assert.ok(a.columns.n >= 2 && new Set(["g0", "g1", "g2"].map(id => rows[id].column)).size === a.columns.n, "small groups are blocks side by side");
  for (const id of ["g0", "g1", "g2"]) assert.ok(t.byId[id].children.every(kid => rows[kid].column === rows[id].column), "a block is never split");
  assert.ok(nearest(Object.values(a.pos)) >= 20, "no two tick boxes at one place, a row apart at least");
  // the hairlines: one down from the root, one across to the columns, a rail and a stub for every child
  assert.ok(a.lines.length >= 2 + 3 + t.nodes.length - 1);
  assert.ok(a.lines.some(line => Math.abs(line[0] - 600) < 1 && line[1] < line[3] && line[1] >= rows.root.y + rows.root.h - 4), "a line leaves the root's row downward");
  // a parent's leaves come before its groups, and the root's own leaves are a block of their own, first
  const mixed = sky.tree([{id: "r"}, {id: "g", parent: "r"}, {id: "g.a", parent: "g"}, {id: "x", parent: "r"}, {id: "h", parent: "r"}, {id: "h.a", parent: "h"}, {id: "y", parent: "r"}]);
  assert.deepEqual(sky.layout2d(mixed, {width: 1200, height: 700}).rows.map(row => row.id), ["r", "x", "y", "g", "g.a", "h", "h.a"]);
});

test("layout2d folds what it must for the first view to fit one stage, and obeys the folds it is given", () => {
  const t = small(), shut = sky.layout2d(t, {width: 1200, height: 700, collapsed: new Set(["g1"])});
  assert.deepEqual(Object.keys(shut.pos).sort(), t.nodes.filter(node => node.parent !== "g1").map(node => node.id).sort());
  assert.ok(shut.links.every(link => link[0] !== "g1"));
  const g1 = shut.rows.find(row => row.id === "g1");
  assert.deepEqual([g1.folded, g1.hidden, g1.count, shut.collapsed, shut.chosen], [true, 4, 4, ["g1"], false], "the group itself stays, and says what it hides");
  assert.deepEqual(Object.keys(sky.layout2d(t, {width: 1200, height: 700, collapsed: ["root"]}).pos), ["root"]);
  // none given: the layout chooses, and a small tree needs none; an empty set is a choice too and is obeyed
  assert.deepEqual([sky.layout2d(t, {width: 1200, height: 700}).collapsed, sky.layout2d(t, {width: 1200, height: 700}).chosen], [[], true]);
  assert.deepEqual(sky.folds(t, {width: 1200, height: 700}), []);
  const big = sky.tree(SHAPES["like-sglang"]), first = sky.layout2d(big, {width: 1440, height: 900});
  assert.ok(first.collapsed.length > 0 && first.chosen, "a big tree starts with groups folded");
  assert.ok(first.size[1] <= 900 && Math.max(...first.rows.map(row => row.y + row.h)) <= 900, "so that it fits one stage: " + first.size[1]);
  assert.ok(first.rows.length >= 90, "and still shows much of it: " + first.rows.length);
  assert.deepEqual(sky.folds(big, {width: 1440, height: 900}), first.collapsed);
  assert.deepEqual(sky.layout2d(big, {width: 1440, height: 900, collapsed: null}), first, "null is none given");
  assert.deepEqual(sky.layout2d(big, {width: 1440, height: 900, collapsed: first.collapsed}).pos, first.pos, "the layout's own folds given back are the same view");
  const open = sky.layout2d(big, {width: 1440, height: 900, collapsed: new Set()});
  assert.deepEqual([open.rows.length, open.collapsed, open.chosen], [398, [], false], "an empty set opens everything");
  soundFlat("like-sglang, all open", big, open, 1440);
  // the deepest groups fold first: every folded group stands below the first level when folding those is enough
  const depths = first.collapsed.map(id => big.byId[id].depth);
  assert.ok(Math.min(...depths) >= 1 && depths.filter(depth => depth >= 2).length >= depths.length / 2);
  // a group opened in a big tree runs on into the columns to its right, not down one endless column
  const largest = first.rows.filter(row => row.folded).sort((p, q) => q.hidden - p.hidden)[0];
  const opened = sky.layout2d(big, {width: 1440, height: 900, collapsed: first.collapsed.filter(id => id !== largest.id)});
  soundFlat("like-sglang, one opened", big, opened, 1440);
  assert.ok(opened.size[1] <= 900 + (largest.hidden + 4) * 24 / 2, "opening " + largest.hidden + " rows makes the tree " + opened.size[1] + " tall");
  const before = Object.fromEntries(first.rows.map(row => [row.id, row]));
  const upTo = opened.rows.findIndex(row => row.id === largest.id), stayed = opened.rows.slice(0, upTo + 1).filter(row => before[row.id] && before[row.id].x === row.x && before[row.id].y === row.y);
  assert.ok(stayed.length >= (upTo + 1) * .9, "what comes before the opened group stays where it was: " + stayed.length + " of " + (upTo + 1));
  assert.deepEqual(sky.layout2d(sky.tree(null), {width: 800, height: 600}),
    {pos: Object.create(null), size: [800, 0], links: [], kind: "outline", row: 0, type: 12, lead: 16, box: 14, rows: [], lines: [], continued: [], collapsed: [], chosen: true, columns: {n: 0, width: 0, x: []}});
  assert.deepEqual(sky.layout2d(null).pos, Object.create(null));
});

test("layout2d on a phone is one column as wide as the stage, rows a finger can hit, long runs of leaves wrapped", () => {
  const big = sky.tree(plan(9, 12, 8)), phone = sky.layout2d(big, {width: 400, height: 760, collapsed: new Set()});
  soundFlat("phone", big, phone, 400);
  assert.deepEqual([phone.kind, phone.row, phone.columns.n, phone.rows.length], ["outline", 40, 1, big.nodes.length]);
  assert.equal(new Set(phone.rows.map(row => row.y)).size, big.nodes.length, "every capability on a row of its own");
  for (const row of phone.rows) assert.ok(row.h === 40 && row.x + row.w >= 400 - 13 && row.w >= 150, "the whole width is the target: " + row.id);
  const rows = Object.fromEntries(phone.rows.map(row => [row.id, row]));
  assert.ok(rows["g0.l0"].x > rows.g0.x && rows.g0.x > rows.root.x, "indented by depth");
  assert.ok(sky.layout2d(big, {width: 400, height: 760}).size[1] <= 2 * 760, "the first view is two stages at most");
  // two hundred leaves under one root wrap into columns inside their block: a few stages, not seven
  const flat = sky.tree(SHAPES["flat-200"]), wrapped = sky.layout2d(flat, {width: 400, height: 860});
  soundFlat("flat-200 on a phone", flat, wrapped, 400);
  assert.ok(wrapped.size[1] <= 4 * 860 && wrapped.rows.length === 201, "200 leaves take " + (wrapped.size[1] / 860).toFixed(1) + " stages");
  assert.ok(new Set(wrapped.rows.map(row => row.x)).size >= 3, "side by side");
  // a tree too deep for the stage keeps room for every name
  const deep = sky.layout2d(sky.tree(Array.from({length: 30}, (_, i) => ({id: "n" + i, parent: i ? "n" + (i - 1) : null}))), {width: 400, height: 500, collapsed: []});
  assert.ok(deep.rows.every(row => row.w >= 120 + 22 && row.x + row.w <= 400));
});

test("layout2d lays out every shape of the bench on a desktop and on a phone: no row on another, none off the stage", () => {
  for (const [name, source] of Object.entries(SHAPES)) {
    const t = sky.tree(source);
    for (const [width, height] of [[1440, 900], [400, 860]]) {
      const first = sky.layout2d(t, {width, height}), again = sky.layout2d(sky.tree(source), {width, height});
      assert.deepEqual(first, again, name + ": the same twice");
      soundFlat(name + " " + width, t, first, width);
      assert.equal(first.size[0], width);
      const foldable = t.nodes.some(node => !node.leaf && node.id !== t.root);
      if (width > 640) assert.ok(first.size[1] <= height, name + ": the first view fits one " + width + "x" + height + " stage: " + first.size[1]);
      else assert.ok(first.size[1] <= (foldable ? 2 : 4) * height + 60, name + ": the first view on a phone is " + (first.size[1] / height).toFixed(1) + " stages");
      soundFlat(name + " " + width + " open", t, sky.layout2d(t, {width, height, collapsed: new Set()}), width);
    }
  }
  if (SHAPES["bench:sglang"]) {
    const t = sky.tree(SHAPES["bench:sglang"]), first = sky.layout2d(t, {width: 1440, height: 900});
    assert.ok(first.size[1] <= 900 && first.rows.length >= 100 && first.collapsed.length > 0, "sglang's first view is one stage: " + first.rows.length + " rows");
  }
});

test("the view draws the cloud: sprites laid on as light, lines, names, at twice the pixels at most", () => {
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), t = small();
  view.set({tree: t}).frame(0);
  assert.deepEqual([canvas.width, canvas.height], [2400, 1400], "a screen of three device pixels is drawn at two");
  assert.equal(canvas.getContext().globalCompositeOperation, "source-over", "left as it was found");
  const stars = t.nodes.reduce((sum, node) => sum + node.sats, 0);
  assert.ok(count(canvas, "drawImage") >= t.nodes.length + stars, "a sprite for every capability and every small star");
  assert.ok(count(canvas, "stroke") > 0 && count(canvas, "lineTo") >= t.nodes.length - 1 + stars);
  assert.ok(canvas.calls.some(call => call[0] === "fillText" && call[1] === "Project"), "the root is named");
  assert.ok(canvas.calls.some(call => call[0] === "fillText" && /^Group/.test(call[1])), "and the groups nearest the eye");
  const state = view.state();
  assert.deepEqual([state.mode, state.morph, state.capabilities, state.kept, state.stars, state.running], ["3d", 0, 16, 16, stars, false]);
  // the same time gives the same picture; a later time one that has turned
  const first = flat(view.places());
  canvas.calls.length = 0;
  view.frame(0);
  assert.deepEqual(flat(view.places()), first);
  view.frame(4);
  assert.notDeepEqual(flat(view.places()), first);
  view.destroy();
});

test("places and pick: only capabilities, the nearest within reach", () => {
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), t = small();
  view.set({tree: t}).frame(1);
  const places = view.places();
  assert.deepEqual(Object.keys(places).sort(), t.nodes.map(node => node.id).sort());
  for (const [id, p] of Object.entries(places)) {
    assert.ok([p.x, p.y, p.r].every(Number.isFinite) && p.r > 0 && p.shown && p.inside, id);
    const found = view.pick(p.x, p.y);
    assert.ok(found === id || Math.hypot(places[found].x - p.x, places[found].y - p.y) < .02, "a capability is found at its own place");
  }
  assert.ok(places.root.r > places.g0.r && places.g0.r * 1.6 > places["g0.l0"].r, "the root largest, a group larger than a leaf");
  assert.equal(view.pick(-500, -500), null);
  assert.equal(view.pick(3, 3), null, "nothing in an empty corner");
  const ids = new Set(t.nodes.map(node => node.id));
  for (let x = 0; x <= 1200; x += 40) for (let y = 0; y <= 700; y += 40) { const id = view.pick(x, y); assert.ok(id === null || ids.has(id)); }
  const p = places["g1.l2"];
  assert.equal(view.pick(p.x + 9, p.y - 9), view.pick(p.x + 9, p.y - 9, 22));
  assert.equal(view.pick(p.x + 300, p.y, 5) === "g1.l2", false);
  view.destroy();
});

test("set moves from what is shown to the new scene and reaches it", () => {
  const t = small(), keep = new Set(["root", "g0", "g0.l0", "g0.l1", "g2", "g2.l3"]);
  const states = new Map(t.nodes.map(node => [node.id, {state: keep.has(node.id) ? "ready" : "out", gap: false, live: null, tests: {total: 0, passed: 0}}]));
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0}), moves = [];
  view.on("move", () => moves.push(1));
  view.set({tree: t}).frame(0);
  const start = view.places();
  view.set({keep, states, instant: false});
  assert.equal(view.state().moving, true);
  view.frame(.7);
  const middle = view.places();
  view.frame(6);
  const end = view.places();
  // a second view shown the same scene at once is where the first one ends up
  const other = sky.mount(fakeCanvas(1200, 700), {seed: "s", spin: 0});
  other.set({tree: t, keep, states}).frame(6);
  const target = other.places();
  assert.ok(apart(end, target) < .01, "the move ends at the scene set: " + apart(end, target));
  assert.ok(apart(start, middle) > 2 && apart(middle, end) > 2, "and passes between the two on the way");
  assert.equal(view.state().moving, false);
  assert.equal(view.state().kept, keep.size);
  for (const id of Object.keys(end)) assert.equal(end[id].shown, keep.has(id), id);
  assert.ok(moves.length >= 3, "the page is told when the places change");
  // what left is dust: no line, never picked
  for (const id of Object.keys(end)) if (!keep.has(id)) assert.notEqual(view.pick(end[id].x, end[id].y, 1), id);
  // the states alone say what is kept when no selection is given
  const derived = sky.mount(fakeCanvas(1200, 700), {seed: "s", spin: 0});
  derived.set({tree: t, states}).frame(6);
  assert.ok(apart(derived.places(), target) < .01);
  assert.equal(derived.state().kept, keep.size);
  // back to everything: the ones that left come back
  view.set({keep: null, states: null, instant: false}).frame(12);
  assert.equal(view.state().kept, t.nodes.length);
  assert.ok(apart(view.places(), start) < .01);
  view.destroy(); other.destroy(); derived.destroy();
});

test("3D to 2D and back: the capabilities slide to the tree's places and the small stars fade", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", pad: {top: 10, right: 20, bottom: 30, left: 40}});
  view.set({tree: t}).frame(0);
  const space = view.places();
  view.set({mode: "2d", instant: false}).frame(.7);
  const morph = view.state().morph;
  assert.ok(morph > .05 && morph < .95, "halfway the scene is between the two: " + morph);
  canvas.calls.length = 0;
  view.frame(5);
  assert.equal(view.state().morph, 1);
  const tree2d = sky.layout2d(t, {width: 1200 - 60, height: 700 - 40}), places = view.places();
  for (const node of t.nodes) {
    assert.ok(Math.abs(places[node.id].x - 40 - tree2d.pos[node.id][0]) < .01 && Math.abs(places[node.id].y - 10 - tree2d.pos[node.id][1]) < .01, node.id);
    assert.ok(places[node.id].w >= 40, "each name has room");
  }
  assert.ok(places.root.w < places["g0.l0"].w, "the root's row is as wide as its name; a leaf's runs to the end of its column");
  assert.equal(count(canvas, "drawImage"), t.nodes.filter(node => !node.leaf).length * 2 + t.nodes.filter(node => node.leaf).length, "no small star is drawn in the flat tree");
  assert.ok(count(canvas, "lineTo") >= tree2d.lines.length && count(canvas, "bezierCurveTo") === 0, "the layout's hairlines are drawn, and no cable of curves");
  const drawn = view.flat();
  assert.deepEqual([drawn.rows.length, drawn.row, drawn.type, drawn.collapsed, drawn.chosen], [t.nodes.length, tree2d.row, tree2d.type, [], true]);
  for (const row of drawn.rows) {
    const from = tree2d.rows.find(one => one.id === row.id);
    assert.ok(Math.abs(row.x - 40 - from.x) < .01 && Math.abs(row.y - 10 - from.y) < .01 && row.w === from.w, "the rows as drawn: the pad is in them");
    assert.ok(places[row.id].x > row.x && places[row.id].x < row.x + row.w && places[row.id].y > row.y && places[row.id].y < row.y + row.h);
  }
  assert.equal(count(canvas, "fillText"), 0, "the page writes the names there, not the canvas");
  // a collapsed group: its children are no longer shown, and go to where it stands
  view.set({collapsed: new Set(["g1"]), instant: false}).frame(9);
  const shut = view.places();
  assert.deepEqual([view.state().collapsed, view.flat().chosen, view.flat().rows.length], [["g1"], false, t.nodes.length - 4]);
  assert.equal(shut["g1.l0"].shown, false);
  assert.ok(Math.hypot(shut["g1.l0"].x - shut.g1.x, shut["g1.l0"].y - shut.g1.y) < .01);
  assert.equal(view.pick(shut.g1.x, shut.g1.y), "g1");
  // the choice in the flat tree changes looks, not places
  view.set({keep: new Set(["root", "g0", "g0.l0"]), instant: false}).frame(12);
  assert.ok(apart(view.places(), shut) < .01);
  assert.equal(view.places()["g2.l1"].shown, true, "what is not chosen is still shown in the tree");
  view.set({mode: "3d", keep: null, collapsed: null, instant: false}).frame(18);
  assert.equal(view.state().morph, 0);
  assert.deepEqual([view.flat(), view.state().collapsed], [null, []], "no flat tree in space");
  const back = sky.mount(fakeCanvas(1200, 700), {seed: "s", pad: {top: 10, right: 20, bottom: 30, left: 40}});
  back.set({tree: t}).frame(18);
  assert.ok(apart(view.places(), back.places()) < .01 && apart(space, view.places()) > 2);
  view.destroy(); back.destroy();
});

test("the flat tree scrolls when it is taller than the stage", () => {
  const canvas = fakeCanvas(1200, 500), view = sky.mount(canvas, {seed: "s", pad: 0}), t = sky.tree(plan(12, 24, 2));
  view.set({tree: t, mode: "2d"}).frame(0);
  assert.ok(view.state().collapsed.length > 0 && view.state().scrollMax === 0, "left to itself the tree is folded to fit the stage");
  view.set({collapsed: new Set()}).frame(0);
  const top = view.places(), most = view.state().scrollMax;
  assert.ok(most > 200, "every group open, it is taller than the stage: " + most);
  assert.equal(view.scroll(120), 120);
  view.frame(0);
  assert.ok(Math.abs(view.places().root.y - (top.root.y - 120)) < .01);
  assert.ok(Math.abs(view.flat().rows[0].y - (top.root.y - 120 - view.flat().row / 2)) < .01, "the rows scroll with it");
  assert.equal(view.scroll(1e9), most, "no farther than there is");
  assert.equal(view.scroll(-50), 0);
  let stopped = 0;
  canvas.fire("wheel", 600, 250, {deltaY: 90, deltaMode: 0, preventDefault() { stopped++; }});
  assert.deepEqual([view.scroll(), stopped], [90, 1], "the wheel scrolls it");
  canvas.fire("pointerdown", 600, 300); canvas.fire("pointermove", 600, 240); canvas.fire("pointerup", 600, 240);
  assert.equal(view.scroll(), 150, "and so does a drag");
  assert.ok(Object.values(view.places()).some(place => place.shown && !place.inside), "some of it is below the stage");
  view.destroy();
});

test("the view tells the layout the stage's shape, looks down from higher on a tall stage, and keeps names on the stage", () => {
  const t = sky.tree(plan(5, 6, 3)), asked = [];
  const spy = (tree, options) => { asked.push(options.aspect); return sky.layout3d(tree, options); };
  const wide = sky.mount(fakeCanvas(1440, 900), {seed: "s", layout3d: spy, pad: 0}), phoneCanvas = fakeCanvas(400, 860), tall = sky.mount(phoneCanvas, {seed: "s", layout3d: spy, pad: 0});
  wide.set({tree: t}).frame(0);
  tall.set({tree: t});
  phoneCanvas.calls.length = 0;
  tall.frame(0);
  assert.deepEqual(asked, [1.6, .45], "width over height, in steps of a twentieth");
  const box = view => { const p = Object.values(view.places()); return [Math.max(...p.map(q => q.x)) - Math.min(...p.map(q => q.x)), Math.max(...p.map(q => q.y)) - Math.min(...p.map(q => q.y))]; };
  const [w, h] = box(tall);
  assert.ok(h > w * 1.15 && h > 860 * .42, "the scene on a phone is taller than wide and takes a good part of its height: " + Math.round(w) + "x" + Math.round(h));
  assert.ok(box(wide)[0] > box(wide)[1], "and on a desktop wider than tall");
  // every name is whole on the stage: one that would run off the right edge stands on another side of its point
  const names = phoneCanvas.calls.filter(call => call[0] === "fillText");
  assert.ok(names.length >= 2 && names.length <= 5, "a few names on a phone: " + names.length);
  for (const [, label, x, y] of names) assert.ok(x >= 0 && x + label.length * 6.5 <= 400 && y > 0 && y < 860, label + " at " + x);
  wide.destroy(); tall.destroy();
});

test("names in space: more on a big tree, none over another, and the root's always", () => {
  const big = sky.tree(SHAPES["like-sglang"]), canvas = fakeCanvas(1440, 900), view = sky.mount(canvas, {seed: "s"});
  view.set({tree: big});
  canvas.calls.length = 0;
  view.frame(3);
  const names = canvas.calls.filter(call => call[0] === "fillText");
  assert.ok(names.length > 8 && names.length <= 20, "a big tree on a wide stage has more than eight names: " + names.length);
  assert.ok(names.some(call => call[1] === big.byId[big.root].label), "the root's among them");
  const boxes = names.map(([, label, x, y]) => ({x, y: y - 7, w: label.length * 6.5, h: 14}));
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) assert.ok(!overlap(boxes[i], boxes[j]), names[i][1] + " over " + names[j][1]);
  const places = Object.values(view.places()).filter(place => place.shown);
  for (const box of boxes.slice(1)) assert.ok(!places.some(place => place.x > box.x && place.x < box.x + box.w && place.y > box.y + 2 && place.y < box.y + box.h - 2), "no name lies over a star");
  view.destroy();
  const few = fakeCanvas(1200, 700), small3 = sky.mount(few, {seed: "s"});
  small3.set({tree: small()});
  few.calls.length = 0;
  small3.frame(0);
  assert.ok(few.calls.filter(call => call[0] === "fillText").some(call => /^Leaf/.test(call[1])), "a small tree names its leaves too");
  small3.destroy();
});

test("no name is written under a bar of the page: the canvas's edges the scene names as inset", () => {
  // The page's canvas lies under its bars: the sky is drawn there, the names keep clear of them.
  const canvas = fakeCanvas(1440, 900), view = sky.mount(canvas, {seed: "s"}), t = sky.tree(SHAPES["like-sglang"]);
  const written = inset => {
    view.set({tree: t, pad: {top: 90, right: 28, bottom: 140, left: 28}, inset});
    canvas.calls.length = 0;
    view.frame(3);
    return canvas.calls.filter(call => call[0] === "fillText");
  };
  const free = written(null), held = written({top: 260, bottom: 300});
  assert.ok(free.some(([, , , y]) => y < 260 || y > 600), "without an inset names stand anywhere on the canvas");
  assert.ok(held.length >= 1, "the root's name at least");
  for (const [, label, x, y] of held) assert.ok(y - 7 >= 260 && y + 7 <= 600 && x >= 0 && x + label.length * 6.5 <= 1440, label + " at " + x + ", " + y);
  // An inset that is no object, or holds no number, is none.
  for (const odd of ["x", 7, {top: "a", left: -5}]) assert.ok(written(odd).some(([, , , y]) => y < 260 || y > 600), JSON.stringify(odd));
  view.destroy();
});

test("the looks of the states, a ring for a gap, a pulse for one at work", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"});
  const look = state => new Map(t.nodes.map(node => [node.id, {state, gap: false, live: null}]));
  // every state draws, and an unknown one is drawn as not begun
  for (const state of ["dim", "ready", "wrote", "pass", "fail", "out", "nonsense"]) {
    canvas.calls.length = 0;
    view.set({tree: t, states: look(state), keep: null}).frame(1);
    assert.ok(count(canvas, "drawImage") > 0 || state === "out", state);
  }
  view.set({states: {root: "pass", g0: {state: "fail"}}}).frame(1);     // a plain object and a bare word are read too
  // a gap is one more ring; nothing else in this scene draws a circle
  view.set({states: look("wrote")});
  canvas.calls.length = 0;
  view.frame(1);
  assert.equal(count(canvas, "arc"), 0);
  const gaps = look("wrote");
  gaps.set("g0.l0", {state: "wrote", gap: true, live: null});
  gaps.set("g2.l2", {state: "wrote", gap: true, live: null});
  view.set({states: gaps});
  canvas.calls.length = 0;
  view.frame(1);
  assert.equal(count(canvas, "arc"), 2);
  gaps.set("g1", {state: "wrote", gap: true, live: null});
  gaps.set("root", {state: "wrote", gap: true, live: null});
  view.set({states: gaps});
  canvas.calls.length = 0;
  view.frame(1);
  assert.equal(count(canvas, "arc"), 2, "a group does not repeat its leaves' rings");
  // tests ready is told from selected at a glance: more light in the point and in its line; a passing leaf is green
  // to its heart, and only the root's heart and the wave are near white. (The small stars of "tests ready" were three
  // times those of "selected"; they are two and a half times now, because the small stars of the bright looks were
  // made quieter: a capability has to be the brightest thing of its own tuft.)
  const L = sky.LOOKS;
  assert.ok(L.ready.a >= 1.8 * L.dim.a && L.ready.la >= 3 * L.dim.la && L.ready.g > 1.5 * L.dim.g && L.ready.sa >= 2.5 * L.dim.sa);
  assert.ok(L.dim.a < L.cloud.a * .6 && L.pass.spot === "pass" && L.wrote.spot === "moss");
  // one at work pulses: more light at one moment than at another, and none of that for a visitor who asked for calm
  const busy = look("ready");
  busy.set("g0.l0", {state: "ready", gap: false, live: {job: "main"}});
  const light = at => { canvas.calls.length = 0; view.frame(at); return count(canvas, "drawImage"); };
  view.set({states: busy});
  assert.ok(light(1) > t.nodes.length * 2, "the pulse is light of its own");
  const still = sky.mount(fakeCanvas(1200, 700), {seed: "s", reduced: true});
  still.set({tree: t, states: busy}).frame(0);
  const calm = flat(still.places());
  still.frame(40);
  assert.deepEqual(flat(still.places()), calm, "no turning for a visitor who asked for less motion");
  assert.equal(still.celebrate(), false);
  view.destroy(); still.destroy();
});

// A canvas that also notes how strongly each sprite and each name is laid on: [what, the alpha in force, ...the call].
function inkCanvas(width, height, live) {
  const canvas = live ? liveCanvas(width, height) : fakeCanvas(width, height), base = canvas.getContext(), inks = [];
  const context = new Proxy(base, {
    get(target, key) {
      if (key !== "drawImage" && key !== "fillText") return target[key];
      return (...args) => { if (key === "drawImage" || target.globalCompositeOperation === "lighter") inks.push([key, target.globalAlpha, ...args]); return target[key](...args); };
    },
    set(target, key, value) { target[key] = value; return true; }
  });
  canvas.getContext = () => context;
  canvas.inks = inks;
  return canvas;
}
// A small repository whose names are whole sentences, each its own: `groups` packages of `leaves` capabilities.
function wordyPlan(groups, leaves) {
  const words = ["catalogs", "loaders", "samplers", "mappers", "builders", "registries", "evaluators", "writers", "checkers", "planners"];
  const capabilities = [{id: "root", label: "wordy", parent: null, interface: []}];
  for (let g = 0; g < groups; g++) {
    capabilities.push({id: "g" + g, label: "Package " + g + ": " + words[g % 10] + ", " + words[(g + 3) % 10] + " and " + words[(g + 6) % 10] + " of every kind", parent: "root", interface: ["a"]});
    for (let l = 0; l < (Array.isArray(leaves) ? leaves[g] : leaves); l++) {
      capabilities.push({id: "g" + g + ".l" + l, label: "Part " + g + "." + l + " " + words[(g + l) % 10] + " for datasets and metadata (" + words[(g * 3 + l) % 10] + ", " + words[(l + 7) % 10] + ")", parent: "g" + g, interface: ["a", "b", "c"]});
    }
  }
  return {capabilities, manifest_sha256: "wordy-" + groups};
}

test("a capability with no state of its own shows what its children show", () => {
  // Several roots: tree() hangs them from a root of its own making, of which the page's states know nothing.
  const capabilities = [];
  for (const top of ["a", "b", "c"]) {
    capabilities.push({id: top, label: "Top " + top, parent: null, interface: []});
    for (let i = 0; i < 3; i++) capabilities.push({id: top + i, label: "Leaf " + top + i, parent: top, interface: ["x"]});
  }
  const t = sky.tree({project: "demo", capabilities}), root = t.root, canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"});
  assert.equal(t.byId[root].synthetic, true);
  const all = state => new Map(t.nodes.filter(node => !node.synthetic).map(node => [node.id, {state, gap: true, live: null}]));
  const look = (states, id) => { view.set({tree: t, states, keep: null}).frame(1); return view.places()[id || root].look; };
  const change = (states, id, state) => { if (state === null) states.delete(id); else states.set(id, {state}); return states; };
  for (const state of ["dim", "ready", "wrote", "pass", "fail"]) assert.equal(look(all(state)), state, "all of them " + state);
  // the least advanced of its children
  const mixed = all("pass");
  assert.equal(look(change(mixed, "b", "wrote")), "wrote");
  assert.equal(look(change(mixed, "c", "ready")), "ready");
  assert.equal(look(change(mixed, "a", "dim")), "dim");
  assert.equal(look(change(mixed, "c", "nonsense")), "dim", "a state that is no state counts as not begun");
  // a child out of scope does not count; with none in scope there is nothing to show
  const scoped = all("pass");
  for (const id of ["b", "b0", "b1", "b2"]) change(scoped, id, "out");
  assert.equal(look(change(scoped, "a", "wrote")), "wrote");
  assert.equal(look(change(scoped, "a", "pass")), "pass");
  const none = all("out");
  assert.equal(look(none), "dim");
  // a failure always shows, whatever else is less advanced
  const failed = all("pass");
  assert.equal(look(change(failed, "c", "fail")), "fail");
  assert.equal(look(change(failed, "a", "dim")), "fail");
  // through a group that has no entry either
  const deep = all("pass");
  assert.equal(look(change(deep, "b", null)), "pass");
  assert.equal(look(deep, "b"), "pass");
  assert.equal(look(change(deep, "b1", "ready")), "ready");
  assert.equal(look(deep, "b"), "ready");
  assert.equal(look(change(deep, "b1", null), "b1"), "dim", "a leaf with no entry is not begun");
  // an entry the page does give is never overruled
  const given = all("pass");
  assert.equal(look(change(given, root, "dim")), "dim");
  given.set(root, "ready");
  assert.equal(look(given), "ready");
  assert.equal(look(change(given, root, "out")), "dim");
  // no ring: every leaf has a gap here, and the rings are the leaves' alone
  view.set({tree: t, states: all("pass"), keep: null});
  canvas.calls.length = 0;
  view.frame(1);
  assert.equal(count(canvas, "arc"), 9);
  // so a tree that passes all over is green to its root, and its wave runs
  assert.equal(view.celebrate(0), true, "the root no state was given for does not hold the wave back");
  // the white cloud and the choice in the flat tree are as they were
  assert.equal(look(null), "cloud");
  view.set({tree: t, states: null, mode: "2d", keep: new Set(["a", "a0"])}).frame(1);
  assert.deepEqual([view.places()[root].look, view.places().a.look], ["unpicked", "picked"]);
  view.destroy();
});

test("brightness tells the state before the distance", () => {
  const L = sky.LOOKS, steps = Array.from({length: 21}, (_, i) => i / 20);
  const span = (name, soft, part) => { const all = steps.map(near => sky.shine(name, near, soft) * (part || 1)); return [Math.min(...all), Math.max(...all)]; };
  // the nearest "selected" star is clearly darker than the farthest "tests ready" one; "written" against "passing" as far as the green allows
  assert.ok(span("dim")[1] * 1.5 <= span("ready")[0], "selected " + span("dim") + " against tests ready " + span("ready"));
  assert.ok(span("wrote")[1] * 1.2 <= span("pass")[0], "written " + span("wrote") + " against passing " + span("pass"));
  // and so are their lines and their small stars
  for (const [low, high] of [["dim", "ready"], ["wrote", "pass"]]) {
    for (const part of ["la", "sa"]) assert.ok(span(low, true, L[low][part])[1] < span(high, true, L[high][part])[0], part + " of " + low + " " + span(low, true, L[low][part]) + " against " + high + " " + span(high, true, L[high][part]));
  }
  // every state's look shows a little of the distance, never more than a quarter of its light; the white cloud, with no state to tell, all of it
  for (const name of ["dim", "ready", "wrote", "pass", "fail"]) assert.ok(span(name)[1] > span(name)[0] && span(name)[1] <= 1.25 * span(name)[0], name + " " + span(name));
  assert.ok(span("cloud")[1] >= 1.9 * span("cloud")[0], "the cloud reads as deep: " + span("cloud"));
  // a capability is the brightest thing of its own tuft at every distance
  for (const name of ["cloud", "dim", "ready", "wrote", "pass", "fail"]) {
    for (const near of steps) assert.ok(L[name].sa * sky.shine(name, near, true) * 1.2 <= .75 * sky.shine(name, near), name + " at " + near);
  }
  assert.equal(sky.shine("nonsense", .5), sky.shine("dim", .5));
  // The view draws it so. Capabilities with no public names: every sprite is a capability's, the widest at a place its glow.
  const bare = {capabilities: plan(4, 6, 0).capabilities.map(item => Object.assign({}, item, {interface: []}))}, t = sky.tree(bare);
  const glows = state => {
    const canvas = inkCanvas(1440, 900), view = sky.mount(canvas, {seed: "s", names: false}), widest = new Map();
    view.set({tree: t, states: new Map(t.nodes.map(node => [node.id, {state}]))});
    const out = [];
    for (const turn of [0, 20, 40, 60]) {
      canvas.inks.length = 0; widest.clear();
      view.frame(turn);
      for (const [, alpha, , x, y, size] of canvas.inks) {
        const key = Math.round((x + size / 2) * 4) + ":" + Math.round((y + size / 2) * 4);
        if (!widest.has(key) || widest.get(key)[0] < size) widest.set(key, [size, alpha]);
      }
      assert.equal(widest.size, t.nodes.length);
      for (const [, alpha] of widest.values()) out.push(alpha);
    }
    view.destroy();
    return [Math.min(...out), Math.max(...out)];
  };
  const drawn = {dim: glows("dim"), ready: glows("ready"), wrote: glows("wrote"), pass: glows("pass")};
  assert.ok(drawn.dim[1] * 1.5 <= drawn.ready[0] && drawn.wrote[1] * 1.2 <= drawn.pass[0], JSON.stringify(drawn));
  assert.ok(drawn.dim[1] > drawn.dim[0] * 1.1, "depth still shows a little: " + drawn.dim);
});

test("a name is cut after a whole word, in two lengths", () => {
  const b = sky.brief;
  assert.equal(b("Core library foundations", 30), "Core library foundations");
  assert.equal(b("Models: backbones, proposal generators, ROI heads", 30), "Models: backbones, proposal…");
  assert.equal(b("Models: backbones, proposal generators, ROI heads", 46), "Models: backbones, proposal generators, ROI…");
  assert.equal(b("Compiled C++/CUDA operators (detectron2._C)", 30), "Compiled C++/CUDA operators…", "no bracket left open at the cut");
  assert.equal(b("Compiled C++/CUDA operators (detectron2._C)", 46), "Compiled C++/CUDA operators (detectron2._C)");
  assert.equal(b("Data structures (Boxes, RotatedBoxes, Instances)", 30), "Data structures (Boxes…", "no comma either");
  // a name of one piece is cut at its own joints, and one long word where it must be
  assert.equal(b("interplanetary_file_transfer_protocol_adapter_with_exponential_backoff_3", 30), "interplanetary_file_transfer…");
  assert.equal(b("detectron2.modeling.roi_heads.fast_rcnn_output_layers", 30), "detectron2.modeling.roi_heads…");
  assert.equal(b("Supercalifragilisticexpialidociousandthensome", 30), "Supercalifragilisticexpialido…");
  // a CJK character takes two columns
  assert.equal(b("很长的中文能力名称，写成了一整句话，还没有写完，还要继续写下去", 30), "很长的中文能力名称，写成了一…");
  assert.equal(b("中文名称", 30), "中文名称");
  for (const odd of [undefined, null, 7, {}, ""]) assert.equal(b(odd, 30), "");
  // whatever the name: never wider than asked, the name's own beginning, ended with the mark when cut, and cut at a space where the name has one there
  const labels = [];
  for (const source of Object.values(SHAPES)) for (const item of Array.isArray(source) ? source : source.capabilities || []) if (item && typeof item.label === "string") labels.push(item.label);
  for (const item of wordyPlan(4, 6).capabilities) labels.push(item.label);
  const columns = text => Array.from(text).reduce((sum, ch) => sum + (/[\u2E80-\uA4CF\uAC00-\uD7AF\uF900-\uFAFF\uFF00-\uFF60]/.test(ch) ? 2 : 1), 0);
  assert.ok(labels.length > 400);
  for (const label of labels) for (const limit of [30, 46]) {
    const cut = b(label, limit);
    assert.ok(columns(cut) <= limit, cut);
    if (cut === label) { assert.ok(columns(label) <= limit); continue; }
    assert.ok(cut.endsWith("…") && label.startsWith(cut.slice(0, -1)) && cut.length > 1, label + " -> " + cut);
    const kept = cut.slice(0, -1), rest = label.slice(kept.length), second = label.slice(Math.ceil(limit / 2), limit - 1);
    if (/^[\x20-\x7e]+$/.test(label) && /\s/.test(second)) assert.ok(/^[\s,;:(\[{]/.test(rest) && !/[\s,;:(\[{]$/.test(kept), label + " -> " + cut);
  }
});

test("names in space: the long form where it fits, groups before leaves and the heavy first, more of them on a wide stage", () => {
  // six packages of one to six capabilities, 28 stars: the names are sentences of 50 to 60 letters
  const source = wordyPlan(6, [1, 2, 3, 4, 5, 6]), t = sky.tree(source), label = id => t.byId[id].label;
  const forms = new Map(t.nodes.map(node => [node.id, [label(node.id), sky.brief(label(node.id), 46), sky.brief(label(node.id), 30), sky.brief(label(node.id), 20)]]));
  const idOf = text => t.nodes.find(node => forms.get(node.id).includes(text)).id;
  const canvas = fakeCanvas(1440, 900), view = sky.mount(canvas, {seed: "s", pad: {top: 90, right: 28, bottom: 140, left: 28}});
  view.set({tree: t});
  let long = 0, short = 0, most = 0;
  for (let turn = 0; turn < 12; turn++) {
    canvas.calls.length = 0;
    view.frame(turn * 7.5);
    const names = canvas.calls.filter(call => call[0] === "fillText"), ids = names.map(call => idOf(call[1]));
    assert.equal(new Set(ids).size, ids.length, "no name twice");
    most = Math.max(most, names.length);
    assert.ok(names.length <= 20, "turn " + turn + ": " + names.length);
    // the root's first, then the packages by their weight, then the leaves
    assert.equal(ids[0], "root");
    const groups = ids.filter(id => /^g\d$/.test(id));
    assert.ok(groups.includes("g5"), "turn " + turn + ": the heaviest package is named: " + groups);
    assert.ok(groups.length >= 5, "turn " + turn + ": the packages are named: " + groups);
    assert.deepEqual(groups, groups.slice().sort().reverse(), "the heavy before the light");
    assert.deepEqual(ids.slice(1, 1 + groups.length), groups, "turn " + turn + ": every package before any leaf");
    for (const [, text, x, y] of names) {
      const id = idOf(text), mine = forms.get(id);
      // a package's last resort is a tight form; a leaf has none
      if (text === mine[1]) long++; else if (text === mine[2]) short++; else assert.ok(text === mine[3] && /^g\d$/.test(id), text);
      assert.ok(x >= 0 && x + text.length * 6.5 <= 1440 && y > 0 && y < 900, text + " at " + x + ", " + y);
    }
    // none over another, and a readable gap between two that stand one above the other
    const boxes = names.map(([, text, x, y]) => ({x, y: y - 7.5, w: text.length * 6.5, h: 15, text}));
    for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      if (a.x < b.x + b.w + 4 && b.x < a.x + a.w + 4) assert.ok(Math.abs(a.y - b.y) >= 15 + 4 - .01, "turn " + turn + ": " + a.text + " | " + b.text + ": " + Math.abs(a.y - b.y));
    }
  }
  assert.ok(most > 14, "a tree of 28 stars on a wide stage carries more than fourteen names: " + most);
  assert.ok(long > 12 && short > 0, "the long form where it fits (" + long + "), the short one where it does not (" + short + ")");
  view.destroy();
  // a phone: the short form only, and a handful
  const small = fakeCanvas(400, 860), phone = sky.mount(small, {seed: "s"});
  phone.set({tree: t});
  small.calls.length = 0;
  phone.frame(0);
  const few = small.calls.filter(call => call[0] === "fillText");
  assert.ok(few.length >= 2 && few.length <= 5, "a phone: " + few.length);
  for (const [, text] of few) assert.ok(text.length <= 30 && forms.get(idOf(text)).slice(2).includes(text), text);
  phone.destroy();
});

test("names in a turning sky: none jumps, none changes its form in place, no two are read one upon the other", () => {
  const source = wordyPlan(5, [3, 4, 5, 6, 6]), t = sky.tree(source);
  const canvas = inkCanvas(1440, 900, true), view = sky.mount(canvas, {seed: "s", pad: {top: 90, right: 28, bottom: 140, left: 28}});
  const keyOf = text => text.split(" ").slice(0, 2).join(" ");       // "Part 3.2", "Package 4:", "wordy": one for each capability
  view.set({tree: t});
  let last = new Map(), closest = Infinity, seen = 0, came = 0, held = 0;
  for (let frame = 0; frame < 1500; frame++) {            // 24 seconds: more than a quarter of a turn
    canvas.inks.length = 0;
    canvas.run(1);
    const names = canvas.inks.filter(ink => ink[0] === "fillText").map(([, alpha, text, x, y]) => ({alpha, text, x, y, key: keyOf(text)})), now = new Map();
    for (const name of names) if (!now.has(name.key) || now.get(name.key).alpha < name.alpha) now.set(name.key, name);
    seen = Math.max(seen, names.filter(name => name.alpha > .6).length);
    for (const [key, name] of now) {
      const before = last.get(key);
      if (!before) { if (frame > 0) came++; continue; }
      if (Math.min(before.alpha, name.alpha) < .5) continue;
      held++;
      // a name that is read in two frames running stands where it stood, in the form it had
      assert.ok(Math.hypot(name.x - before.x, name.y - before.y) < 6, "frame " + frame + ": " + key + " jumps " + Math.hypot(name.x - before.x, name.y - before.y));
      assert.equal(name.text, before.text, "frame " + frame + ": a change of form in place");
    }
    // two names that can both be read, one above the other, keep a line between them (a name is 15 px tall with its room)
    for (let i = 0; i < names.length; i++) for (let j = i + 1; j < names.length; j++) {
      const a = names[i], b = names[j];
      if (a.key === b.key || a.alpha < .12 || b.alpha < .12) continue;
      if (a.x < b.x + b.text.length * 6.5 + 2 && b.x < a.x + a.text.length * 6.5 + 2) {
        closest = Math.min(closest, Math.abs(a.y - b.y));
        assert.ok(Math.abs(a.y - b.y) >= 16, "frame " + frame + ": " + a.text + " (" + a.alpha.toFixed(2) + ") | " + b.text + " (" + b.alpha.toFixed(2) + "): " + Math.abs(a.y - b.y).toFixed(1) + " px");
      }
    }
    last = now;
  }
  assert.ok(seen > 14 && held > 10000, "names are written all along: " + seen + " at most, " + held + " kept from one frame to the next");
  assert.ok(came < 60, "and they are not forever coming and going: " + came + " came in");
  view.destroy();
});

test("celebrate runs once, only when every kept capability passes", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"});
  const all = new Map(t.nodes.map(node => [node.id, {state: "pass"}]));
  view.set({tree: t}).frame(0);
  assert.equal(view.celebrate(), false, "not for the white cloud");
  const most = new Map(all); most.set("g1.l1", {state: "wrote"});
  view.set({states: most}).frame(0);
  assert.equal(view.celebrate(), false);
  const kept = new Map(all); kept.set("g1.l1", {state: "out"});
  view.set({states: kept}).frame(0);
  assert.equal(view.celebrate(0), true, "what is out of scope does not count");
  view.set({states: all, keep: null}).frame(0);
  assert.equal(view.celebrate(0), true);
  assert.equal(view.state().celebrating, true);
  canvas.calls.length = 0; view.frame(0);
  const quiet = count(canvas, "drawImage");
  canvas.calls.length = 0; view.frame(1.2);
  assert.ok(count(canvas, "drawImage") > quiet, "the wave is light on top of the scene");
  view.frame(9);
  assert.equal(view.state().celebrating, false, "and it ends");
  view.set({mode: "2d"}).frame(9);
  assert.equal(view.celebrate(), false, "not in the flat tree");
  view.destroy();
});

test("hover and choose follow the pointer; a drag turns the sky and chooses nothing", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), heard = [];
  view.on("hover", detail => heard.push(["hover", detail])).on("choose", detail => heard.push(["choose", detail]));
  view.set({tree: t}).frame(1);
  const at = view.places()["g1.l2"];
  canvas.fire("pointermove", at.x + 2, at.y - 1);
  assert.equal(heard.length, 1);
  assert.equal(heard[0][0], "hover");
  assert.equal(heard[0][1].id, "g1.l2");
  assert.ok(Math.abs(heard[0][1].x - at.x) < .01 && Math.abs(heard[0][1].y - at.y) < .01, "told where the capability is, not the pointer");
  assert.equal(view.state().hovered, "g1.l2");
  assert.equal(canvas.style.cursor, "pointer");
  canvas.fire("pointermove", at.x + 1, at.y);
  assert.equal(heard.length, 1, "said once while the pointer stays on it");
  canvas.fire("pointerdown", at.x, at.y); canvas.fire("pointerup", at.x, at.y);
  assert.deepEqual(heard[1][0], "choose");
  assert.equal(heard[1][1].id, "g1.l2");
  canvas.fire("pointermove", 4, 4);
  assert.deepEqual(heard[2], ["hover", {id: null}]);
  canvas.fire("pointerdown", 4, 4); canvas.fire("pointerup", 4, 4);
  assert.deepEqual(heard[3], ["choose", {id: null}], "a click on nothing says so, to close a pinned card");
  const before = flat(view.places());
  canvas.fire("pointerdown", 600, 350); canvas.fire("pointermove", 700, 350); canvas.fire("pointerup", 700, 350);
  assert.notDeepEqual(flat(view.places()), before, "the drag turned the sky");
  assert.equal(heard.filter(one => one[0] === "choose").length, 2, "and chose nothing");
  // a finger: the tap pins the capability, leaving the canvas does not let go of it, a tap elsewhere does
  const now = view.places()["g0.l1"];
  canvas.fire("pointerdown", now.x, now.y, {pointerType: "touch"}); canvas.fire("pointerup", now.x, now.y, {pointerType: "touch"}); canvas.fire("pointerleave", 0, 0);
  assert.equal(view.state().hovered, "g0.l1");
  canvas.fire("pointerdown", 5, 5, {pointerType: "touch"}); canvas.fire("pointerup", 5, 5, {pointerType: "touch"});
  assert.equal(view.state().hovered, null);
  view.focus("g2"); assert.equal(view.state().hovered, "g2");
  view.focus(null); assert.equal(view.state().hovered, null);
  const said = heard.length;
  view.destroy();
  assert.deepEqual(Object.keys(canvas.listeners), [], "nothing is left listening");
  canvas.fire("pointermove", at.x, at.y);
  assert.equal(heard.length, said);
});

test("emphasize: the capabilities the page points at stay, every other one goes faint and takes no pointer", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), heard = [];
  view.on("hover", detail => heard.push(detail.id));
  view.set({tree: t, states: new Map(t.nodes.map(node => [node.id, {state: "ready"}]))}).frame(1);
  const ids = Object.keys(view.places());
  assert.ok(ids.every(id => view.places()[id].shown) && view.state().emphasized === 0);
  // A set, a list: the same. The others are not shown: no name, no pointer.
  for (const given of [new Set(["g1.l2", "g1"]), ["g1.l2", "g1"]]) {
    assert.equal(view.emphasize(given), view);
    view.frame(1);
    assert.deepEqual(ids.filter(id => view.places()[id].shown).sort(), ["g1", "g1.l2"]);
    assert.equal(view.state().emphasized, 2);
  }
  const faint = ids.find(id => !view.places()[id].shown), at = view.places()[faint], lit = view.places()["g1.l2"];
  canvas.fire("pointermove", at.x, at.y);
  assert.ok(!heard.includes(faint), "a faint capability is not picked");
  canvas.fire("pointermove", lit.x, lit.y);
  assert.equal(heard[heard.length - 1], "g1.l2");
  // Pointing elsewhere lets go of a capability in hand that is no longer pointed at.
  view.emphasize(["g1"]);
  assert.equal(view.state().hovered, null);
  // Nothing of the layout or the looks changes; null, and an empty set, point at nothing.
  assert.deepEqual([lit.x, lit.y, view.places()["g1.l2"].look], [view.places()["g1.l2"].x, view.places()["g1.l2"].y, "ready"]);
  for (const none of [null, [], new Set()]) {
    view.emphasize(["g1"]).emphasize(none).frame(1);
    assert.ok(ids.every(id => view.places()[id].shown) && view.state().emphasized === 0);
  }
});

test("turning(false): the sky comes to rest and stays so; a drag still turns it; turning(true) lets it turn again", () => {
  const canvas = liveCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), t = small();
  view.set({tree: t});
  canvas.run(60);
  const before = view.places();
  canvas.run(120);
  assert.ok(apart(before, view.places()) > 3, "it turns");
  assert.deepEqual([view.turning(), view.state().turning], [true, true]);
  assert.equal(view.turning(false), view);
  canvas.run(240);                                   // it comes to rest
  const rest = view.places();
  canvas.run(300);
  assert.ok(apart(rest, view.places()) < .05, "it stands still: " + apart(rest, view.places()));
  assert.deepEqual([view.turning(), view.state().turning, view.state().running], [false, false, true]);
  // a change of scene goes on as ever, and the sky still stands after it
  view.set({states: new Map(t.nodes.map(node => [node.id, {state: "pass"}]))});
  canvas.run(200);
  assert.equal(view.places()["g1.l2"].look, "pass");
  assert.ok(apart(rest, view.places()) < .05);
  // turning(true): it turns again
  view.turning(true);
  canvas.run(300);
  assert.ok(apart(rest, view.places()) > 3, "it turns again");
  view.destroy();
});

test("a capability that is written is clearly darker than one that passes: a darker green, and less light", () => {
  const L = sky.LOOKS, rgb = name => sky.LIGHT[name].split(",").map(Number), lum = ([r, g, b]) => (.2126 * r + .7152 * g + .0722 * b) / 255;
  assert.deepEqual([L.wrote.spot, L.wrote.line, L.wrote.sat], ["moss", "moss", "moss"]);
  assert.ok(lum(rgb("moss")) <= .65 * lum(rgb("green")), "the ink itself is darker: " + lum(rgb("moss")) + " against " + lum(rgb("green")));
  // by light and ink together, the brightest written star gives less than half of the darkest passing one
  const steps = Array.from({length: 21}, (_, i) => i / 20);
  const most = Math.max(...steps.map(near => sky.shine("wrote", near))) * lum(rgb("moss")), least = Math.min(...steps.map(near => sky.shine("pass", near))) * lum(rgb("green"));
  assert.ok(most <= .5 * least, most + " against " + least);
  // and it is still brighter than nothing: a written capability is seen
  assert.ok(Math.min(...steps.map(near => sky.shine("wrote", near))) >= .45);
});

test("a tree that changes: what left fades away, what is new appears, what stays keeps its record", () => {
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"});
  view.set({tree: sky.tree(plan(3, 4, 5))}).frame(0);
  view.set({tree: sky.tree(plan(2, 5, 5)), instant: false}).frame(.5);
  assert.equal(view.state().capabilities, 13, "what left is not counted while it fades");
  view.frame(6);
  assert.deepEqual(Object.keys(view.places()).sort(), sky.tree(plan(2, 5, 5)).nodes.map(node => node.id).sort());
  assert.ok(Object.values(view.places()).every(p => p.shown));
  // the same tree read again from the same answer changes nothing
  const before = flat(view.places());
  view.set({tree: sky.tree(plan(2, 5, 5)), instant: false});
  assert.equal(view.state().moving, false);
  view.frame(6);
  assert.deepEqual(flat(view.places()), before);
  view.destroy();
});

test("the view works with any layout of the same shape", () => {
  const t = small(), canvas = fakeCanvas(900, 600);
  const ring = (tree, options) => {
    const ids = tree.nodes.map(node => node.id).filter(id => !options.keep || options.keep.has(id)), pos = {};
    ids.forEach((id, i) => { pos[id] = [Math.cos(i) * 40, 0, Math.sin(i) * 40]; });
    return {pos, sats: {}, extent: 40};
  };
  const rows = tree => ({pos: Object.fromEntries(tree.nodes.map((node, i) => [node.id, [30, 20 + 20 * i]])), size: [100, 20 * tree.nodes.length + 40], links: []});
  const view = sky.mount(canvas, {layout3d: ring, layout2d: rows, pad: 0});
  view.set({tree: t}).frame(0);
  const places = view.places();
  assert.ok(Object.values(places).every(p => p.shown && p.x > 0 && p.x < 900 && p.y > 0 && p.y < 600), "fitted to the stage whatever its extent");
  assert.equal(view.state().stars, 0);
  view.set({mode: "2d"}).frame(0);
  assert.deepEqual([view.places().g0.x, view.places().g0.y], [30, 40]);
  view.set({mode: "3d", keep: new Set(["root", "g1"])}).frame(0);
  assert.equal(view.state().kept, 2);
  view.destroy();
});

// A canvas in a window that hands out animation frames one at a time, so a test can run the loop by hand.
function liveCanvas(width, height, calm) {
  const frames = [], heard = {}, canvas = fakeCanvas(width, height);
  canvas.ownerDocument = {createElement: () => fakeCanvas(64, 64), hidden: false, addEventListener(type, fn) { heard[type] = fn; }, removeEventListener(type) { delete heard[type]; },
    defaultView: {devicePixelRatio: 1, requestAnimationFrame(fn) { frames.push(fn); return frames.length; }, cancelAnimationFrame() { frames.length = 0; },
      matchMedia: () => ({matches: !!calm})}};
  let clock = 1000;
  canvas.waiting = () => frames.length;
  canvas.run = (times = 1) => { for (let n = 0; n < times && frames.length; n++) { clock += 16; frames.shift()(clock); } };
  canvas.page = (hidden) => { canvas.ownerDocument.hidden = hidden; if (heard.visibilitychange) heard.visibilitychange(); };
  return canvas;
}

test("the loop: it turns, stops turning under the pointer, rests while the page is hidden", () => {
  const canvas = liveCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), t = small();
  assert.equal(canvas.waiting(), 0, "nothing is drawn before there is a scene");
  view.set({tree: t});
  assert.equal(view.state().running, true);
  assert.equal(canvas.waiting(), 1);
  canvas.run(1);
  assert.ok(count(canvas, "drawImage") > t.nodes.length);
  assert.equal(canvas.waiting(), 1, "one frame asks for the next");
  const first = view.places();
  canvas.run(120);
  const turned = view.places();
  assert.ok(apart(first, turned) > 3, "the sky turns: " + apart(first, turned));
  const strayed = Math.hypot(first.root.x - turned.root.x, first.root.y - turned.root.y);
  assert.ok(strayed < apart(first, turned) * .5 && strayed < 1200 * .12, "about an upright axis near the root: the root strays " + strayed);
  // a move made while the loop runs takes its time
  view.set({keep: new Set(["root", "g0", "g0.l0"])});
  assert.equal(view.state().moving, true);
  canvas.run(150);
  assert.equal(view.state().moving, false);
  assert.equal(view.state().kept, 3);
  view.set({keep: null}); canvas.run(150);
  // under the pointer the sky comes to rest, and goes on when the pointer leaves
  const at = view.places()["g1.l2"];
  canvas.fire("pointermove", at.x, at.y);
  assert.equal(view.state().hovered, "g1.l2");
  canvas.run(240);
  const held = view.places();
  canvas.run(60);
  assert.ok(apart(held, view.places()) < .05, "it stands still while a capability is in hand");
  assert.equal(view.state().hovered, "g1.l2");
  canvas.fire("pointerleave", 0, 0);
  canvas.run(240);
  assert.ok(apart(held, view.places()) > 3);
  // a hidden page draws nothing and asks for no frame; it goes on when it is seen again
  canvas.page(true);
  canvas.calls.length = 0;
  canvas.run(3);
  assert.deepEqual([canvas.calls.length, canvas.waiting()], [0, 0]);
  view.set({states: new Map([["g0", {state: "pass"}]])});
  assert.equal(canvas.waiting(), 0);
  canvas.page(false);
  assert.equal(canvas.waiting(), 1);
  canvas.run(2);
  assert.ok(canvas.calls.length > 0);
  // frame() stops the loop, play() starts it again, destroy() ends it
  view.frame(3);
  assert.deepEqual([view.state().running, canvas.waiting()], [false, 0]);
  view.play();
  assert.deepEqual([view.state().running, canvas.waiting()], [true, 1]);
  view.destroy();
  assert.equal(canvas.waiting(), 0);
  view.play(); view.set({tree: t});
  assert.equal(canvas.waiting(), 0);
});

test("a visitor who asked for less motion gets one frame for each change and no turning", () => {
  const canvas = liveCanvas(1200, 700, true), view = sky.mount(canvas, {seed: "s"}), t = small();
  view.set({tree: t});
  canvas.run(1);
  assert.equal(canvas.waiting(), 0, "one frame, then rest");
  const places = view.places();
  view.set({states: new Map(t.nodes.map(node => [node.id, {state: "ready", live: {job: "main"}}]))});
  assert.equal(canvas.waiting(), 1);
  canvas.run(5);
  assert.equal(canvas.waiting(), 0);
  assert.ok(apart(places, view.places()) < .01);
  view.set({keep: new Set(["root", "g1", "g1.l0"])});
  canvas.run(1);
  assert.deepEqual([view.state().moving, view.state().kept, canvas.waiting()], [false, 3, 0], "a new scene is shown at once");
  // the pointer may still turn it
  const before = view.places();
  canvas.fire("pointerdown", 600, 350); canvas.fire("pointermove", 760, 350); canvas.run(2); canvas.fire("pointerup", 760, 350); canvas.run(2);
  assert.ok(apart(before, view.places()) > 3);
  assert.equal(canvas.waiting(), 0);
  view.destroy();
});

// The wheel at a place of the canvas; tells how many times the event's default was prevented.
function wheelAt(canvas, x, y, deltaY, more) {
  let stopped = 0;
  canvas.fire("wheel", x, y, Object.assign({deltaY, deltaMode: 0, preventDefault() { stopped++; }}, more));
  return stopped;
}

test("zoom in space: the wheel about the pointer, zoom(k) about the stage's middle, from the fitted scene to five times", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0}), told = [];
  view.on("view", detail => told.push(detail));
  view.set({tree: t}).frame(1);
  const fitted = view.places();
  assert.deepEqual([view.zoom(), view.state().zoom, view.state().framed, told.length], [1, 1, null, 0]);
  // toward the visitor: what is under the pointer stays there, everything else moves away from it by the zoom
  const at = fitted["g1.l2"];
  assert.equal(wheelAt(canvas, at.x, at.y, -200), 1, "the page below is not scrolled by a wheel that zoomed");
  view.frame(1);
  const k = view.zoom(), near = view.places();
  assert.ok(Math.abs(k - Math.exp(.32)) < 1e-9, "two notches of a wheel: " + k);
  for (const id of Object.keys(fitted)) {
    assert.ok(Math.abs(near[id].x - at.x - k * (fitted[id].x - at.x)) < .05 && Math.abs(near[id].y - at.y - k * (fitted[id].y - at.y)) < .05, id);
    assert.ok(near[id].r > fitted[id].r && near[id].r < fitted[id].r * k, "a star grows, by less than the distances do");
  }
  assert.deepEqual(told, [{zoom: k, framed: null}]);
  assert.equal(view.state().zoom, k);
  // in as far as it goes, and no farther
  for (let times = 0; view.zoom() < 5 && times < 40; times++) wheelAt(canvas, 900, 200, -240);
  assert.equal(view.zoom(), 5);
  const said = told.length;
  assert.equal(wheelAt(canvas, 900, 200, -240), 1, "a wheel that asks for more than there is does not scroll the page either");
  assert.deepEqual([view.zoom(), told.length], [5, said], "nothing changed, nothing is told");
  view.frame(1);
  assert.ok(Object.values(view.places()).some(place => place.shown && !place.inside), "a magnified view leaves some of the picture off the canvas");
  // out again: at 1 it is the fitted scene, wherever the pointer was
  for (let times = 0; view.zoom() > 1 && times < 40; times++) wheelAt(canvas, 300, 600, 240);
  view.frame(1);
  assert.equal(view.zoom(), 1);
  assert.ok(apart(view.places(), fitted) < .01);
  assert.deepEqual(told[told.length - 1], {zoom: 1, framed: null});
  assert.equal(wheelAt(canvas, 300, 600, 240), 0, "at the fitted scene a wheel outward is the page's");
  // a trackpad's pinch (a wheel with the control key) is faster for its small steps
  wheelAt(canvas, 600, 350, -10, {ctrlKey: true});
  assert.ok(Math.abs(view.zoom() - Math.exp(.1)) < 1e-9);
  // zoom(k): about the stage's middle, kept within the same bounds; what is no number changes nothing
  const before = told.length;
  assert.equal(view.zoom(2.5), 2.5);
  view.frame(1);
  for (const id of Object.keys(fitted)) assert.ok(Math.abs(view.places()[id].x - 600 - 2.5 * (fitted[id].x - 600)) < .05 && Math.abs(view.places()[id].y - 350 - 2.5 * (fitted[id].y - 350)) < .05, id);
  assert.equal(view.zoom(99), 5);
  for (const odd of [NaN, Infinity, "3", null, {}]) assert.equal(view.zoom(odd), 5);
  assert.equal(view.zoom(.2), 1);
  view.frame(1);
  assert.ok(apart(view.places(), fitted) < .01, "zoom(1) is the fitted scene");
  assert.deepEqual(told.slice(before).map(detail => detail.zoom), [2.5, 5, 1], "the page is told once for each change");
  // the same tree read again, and new states, keep the zoom; another tree drops it
  view.zoom(3);
  view.set({tree: small(), states: new Map(t.nodes.map(node => [node.id, {state: "ready"}]))}).frame(1);
  assert.equal(view.zoom(), 3);
  view.set({tree: sky.tree(plan(2, 5, 5))}).frame(1);
  assert.deepEqual([view.zoom(), told[told.length - 1]], [1, {zoom: 1, framed: null}]);
  const other = sky.mount(fakeCanvas(1200, 700), {seed: "s", spin: 0});
  other.set({tree: sky.tree(plan(2, 5, 5)), states: new Map(t.nodes.map(node => [node.id, {state: "ready"}]))}).frame(1);
  assert.ok(apart(view.places(), other.places()) < .01, "and the new tree is shown as fitted");
  // so does the flat tree, which has its scroll and no zoom
  view.zoom(3);
  view.set({mode: "2d"}).frame(1);
  assert.deepEqual([view.zoom(), view.zoom(4), wheelAt(canvas, 600, 350, -200), view.zoom()], [1, 1, 0, 1]);
  other.set({mode: "2d"}).frame(1);
  assert.ok(apart(view.places(), other.places()) < .01);
  view.set({mode: "3d"}).frame(1);
  assert.equal(view.zoom(), 1);
  view.destroy(); other.destroy();
});

test("a move of the view takes its time while the loop runs, and the page is told once, not for each frame", () => {
  const canvas = liveCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0}), t = small(), told = [];
  view.on("view", detail => told.push(detail));
  view.set({tree: t}); canvas.run(3);
  const fitted = view.places(), spread = places => Math.hypot(places["g0.l0"].x - places["g2.l3"].x, places["g0.l0"].y - places["g2.l3"].y);
  view.zoom(3);
  assert.equal(view.zoom(), 3, "zoom() tells where the view is going");
  canvas.run(12);
  const part = spread(view.places()) / spread(fitted);
  assert.ok(part > 1.05 && part < 2.9, "a fifth of a second on, it is on its way: " + part);
  canvas.run(60);
  assert.ok(Math.abs(spread(view.places()) / spread(fitted) - 3) < .001);
  assert.equal(told.length, 1);
  // a step of the wheel is quick but no jump
  const at = view.places()["g1.l2"];
  wheelAt(canvas, at.x, at.y, -100);
  canvas.run(3);
  const step = spread(view.places()) / spread(fitted);
  assert.ok(step > 3.001 && step < 3 * Math.exp(.16) - .001, "on its way: " + step);
  canvas.run(30);
  assert.ok(Math.abs(spread(view.places()) / spread(fitted) - 3 * Math.exp(.16)) < .001);
  assert.ok(Math.hypot(view.places()["g1.l2"].x - at.x, view.places()["g1.l2"].y - at.y) < .05, "and ends with the pointer's capability under the pointer");
  // framing and letting go are moves too
  view.frameOn("g1"); canvas.run(8);
  const held = view.zoom(), way = view.places().g1;
  canvas.run(80);
  const there = view.places().g1;
  assert.ok(Math.hypot(way.x - there.x, way.y - there.y) > 1, "the subtree travels to the middle");
  view.frameOn(null); canvas.run(8);
  assert.ok(apart(view.places(), fitted) > 1);
  canvas.run(80);
  assert.ok(apart(view.places(), fitted) < .01);
  assert.deepEqual(told.map(detail => [detail.zoom, detail.framed]), [[3, null], [3 * Math.exp(.16), null], [held, "g1"], [1, null]]);
  view.destroy();
  // a visitor who asked for less motion is there at once
  const calm = liveCanvas(1200, 700, true), still = sky.mount(calm, {seed: "s"});
  still.set({tree: t}); calm.run(1);
  const first = still.places();
  still.zoom(2); calm.run(1);
  assert.ok(Math.abs(spread(still.places()) / spread(first) - 2) < .001);
  assert.equal(calm.waiting(), 0, "one frame, then rest");
  still.destroy();
});

test("two fingers pinch the view in space: it goes with them and nothing is chosen", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0}), chosen = [], told = [];
  view.on("choose", detail => chosen.push(detail)).on("view", detail => told.push(detail.zoom));
  view.set({tree: t}).frame(1);
  const fitted = view.places(), finger = (type, id, x, y) => canvas.fire(type, x, y, {pointerType: "touch", pointerId: id});
  finger("pointerdown", 1, 500, 350); finger("pointerdown", 2, 700, 350);
  finger("pointermove", 2, 800, 350);            // from 200 px apart to 300; their middle is now at 650
  view.frame(1);
  assert.ok(Math.abs(view.zoom() - 1.5) < 1e-9);
  const wide = view.places();
  for (const id of Object.keys(fitted)) assert.ok(Math.abs(wide[id].x - 650 - 1.5 * (fitted[id].x - 650)) < .05 && Math.abs(wide[id].y - 350 - 1.5 * (fitted[id].y - 350)) < .05, "about the fingers' middle: " + id);
  finger("pointermove", 1, 540, 370); finger("pointermove", 2, 840, 370);      // both travel 40 px right and 20 down
  view.frame(1);
  assert.ok(Math.abs(view.zoom() - 1.5) < 1e-9);
  for (const id of Object.keys(fitted)) assert.ok(Math.abs(view.places()[id].x - wide[id].x - 40) < .05 && Math.abs(view.places()[id].y - wide[id].y - 20) < .05, "the picture travels with them: " + id);
  const turned = flat(view.places());
  finger("pointerup", 1, 540, 370);
  finger("pointermove", 2, 300, 300);             // the finger left over does nothing more: it neither turns the sky nor zooms
  finger("pointerup", 2, 300, 300);
  view.frame(1);
  assert.deepEqual(flat(view.places()), turned);
  assert.deepEqual([chosen.length, view.state().hovered, told.length >= 1 && told[told.length - 1]], [0, null, view.zoom()]);
  // one finger still turns the sky; pinched together again it is the fitted scene
  finger("pointerdown", 3, 600, 350); finger("pointermove", 3, 700, 350); finger("pointerup", 3, 700, 350);
  view.frame(1);
  assert.notDeepEqual(flat(view.places()), turned);
  finger("pointerdown", 1, 400, 350); finger("pointerdown", 2, 800, 350); finger("pointermove", 2, 500, 350); finger("pointerup", 2, 500, 350); finger("pointerup", 1, 400, 350);
  assert.equal(view.zoom(), 1);
  // in the flat tree two fingers zoom nothing
  view.set({mode: "2d"}).frame(1);
  finger("pointerdown", 1, 500, 350); finger("pointerdown", 2, 700, 350); finger("pointermove", 2, 900, 350); finger("pointerup", 2, 900, 350); finger("pointerup", 1, 500, 350);
  assert.equal(view.zoom(), 1);
  view.destroy();
});

test("frameOn holds a subtree at the stage's middle as the sky turns, sized once for the whole turn; a leaf with its parent's round it", () => {
  const t = sky.tree(plan(5, 6, 3)), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s"}), told = [];
  view.on("view", detail => told.push(detail.framed));
  view.set({tree: t}).frame(0);
  const fitted = view.places(), members = ["g2"].concat(t.byId.g2.children), turn = 2 * Math.PI / .07;
  assert.equal(view.frameOn("g2"), view);
  const zoom = view.zoom();
  assert.ok(zoom > 1.3 && zoom < 5, "a fifth of the tree is magnified: " + zoom);
  assert.deepEqual([view.state().framed, view.state().zoom, told], ["g2", zoom, ["g2"]]);
  let widest = 0, tallest = 0;
  for (let n = 0; n < 24; n++) {
    view.frame(n * turn / 24);
    const places = view.places(), xs = members.map(id => places[id].x), ys = members.map(id => places[id].y);
    const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    assert.ok(box[0] >= 28 && box[1] >= 28 && box[2] <= 1172 && box[3] <= 672, "the whole subtree is on the stage at every turn: " + box.map(Math.round));
    assert.ok(Math.abs((box[0] + box[2]) / 2 - 600) < 80 && Math.abs((box[1] + box[3]) / 2 - 350) < 80, "about the stage's middle: " + box.map(Math.round));
    assert.equal(view.zoom(), zoom, "one size for the whole turn: the view does not pump");
    widest = Math.max(widest, box[2] - box[0]); tallest = Math.max(tallest, box[3] - box[1]);
  }
  assert.ok(widest > .4 * 1144 || tallest > .4 * 644, "and with its small stars it fills the stage where it reaches farthest: " + Math.round(widest) + " x " + Math.round(tallest));
  // the sky turned under it all the while: the rest of the tree went round
  view.frame(0); const here = view.places().g4; view.frame(turn / 3);
  assert.ok(Math.hypot(here.x - view.places().g4.x, here.y - view.places().g4.y) > 40);
  // a leaf: itself at the middle, at the size its parent's subtree is framed
  view.frameOn("g2.l3");
  assert.deepEqual([view.state().framed, view.zoom()], ["g2.l3", zoom]);
  for (let n = 0; n < 24; n += 5) {
    view.frame(n * turn / 24);
    const leaf = view.places()["g2.l3"];
    assert.ok(Math.hypot(leaf.x - 600, leaf.y - 350) < .01, "the leaf stays at the middle");
  }
  // null, an id that is not there, and the root (which holds everything) are the whole scene
  view.frameOn(null).frame(0);
  assert.deepEqual([view.state().framed, view.zoom()], [null, 1]);
  assert.ok(apart(view.places(), fitted) < .01);
  for (const whole of ["nobody", "root", undefined, 7]) {
    view.frameOn("g2"); view.frameOn(whole);
    assert.deepEqual([view.state().framed, view.zoom()], [null, 1], String(whole));
  }
  assert.deepEqual(told, ["g2", "g2.l3", null, "g2", null, "g2", null, "g2", null, "g2", null]);
  // the wheel while a subtree is framed: nearer or farther, still framed; out to the fitted scene lets go of it
  view.frameOn("g2").frame(0);
  wheelAt(canvas, 600, 350, 100);
  assert.deepEqual([view.state().framed, Math.abs(view.zoom() - zoom * Math.exp(-.16)) < 1e-9], ["g2", true]);
  view.frame(turn / 4);
  const kept = members.map(id => view.places()[id]);
  assert.ok(Math.abs((Math.min(...kept.map(p => p.x)) + Math.max(...kept.map(p => p.x))) / 2 - 600) < 80, "and still followed");
  for (let times = 0; view.zoom() > 1 && times < 40; times++) wheelAt(canvas, 600, 350, 240);
  assert.deepEqual([view.state().framed, view.zoom()], [null, 1]);
  // a double click on empty sky, and two taps of a finger there, return to the whole scene; on a capability they do not
  view.frameOn("g2").frame(0);
  const on = view.places().g2;
  assert.equal(view.pick(6, 6), null);
  canvas.fire("dblclick", on.x, on.y);
  assert.equal(view.state().framed, "g2");
  canvas.fire("dblclick", 6, 6);
  assert.deepEqual([view.state().framed, view.zoom()], [null, 1]);
  view.frameOn("g2").frame(0);
  const tap = (x, y) => { canvas.fire("pointerdown", x, y, {pointerType: "touch"}); canvas.fire("pointerup", x, y, {pointerType: "touch"}); };
  tap(6, 6);
  assert.equal(view.state().framed, "g2", "one tap closes a card, no more");
  tap(700, 6);
  assert.equal(view.state().framed, "g2", "two taps far apart are two taps");
  tap(702, 8);
  assert.deepEqual([view.state().framed, view.zoom()], [null, 1]);
  // another selection of the same tree: what is framed stays framed while it is in the picture
  const states = left => new Map(t.nodes.map(node => [node.id, {state: node.id === left || node.parent === left ? "out" : "ready"}]));
  view.frameOn("g2").frame(0);
  view.set({states: states("g4")}).frame(0);
  assert.equal(view.state().framed, "g2");
  view.set({states: states("g2")}).frame(0);
  assert.deepEqual([view.state().framed, view.zoom(), told[told.length - 1]], [null, 1, null], "and is let go when the selection leaves it out");
  // another stage: what is framed is measured again for it, and still held at its middle
  view.set({states: null}).frameOn("g2.l3").frame(0);
  const wide = view.zoom();
  canvas.getBoundingClientRect = () => ({left: 0, top: 0, width: 700, height: 700});
  view.resize().frame(turn / 5);
  assert.equal(view.state().framed, "g2.l3");
  assert.ok(view.zoom() !== wide && view.zoom() >= 1.5, "a narrower stage, another size: " + wide + " -> " + view.zoom());
  assert.ok(Math.hypot(view.places()["g2.l3"].x - 350, view.places()["g2.l3"].y - 350) < .01);
  // nothing to frame in the flat tree
  view.set({mode: "2d", states: null}).frame(0);
  view.frameOn("g1");
  assert.deepEqual([view.state().framed, view.zoom()], [null, 1]);
  view.destroy();
});

test("a magnified view names what it shows: the leaves of a framed subtree, and the root only while it is in view", () => {
  const t = sky.tree(plan(9, 12, 8)), canvas = fakeCanvas(1440, 900), view = sky.mount(canvas, {seed: "s"});
  const written = () => canvas.calls.filter(call => call[0] === "fillText").map(call => call[1]);
  view.set({tree: t}).frame(0);
  canvas.calls.length = 0; view.frame(0);
  assert.ok(written().includes("Project") && written().some(name => /^Group/.test(name)) && !written().some(name => /^Leaf/.test(name)), "the fitted scene of 118 stars names groups only");
  view.frameOn("g3");
  canvas.calls.length = 0; view.frame(0);
  const framed = written();
  assert.ok(framed.includes("Group 3"), "what is framed is named");
  assert.ok(framed.filter(name => /^Leaf 3\./.test(name)).length >= 6, "and most of its leaves: " + framed.join(", "));
  assert.ok(framed.length > 10, "more names than the fitted scene has: " + framed.length);
  // far in at a corner of the tree: few stars in view, so their leaves are named; the root is off the canvas and has no name
  view.frameOn(null).frame(0);
  const places = view.places(), far = Object.keys(places).sort((a, b) => Math.hypot(places[b].x - places.root.x, places[b].y - places.root.y) - Math.hypot(places[a].x - places.root.x, places[a].y - places.root.y))[0];
  for (let times = 0; times < 30; times++) wheelAt(canvas, places[far].x, places[far].y, -240);
  canvas.calls.length = 0; view.frame(0);
  assert.equal(view.zoom(), 5);
  assert.equal(view.places().root.inside, false);
  assert.ok(!written().includes("Project"), "no name floats at the stage's edge for a root that is not there");
  assert.ok(written().some(name => /^Leaf/.test(name)), "leaves are named: " + written().join(", "));
  const boxes = canvas.calls.filter(call => call[0] === "fillText").map(call => [call[2], call[3] - 7, call[2] + String(call[1]).length * 6.5, call[3] + 7]);
  for (let i = 0; i < boxes.length; i++) {
    assert.ok(boxes[i][0] >= 0 && boxes[i][2] <= 1440 && boxes[i][1] >= 0 && boxes[i][3] <= 900, "every name whole on the canvas");
    for (let j = i + 1; j < boxes.length; j++) assert.ok(boxes[i][2] <= boxes[j][0] || boxes[j][2] <= boxes[i][0] || boxes[i][3] <= boxes[j][1] || boxes[j][3] <= boxes[i][1], "no name on another");
  }
  view.destroy();
});

test("the view turns a scene round the middle of its light: the body of a lopsided selection stands at the stage's middle whichever way the sky is turned", () => {
  // The middle of what a view shows, by the weights the view counts with (a capability once, and a little more for each of its small stars).
  const W = 1200, H = 700;
  const off = (view, t, keep) => {
    const share = sky.quota(t, keep), places = view.places();
    let sum = 0, x = 0;
    for (const id of keep) { const w = 1 + .15 * share[id]; sum += w; x += w * places[id].x; }
    return x / sum - W / 2;
  };
  let lopsided = 0, trees = 0;
  for (const [name, source] of Object.entries(SHAPES)) {
    const t = sky.tree(source), keep = halfOf(t);
    if (t.nodes.length < 12 || keep.size === t.nodes.length) continue;
    const states = new Map(t.nodes.map(node => [node.id, {state: keep.has(node.id) ? "ready" : "out"}]));
    const view = sky.mount(fakeCanvas(W, H), {seed: name, spin: .5});
    view.set({tree: t, states});
    // (the layout by itself: how far the middle of the selection's light lies from where the layout turns it)
    const lay = sky.layout3d(t, {seed: name, keep, aspect: Math.round((W - 56) / (H - 56) * 20) / 20}), share = sky.quota(t, keep);
    let sum = 0, cx = 0, cz = 0;
    for (const id of keep) { const w = 1 + .15 * share[id]; sum += w; cx += w * lay.pos[id][0]; cz += w * lay.pos[id][2]; }
    if (Math.hypot(cx, cz) / sum > .12) lopsided++;
    for (let turn = 0; turn < 8; turn++) {
      view.frame(turn * Math.PI / 2);      // (a quarter of a turn of the sky a step, at half a radian a second)
      const far = Math.abs(off(view, t, keep));
      assert.ok(far < .035 * W, name + ", turn " + turn + ": the middle of the light is " + far.toFixed(1) + " px from the stage's middle");
    }
    // and all of it is on the stage, at every turn
    for (let turn = 0; turn < 8; turn++) {
      view.frame(turn * Math.PI / 2);
      for (const id of keep) { const at = view.places()[id]; assert.ok(at.x > 0 && at.x < W && at.y > 0 && at.y < H, name + ": " + id + " is on the stage"); }
    }
    view.destroy(); trees++;
  }
  assert.ok(trees >= 15 && lopsided >= 3, "the bench has selections whose light lies well off where the layout turns them: " + lopsided + " of " + trees);
  // the whole tree too: the white cloud of a tree with one heavy limb
  const t = sky.tree(SHAPES.lopsided), all = new Set(t.nodes.map(node => node.id)), cloud = sky.mount(fakeCanvas(W, H), {seed: "s", spin: .5});
  cloud.set({tree: t});
  for (let turn = 0; turn < 8; turn++) { cloud.frame(turn * Math.PI / 2); assert.ok(Math.abs(off(cloud, t, all)) < .035 * W, "the cloud, turn " + turn); }
  cloud.destroy();
});

test("a run's tree laid flat: every capability in its row in the look of its state, what was left out included, and nothing is drawn past the stage's foot", () => {
  const t = small(), keep = new Set(["root", "g0", "g0.l0", "g0.l1", "g2", "g2.l0", "g2.l1"]);
  const state = id => !keep.has(id) ? "out" : id === "g0.l0" ? "pass" : id === "g0.l1" ? "wrote" : id === "g2.l0" ? "fail" : id === "g2.l1" ? "kept" : "ready";
  const states = new Map(t.nodes.map(node => [node.id, {state: state(node.id)}]));
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0});
  view.set({tree: t, states, pad: {top: 80, right: 20, bottom: 90, left: 20}}).frame(2);
  assert.equal(view.flat(), null, "in space there are no rows");
  view.set({mode: "2d"}).frame(4);
  const flat = view.flat(), places = view.places();
  assert.deepEqual([view.state().mode, view.state().morph, flat.rows.length > 0], ["2d", 1, true]);
  for (const row of flat.rows) {
    const at = places[row.id];
    assert.equal(at.look, state(row.id) === "out" ? "unpicked" : state(row.id), row.id + " is drawn in the look of its state");
    assert.ok(at.shown && Math.abs(at.y - (row.y + row.h / 2)) < .01, row.id + " stands in its row");
  }
  // the canvas takes away what would be drawn past the stage's head and foot (the page writes its own words there)
  canvas.calls.length = 0; view.frame(4);
  const erased = canvas.calls.filter(call => call[0] === "fillRect").map(call => [call[2], call[2] + call[4]]);
  assert.ok(erased.some(([top]) => top === 0) && erased.some(([, low]) => low === 700), "bands at the head and at the foot: " + JSON.stringify(erased));
  assert.ok(erased.every(([top, low]) => low <= 80 - 6 || top >= 700 - 90 + 6), "and none over the stage itself");
  assert.equal(canvas.getContext().globalCompositeOperation, "source-over", "left as it was found");
  // back in space the looks stay, what was left out is dust again, and nothing is taken away
  view.set({mode: "3d"}).frame(8);
  canvas.calls.length = 0; view.frame(8);
  assert.equal(canvas.calls.filter(call => call[0] === "fillRect").length, 0);
  for (const id of keep) assert.equal(view.places()[id].look, state(id));
  for (const node of t.nodes) if (!keep.has(node.id)) assert.deepEqual([view.places()[node.id].shown, view.places()[node.id].look], [false, "dim"]);
  view.destroy();
});

test("ghosts: what the selection left out stands where it stood, as faint rings that can be chosen; off by default; the fit does not change", () => {
  // (nine are kept: from there on the camera stands as it does over the whole tree, so directions on the stage compare)
  const t = small(), keep = new Set(["root", "g0", "g0.l0", "g0.l1", "g2", "g2.l0", "g2.l1", "g2.l2", "g2.l3"]), left = t.nodes.map(node => node.id).filter(id => !keep.has(id));
  const states = new Map(t.nodes.map(node => [node.id, {state: keep.has(node.id) ? "ready" : "out"}]));
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0}), heard = [];
  view.on("hover", detail => heard.push(["hover", detail.id])).on("choose", detail => heard.push(["choose", detail.id]));
  view.set({tree: t, states}).frame(2);
  const plain = view.places();
  assert.deepEqual([view.state().ghosts, view.ghosts()], [false, false], "off until the page asks");
  for (const id of left) assert.deepEqual([plain[id].shown, plain[id].look], [false, "dim"], "left to itself, what is out falls to dust: " + id);
  canvas.calls.length = 0; view.frame(2);
  const rings = count(canvas, "arc"), sprites = count(canvas, "drawImage");
  assert.equal(view.ghosts(true), view);
  canvas.calls.length = 0; view.frame(2);
  const ghosted = view.places();
  assert.deepEqual([view.state().ghosts, view.ghosts(), view.state().kept, view.state().capabilities], [true, true, keep.size, t.nodes.length]);
  for (const id of keep) assert.ok(Math.abs(ghosted[id].x - plain[id].x) < .01 && Math.abs(ghosted[id].y - plain[id].y) < .01 && ghosted[id].r === plain[id].r && ghosted[id].look === "ready", "what is kept does not move: the scene stays fitted to it: " + id);
  for (const id of left) {
    assert.deepEqual([ghosted[id].shown, ghosted[id].look], [true, "out"], id);
    assert.ok(ghosted[id].r >= 1.9 && ghosted[id].r < ghosted.root.r, "a small ring: " + id + " " + ghosted[id].r);
  }
  assert.equal(count(canvas, "arc"), rings + left.length, "one ring more for each");
  assert.equal(count(canvas, "drawImage"), sprites - left.length, "and no light at all: not even the speck of dust it was");
  assert.ok(!canvas.calls.some(call => call[0] === "fillText" && left.some(id => call[1] === t.byId[id].label)), "a ghost is never named");
  // where it stood: a ghost hangs on its parent as it hung in the whole tree
  const whole = sky.mount(fakeCanvas(1200, 700), {seed: "s", spin: 0});
  whole.set({tree: t}).frame(2);
  const all = whole.places(), way = (places, from, to) => [places[to].x - places[from].x, places[to].y - places[from].y];
  for (const id of left) {
    const a = way(ghosted, t.byId[id].parent, id), b = way(all, t.byId[id].parent, id), cos = (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b));
    assert.ok(cos > .9, "in the same direction from its parent: " + id + " " + cos);
  }
  const scale = Math.hypot(...way(ghosted, "g0", "g0.l0")) / Math.hypot(...way(all, "g0", "g0.l0"));
  for (const id of ["g0.l2", "g0.l3"]) assert.ok(Math.abs(Math.hypot(...way(ghosted, "g0", id)) / Math.hypot(...way(all, "g0", id)) / scale - 1) < .35, "as far from it as its kept brothers are: " + id);
  // hovered and chosen like any capability
  const ghost = ghosted["g1.l2"];
  assert.equal(view.pick(ghost.x, ghost.y), "g1.l2");
  canvas.fire("pointermove", ghost.x, ghost.y);
  canvas.fire("pointerdown", ghost.x, ghost.y); canvas.fire("pointerup", ghost.x, ghost.y);
  assert.deepEqual(heard, [["hover", "g1.l2"], ["choose", "g1.l2"]]);
  canvas.fire("pointerleave", 0, 0);
  // a ghost can be framed, with the ghosts under it; they go, and the view lets go
  view.frameOn("g1");
  assert.equal(view.state().framed, "g1");
  view.ghosts(false).frame(2);
  assert.deepEqual([view.state().framed, view.zoom(), view.state().ghosts], [null, 1, false]);
  assert.ok(apart(view.places(), plain) < .01);
  for (const id of left) assert.deepEqual([view.places()[id].shown, view.places()[id].look], [false, "dim"]);
  // none in a scene without states, none in the flat tree
  view.ghosts(true);
  view.set({states: null, keep}).frame(2);
  assert.ok(left.every(id => !view.places()[id].shown && view.places()[id].look !== "out"), "the white cloud of a selection has no ghosts");
  view.set({states, keep: null, mode: "2d"}).frame(2);
  assert.ok(left.every(id => view.places()[id].look === "unpicked"), "a run's tree laid flat shows what was left out as a row that is not ticked");
  assert.ok(Array.from(keep).every(id => view.places()[id].look === "ready"), "and every other capability in the look of its state");
  view.set({mode: "3d"}).frame(2);
  assert.ok(left.every(id => view.places()[id].shown && view.places()[id].look === "out"), "back in space they are there again");
  view.destroy(); whole.destroy();
  // with a loop they come and go as other changes do
  const live = liveCanvas(1200, 700), moving = sky.mount(live, {seed: "s", spin: 0});
  moving.set({tree: t, states}); live.run(3);
  moving.ghosts(true);
  assert.equal(moving.state().moving, true);
  live.run(20);
  assert.equal(moving.places()["g1.l2"].shown, false, "not at once");
  live.run(120);
  assert.deepEqual([moving.state().moving, moving.places()["g1.l2"].shown], [false, true]);
  moving.destroy();
});

test("what the selection left out goes out as the tree turns green: each speck once the kept capability nearest to it is written, evenly, one after another", () => {
  const t = small(), keep = new Set(["root", "g0", "g0.l0", "g0.l1", "g2", "g2.l0", "g2.l1", "g2.l2", "g2.l3"]), left = t.nodes.map(node => node.id).filter(id => !keep.has(id));
  const tips = ["g0.l0", "g0.l1", "g2.l0", "g2.l1", "g2.l2", "g2.l3"];      // the kept capabilities with nothing kept under them
  const scene = (written, state) => new Map(t.nodes.map(node => [node.id, {state: !keep.has(node.id) ? "out" : written.includes(node.id) ? state || "wrote" : "ready"}]));
  const canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0});
  const lights = from => Object.fromEntries(left.map(id => [id, from.places()[id].light]));
  const drawnAt = (calls, place) => calls.some(call => call[0] === "drawImage" && Math.abs(call[2] + call[4] / 2 - place.x) < .01 && Math.abs(call[3] + call[5] / 2 - place.y) < .01);
  // nothing is written yet: every speck of the rest is alight, as it always was
  view.set({tree: t, states: scene([])});
  canvas.calls.length = 0; view.frame(2);
  const before = view.places();
  for (const id of t.nodes.map(node => node.id)) assert.equal(before[id].light, 1, id);
  for (const id of left) assert.ok(!before[id].shown && drawnAt(canvas.calls, before[id]), "a speck of dust: " + id);
  // tests that are ready are white still: nothing goes for them
  view.set({states: scene(tips, "ready")}).frame(2);
  assert.ok(left.every(id => view.places()[id].light === 1));
  // one tip at a time: the specks that wait for it go out, and every speck waits for exactly one tip
  const lot = {};
  for (const tip of tips) {
    view.set({states: scene([tip])}).frame(2);
    lot[tip] = left.filter(id => view.places()[id].light === 0);
    assert.ok(left.every(id => [0, 1].includes(view.places()[id].light)), "a scene shown at once shows a speck alight or out, nothing between");
  }
  assert.deepEqual(Object.values(lot).flat().sort(), left.slice().sort(), "each speck goes with one tip, and none is left over");
  // written, passing or failing: the tip has its nano code, and the white round it is gone
  for (const state of ["wrote", "pass", "fail"]) {
    view.set({states: scene([])}).frame(2);
    view.set({states: scene(tips, state)});
    canvas.calls.length = 0; view.frame(2);
    const after = view.places();
    for (const id of left) assert.ok(after[id].light === 0 && !drawnAt(canvas.calls, after[id]), state + ": out, and nothing is drawn of it: " + id);
    for (const id of keep) assert.equal(after[id].light, 1, "what is kept never goes out: " + id);
    assert.ok(apart(after, before) < .01, "and nothing moves for it");
  }
  // a group that shows what its leaves show is no tip: the specks do not wait for the whole group
  view.set({states: scene(["g0.l0"])}).frame(2);
  assert.deepEqual(left.filter(id => view.places()[id].light === 0), lot["g0.l0"]);
  // the page can still show what was left out, also once it has gone: the rings do not go out
  view.set({states: scene(tips)}).ghosts(true);
  canvas.calls.length = 0; view.frame(2);
  assert.equal(count(canvas, "arc"), left.length);
  assert.ok(left.every(id => view.places()[id].shown && view.places()[id].look === "out"));
  view.ghosts(false).frame(2);
  assert.ok(left.every(id => view.places()[id].light === 0 && !view.places()[id].shown));
  // the flat tree shows every capability; back in space the rest is still out
  view.set({mode: "2d"}).frame(2);
  assert.ok(left.every(id => view.places()[id].light === 1));
  view.set({mode: "3d"}).frame(2);
  assert.ok(left.every(id => view.places()[id].light === 0));
  // taken back (a replay stepped back): alight again
  view.set({states: scene([])}).frame(2);
  assert.ok(left.every(id => view.places()[id].light === 1));
  view.destroy();

  // with a loop: not at once. A speck loses its light evenly over 2.6 s; the specks of one tip go one after another
  const live = liveCanvas(1200, 700), moving = sky.mount(live, {seed: "s", spin: 0});
  moving.set({tree: t, states: scene([])}); live.run(3);
  moving.set({states: scene(tips)}); live.run(1);
  assert.ok(left.every(id => moving.places()[id].light > .98), "none is gone at once");
  live.run(62);      // one second on
  const mid = lights(moving), firsts = Object.values(lot).filter(list => list.length).map(list => Math.min(...list.map(id => mid[id])));
  for (const light of firsts) assert.ok(Math.abs(light - (1 - 1 / 2.6)) < .04, "the first of a tip's specks has lost a second's worth of its light: " + light);
  const many = Object.values(lot).filter(list => list.length > 1);
  assert.ok(many.length > 0);
  for (const list of many) assert.ok(Math.max(...list.map(id => mid[id])) - Math.min(...list.map(id => mid[id])) > .3, "the others of that tip follow it: " + list.map(id => mid[id]));
  const sizes = moving.places();
  live.run(40);
  const later = lights(moving);
  for (const id of left) assert.ok(later[id] <= mid[id] && later[id] < 1, "darker and darker: " + id);
  live.run(200);     // 4.8 s after the change: 1.2 s for the last one's turn and 2.6 s to go out
  assert.ok(left.every(id => moving.places()[id].light === 0), "all out");
  assert.ok(apart(moving.places(), sizes) < .01, "where they stood");
  // settle() ends it at once; and it comes back as evenly, with no waiting
  moving.set({states: scene([])}); live.run(82);      // 1.3 s
  for (const id of left) assert.ok(Math.abs(moving.places()[id].light - .5) < .04, "half its light again after half the time: " + id);
  moving.settle(); live.run(1);
  assert.ok(left.every(id => moving.places()[id].light === 1));
  moving.destroy();

  // a visitor who asked for less motion sees it as it ends
  const still = liveCanvas(1200, 700, true), calm = sky.mount(still, {seed: "s"});
  calm.set({tree: t, states: scene([])}); still.run(2);
  calm.set({states: scene(tips)}); still.run(2);
  assert.ok(left.every(id => calm.places()[id].light === 0));
  calm.destroy();
});

test("a failing capability is told by its color alone: red, and nothing is drawn over its star", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0});
  const states = failing => new Map(t.nodes.map(node => [node.id, {state: failing.includes(node.id) ? "fail" : "pass"}]));
  view.set({tree: t, states: states([])}).frame(1);
  canvas.calls.length = 0; view.frame(1);
  const strokes = count(canvas, "lineTo");
  view.set({states: states(["g1.l2", "g1"])});
  canvas.calls.length = 0; view.frame(1);
  assert.deepEqual([view.places()["g1.l2"].look, view.places().g1.look, view.places()["g1.l1"].look], ["fail", "fail", "pass"]);
  assert.equal(count(canvas, "lineTo"), strokes, "no stroke is added for a failure: its look is its color");
  assert.equal("marks" in view.state(), false);
  view.destroy();
});
test("the flat tree's own folds keep what is required open: optional groups shut first, an all-required group last", () => {
  // the largest group is all required, five smaller ones are optional, one holds a few required capabilities
  const core = flags => {
    const capabilities = [{id: "root", label: "Project", parent: null}];
    const add = (id, n, required) => { capabilities.push({id, label: "Group " + id, parent: "root"}); for (let i = 0; i < n; i++) capabilities.push({id: id + "." + i, label: "Leaf " + id + " " + i, parent: id, required: flags && required(i)}); };
    add("core", 30, () => true);
    for (let g = 0; g < 5; g++) add("opt" + g, 12, () => false);
    add("mixed", 10, i => i < 3);
    return sky.tree({capabilities});
  };
  const t = core(true), bare = core(false);
  assert.deepEqual([t.byId["core.0"].required, t.byId["opt0.0"].required, t.byId["mixed.2"].required, t.byId["mixed.3"].required, t.byId.core.required], [true, false, true, false, false], "tree() copies what the plan requires");
  // a stage with room for most of it: by size alone the core, the largest, would be shut first; now an optional group is
  assert.deepEqual(sky.folds(bare, {width: 1200, height: 700}), ["core"], "a tree that marks nothing folds its largest group, as before");
  const roomy = sky.folds(t, {width: 1200, height: 700});
  assert.ok(roomy.length >= 1 && roomy.every(id => /^opt/.test(id)), "the optional groups first: " + roomy);
  // less room: every optional group may be shut, and the one that holds some required ones, before the core is
  for (const height of [500, 420, 320]) {
    const lay = sky.layout2d(t, {width: 1200, height}), shut = lay.collapsed;
    assert.ok(lay.chosen && !shut.includes("core"), height + ": the core stays open: " + shut);
    assert.ok(lay.rows.filter(row => /^core\./.test(row.id)).length === 30, "with every required capability on a row");
    if (shut.includes("mixed")) assert.equal(shut.filter(id => /^opt/.test(id)).length, 5, height + ": the group that holds some is shut only after every optional one: " + shut);
  }
  assert.ok(sky.folds(t, {width: 1200, height: 320}).includes("mixed"), "which a low stage needs");
  // no room for the core even alone: it is shut as before, and what room that leaves goes back to the others
  const tight = sky.folds(t, {width: 1200, height: 260});
  assert.ok(tight.includes("core"), "folded when nothing else is left to fold: " + tight);
  assert.deepEqual(tight, sky.folds(bare, {width: 1200, height: 260}), "the same folds as by size alone");
  // on a phone too
  const phone = sky.folds(t, {width: 400, height: 700});
  assert.ok(!phone.includes("core") && phone.includes("opt0") && phone.includes("opt4"), "a phone: " + phone);
  assert.ok(sky.folds(bare, {width: 400, height: 700}).includes("core"));
  // groups in groups: under a group that holds some, the optional part goes first and the required part last
  const nested = sky.tree({capabilities: [{id: "r"}, {id: "lib", parent: "r"}, {id: "need", parent: "lib"}, {id: "extra", parent: "lib"}, {id: "tools", parent: "r"}]
    .concat(Array.from({length: 40}, (_, i) => ({id: "need." + i, parent: "need", required: true})), Array.from({length: 20}, (_, i) => ({id: "extra." + i, parent: "extra"})), Array.from({length: 20}, (_, i) => ({id: "tools." + i, parent: "tools"})))});
  const inner = sky.folds(nested, {width: 1200, height: 420});
  assert.ok(inner.length >= 1 && !inner.includes("need") && !inner.includes("lib"), "the optional groups, wherever they hang: " + inner);
  // the folds the page gives are obeyed exactly, as before
  const given = sky.layout2d(t, {width: 1200, height: 700, collapsed: new Set(["core", "mixed"])});
  assert.deepEqual([given.collapsed, given.chosen], [["core", "mixed"], false]);
  assert.deepEqual([sky.layout2d(t, {width: 1200, height: 320, collapsed: []}).collapsed, sky.layout2d(t, {width: 1200, height: 320, collapsed: []}).rows.length], [[], t.nodes.length]);
  // and the view starts the flat tree with them
  const view = sky.mount(fakeCanvas(1200, 500), {seed: "s", pad: 0});
  view.set({tree: t, mode: "2d"}).frame(0);
  assert.deepEqual(view.state().collapsed, sky.folds(t, {width: 1200, height: 500}));
  assert.ok(!view.state().collapsed.includes("core"));
  view.destroy();
  // the bench's detectron2, where its fixtures are given: the core of the library is open in the first view
  if (SHAPES["bench:detectron2"]) {
    const d2 = sky.tree(SHAPES["bench:detectron2"]), first = sky.layout2d(d2, {width: 1384, height: 670});
    const leaves = id => d2.byId[id].leaf ? [id] : [].concat(...d2.byId[id].children.map(leaves)), asked = id => leaves(id).filter(leaf => d2.byId[leaf].required).length;
    assert.ok(first.collapsed.length > 0 && first.collapsed.every(id => asked(id) < leaves(id).length), "no group that is all required is shut: " + first.collapsed);
    assert.ok(first.collapsed.filter(id => asked(id) === 0).length >= first.collapsed.length - 1, "the optional groups are: " + first.collapsed);
  }
});

test("nothing throws with empty input", () => {
  for (const canvas of [undefined, null, {}, {getContext: () => null}, fakeCanvas(0, 0), fakeCanvas(900, 600, {ownerDocument: null})]) {
    const view = sky.mount(canvas);
    for (const scene of [undefined, null, {}, {tree: null}, {tree: {}}, {tree: sky.tree(null)}, {tree: sky.tree({}), mode: "2d"}, {states: new Map(), keep: new Set(), collapsed: new Set()},
      {tree: small(), states: null, mode: "nowhere"}, {tree: small(), keep: new Set(["ghost"]), states: {ghost: {state: "pass"}}}, {tree: small(), mode: "2d", collapsed: ["root"], pad: 12, seed: null}]) {
      view.set(scene); view.frame(0); view.frame(2.5);
      assert.equal(view.pick(10, 10), null);
      assert.equal(typeof view.places(), "object");
      assert.equal(view.celebrate(), false);
    }
    view.set({tree: small(), mode: "3d", keep: null}).settle().resize().play().stop().frame(1);
    view.scroll(40); view.focus("nobody"); view.on("nothing", () => {}).off("nothing", () => {});
    view.zoom(3); view.zoom(); view.frameOn("g1").frameOn("nobody").frameOn(null); view.ghosts(true).ghosts(false); view.ghosts();
    for (const scene of [{tree: small(), mode: "3d", keep: null, states: {g1: {state: "out"}, "g0.l0": "fail"}}, {tree: sky.tree(null)}, {tree: sky.tree([{id: "only"}])}]) {
      view.set(scene).ghosts(true).frameOn("g0").frame(1);
      view.zoom(2); view.frame(2); view.frameOn("only").frame(3);
      assert.equal(typeof view.state().zoom, "number");
    }
    view.destroy(); view.destroy();
  }
  // a canvas with no second canvas to be had draws plain discs instead of sprites
  const plain = fakeCanvas(900, 600, {ownerDocument: null}), view = sky.mount(plain);
  view.set({tree: small()}).frame(0);
  assert.ok(count(plain, "arc") > 0 && count(plain, "drawImage") === 0);
});

test("what is kept as the original's code has a look of its own: blue in space, and blue among the chosen in the flat tree", () => {
  const t = small(), canvas = fakeCanvas(1200, 700), view = sky.mount(canvas, {seed: "s", spin: 0});
  const states = kept => new Map(t.nodes.map(node => [node.id, {state: kept.includes(node.id) ? "kept" : "pass"}]));
  view.set({tree: t, states: states(["g1.l2"])}).frame(1);
  assert.deepEqual([view.places()["g1.l2"].look, view.places()["g1.l1"].look], ["kept", "pass"]);
  // A group that the page gives no state follows what is still to come under it, not what is kept as it is.
  const some = new Map(t.nodes.filter(node => node.leaf).map(node => [node.id, {state: node.id.startsWith("g1.") ? "kept" : "wrote"}]));
  view.set({states: some}).frame(1);
  assert.equal(view.places().g1.look, "kept");
  assert.equal(view.places()[t.root].look, "wrote");
  // The flat tree: of the chosen capabilities, the ones that are held are drawn so.
  const keep = new Set(t.nodes.map(node => node.id));
  view.set({states: null, mode: "2d", keep, held: new Set(["g1.l2"])}).frame(1);
  assert.deepEqual([view.places()["g1.l2"].look, view.places()["g1.l1"].look], ["held", "picked"]);
  view.set({held: null}).frame(1);
  assert.equal(view.places()["g1.l2"].look, "picked");
  view.destroy();
});
