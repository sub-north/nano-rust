// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* The overview page (run-overview.js) on a fake page: which scene it shows for each kind of view, the bar's
   words, the selection (the selection page's own rules and request), both languages, and a service that
   answers badly. The views are the frames the replay pages hold (docs/run-page-demo.html, run-page-cases.html). */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const test = require("node:test");

const ROOT = path.join(__dirname, "..");
const ASSETS = path.join(ROOT, "src", "nanolize", "assets");
const overview = require(path.join(ASSETS, "run-overview.js"));
const planner = require(path.join(ASSETS, "planner.js"));
const groups = require(path.join(ASSETS, "progressive-graph.js"));
const progress = require(path.join(ASSETS, "run-progress.js"));
const dashboard = require(path.join(ASSETS, "run-dashboard.js"));
const flow = require(path.join(ASSETS, "run-flow.js"));
const realSky = require(path.join(ASSETS, "run-sky.js"));
const graphView = require(path.join(ASSETS, "understanding-graph.js"));
const source = fs.readFileSync(path.join(ASSETS, "run-overview.js"), "utf8");
const viewerSource = fs.readFileSync(path.join(ASSETS, "viewer.js"), "utf8");

/* The recorded runs: {id: {frames: [{view}], graphs: [{frame, graph}]}} and the catalog. */
const recorded = {};
let catalog = null;
for (const name of ["run-page-demo.html", "run-page-cases.html"]) {
  const html = fs.readFileSync(path.join(ROOT, "docs", name), "utf8");
  const held = JSON.parse(html.match(/<script>\nwindow\.NANOLIZE_DEMO = (\{.*?\});\n<\/script>/s)[1].replace(/<\\\//g, "</"));
  catalog = catalog || held.catalog;
  for (const scenario of held.scenarios) recorded[scenario.id] = JSON.parse(zlib.gunzipSync(Buffer.from(scenario.data, "base64")).toString("utf8"));
}
const copy = value => JSON.parse(JSON.stringify(value));
const viewAt = (id, frame) => copy(recorded[id].frames[frame].view);
const graphAt = (id, frame) => {
  const found = recorded[id].graphs.filter(item => item.frame <= frame);
  return found.length && recorded[id].frames[frame].view.job ? copy(found[found.length - 1].graph) : {schema_version: 1, available: false};
};
const DIGEST = "a".repeat(64), CONTRACT = "c".repeat(64), UNAVAILABLE = {schema_version: 1, available: false};
const REVIEWED = {schema_version: 2, provider: "nanolize", review_status: "owner_reviewed", relations: []};
/* What /api/plan carries of a plan for the selection page's gate and notes (run_dashboard._review_reads): the
   block's status, how many checks the manifest declares, the scope check in classes and counts, the plan's notes. */
function reviewReads(full) {
  const block = full.understanding ?? (full.manifest || {}).understanding;
  const notes = [...(full.warnings || []), ...(full.limitations || [])];
  return {understanding: block && typeof block === "object" && !Array.isArray(block)
      ? {schema_version: ["boolean", "number"].includes(typeof block.schema_version) ? block.schema_version : null,
        provider: typeof block.provider === "string" ? block.provider : null, review_status: typeof block.review_status === "string" ? block.review_status : null} : null,
    checks: Array.isArray((full.manifest || {}).checks) ? full.manifest.checks.length : 0, scope_check: full.scope_check || null,
    notes: notes.slice(0, 40), notes_total: notes.length, protected_files: (full.protected_files || []).length,
    complete: typeof full.complete === "boolean" ? full.complete : null};
}
/* /api/plan's answer for a plan as the selection page holds it (run_dashboard._plan_shape): counts and names. */
function planAnswer(full, phase = "review", extra = {}) {
  return {schema_version: 1, available: true, phase, project: full.name || "demo",
    capabilities: full.capabilities.map(item => ({id: item.id, label: item.label, parent: item.parent ?? null, description: item.description || "",
      required: item.required === true, surface: "external", depends_on: [...(item.depends_on || [])], files: (item.files || []).length,
      tokens: 100 * (item.files || []).length, interface: ["Thing", "Thing.run"], interface_total: 2})),
    relations: [], manifest_sha256: full.manifest_sha256, retain_percent: full.retain_percent, mode: full.mode, scope_policy: full.scope_policy,
    locked: [...full.locked], excluded: [...full.excluded], operation_contract_digest: CONTRACT, review_id: "r".repeat(32),
    submit_url: phase === "review" ? "/api/jobs" : null, review: phase === "review" ? reviewReads(full) : null, truncated: false, ...extra};
}
// The plan of a recorded run, made from its function graph: its nodes as capabilities.
function planOf(id, phase = "review", extra = {}) {
  const nodes = recorded[id].graphs[recorded[id].graphs.length - 1].graph.nodes;
  return planAnswer({name: recorded[id].frames[0].view.project, manifest_sha256: DIGEST, retain_percent: 50, mode: "rewrite", scope_policy: "explicit", locked: [],
    understanding: REVIEWED, manifest: {checks: [{name: "tests"}]},
    excluded: phase === "job" ? nodes.filter(node => node.in_scope === false).map(node => node.id) : [],
    capabilities: nodes.map(node => ({...node, files: node.files || ["f.py"], depends_on: node.depends_on || []}))}, phase, extra);
}

/* A plan as the selection page holds one: files, an inventory, a baseline. */
const FULL = {name: "demo", mode: "rewrite", scope_policy: "explicit", retain_percent: 50, manifest_sha256: DIGEST, locked: [], excluded: [],
  capabilities: [
    {id: "root", label: "Root", parent: null, required: false, depends_on: [], files: []},
    {id: "core", label: "Core", parent: "root", required: true, depends_on: [], files: ["core.py"], description: "The core. It holds the rest."},
    {id: "io", label: "Input and output", parent: "root", required: false, depends_on: [], files: []},
    {id: "io.read", label: "Read", parent: "io", required: false, depends_on: ["core"], files: ["read.py"]},
    {id: "io.write", label: "Write", parent: "io", required: false, depends_on: ["io.read"], files: ["write.py"]},
    {id: "cli", label: "Command line", parent: "root", required: false, depends_on: ["io.write"], files: ["cli.py"]},
    {id: "extra", label: "Extra", parent: "root", required: false, depends_on: [], files: ["extra.py", "more.py"]},
  ],
  inventory: Object.fromEntries(["core.py", "read.py", "write.py", "cli.py", "extra.py", "more.py"].map(name => [name, {lines: 10}])),
  baseline: {source_lines: 60}, protected_files: [], understanding: REVIEWED, manifest: {checks: [{name: "tests", capabilities: ["core"]}]}};

/* A page: enough of a document for start() to draw into, a sky that records what it is told, and a service
   that answers from `page.view`, `page.plan`, `page.graph` (a function there answers by itself). */
function fakePage({view, plan = UNAVAILABLE, graph = UNAVAILABLE, search = "", lang = "en", canvas = true, size = [1200, 700], boxes = null, storage = undefined} = {}) {
  const page = {view, plan, graph, sent: [], next: null, asked: [], post: null, replaced: [], focused: []};
  const document = {documentElement: {lang}, title: "", listeners: {}, addEventListener(type, fn) { (document.listeners[type] ||= []).push(fn); }};
  const element = tag => {
    const names = new Set();
    let words = "";
    const node = {tag, nodeType: 1, children: [], attrs: {}, style: {}, dataset: {}, listeners: {}, hidden: false, className: "", ownerDocument: document,
      // Setting an element's text replaces what it holds, as in a document.
      get textContent() { return words; }, set textContent(value) { words = String(value); node.children = []; },
      classList: {toggle: (name, on) => { if (on) names.add(name); else names.delete(name); }, contains: name => names.has(name)},
      append: (...items) => { node.children.push(...items); }, replaceChildren: (...items) => { words = ""; node.children = items; },
      setAttribute: (key, value) => { node.attrs[key] = String(value); }, getAttribute: key => node.attrs[key] ?? null,
      removeAttribute: key => { delete node.attrs[key]; }, focus: () => { document.activeElement = node; page.focused.push(node); },
      contains: other => page.find(node, item => item === other) !== null,
      addEventListener: (type, fn) => { (node.listeners[type] ||= []).push(fn); },
      fire: (type, event = {}) => { for (const fn of node.listeners[type] || []) fn(event); },
      getContext: () => canvas ? {} : null};
    return node;
  };
  const elements = {};
  Object.assign(document, {body: element("body"), getElementById: id => elements[id] ||= element("div"), createElement: element,
    createTextNode: text => ({text, nodeType: 3})});
  // `boxes`: where the page's parts are, for a page that is asked ({sky: [left, top, width, height], stage: [...]}).
  for (const [id, box] of Object.entries(boxes || {})) document.getElementById(id).getBoundingClientRect = () => ({left: box[0], top: box[1], width: box[2], height: box[3]});
  /* The sky: it records what it is told and lays the flat tree out with run-sky.js's own layout2d for a canvas of
     `size`, so the page's rows are placed from real row boxes (flat: every x and y from the canvas's corner, the
     pad and the scroll in them, as the view gives them). */
  const sky = {sets: [], frames: [], celebrated: 0, heard: {}, options: null, focused: undefined, scene: {}, scrolled: 0, radius: {},
    set(next) { sky.sets.push(next); sky.scene = {...sky.scene, ...next}; return sky; }, frame(seconds) { sky.frames.push(seconds); return sky; }, play: () => sky,
    on(name, fn) { sky.heard[name] = fn; return sky; }, places: () => sky.radius,
    layout() {
      const at = sky.scene, pad = at.pad || {top: 0, right: 0, bottom: 0, left: 0};
      return at.mode === "2d" && at.tree ? realSky.layout2d(at.tree, {width: size[0] - pad.left - pad.right, height: size[1] - pad.top - pad.bottom, collapsed: at.collapsed}) : null;
    },
    flat() {
      const made = sky.layout(), pad = sky.scene.pad || {top: 0, left: 0};
      if (!made) return null;
      const moved = item => ({...item, x: item.x + pad.left, y: item.y + pad.top - sky.scrolled});
      return {...made, rows: made.rows.map(moved), continued: made.continued.map(moved), x: pad.left, y: pad.top - sky.scrolled};
    },
    state: () => ({morph: 1, height: size[1], collapsed: (sky.layout() || {collapsed: []}).collapsed}),
    emphasize(ids) { sky.lit = ids ? new Set(ids) : null; sky.lights = (sky.lights || 0) + 1; return sky; },
    turning(on) { sky.turns = on; return sky; },
    ghosts(on) { sky.ghostly = on; return sky; }, frameOn(id) { sky.framed = id ?? null; sky.framings = (sky.framings || 0) + 1; return sky; },
    focus(id) { sky.focused = id; return sky; }, scroll(y) { if (y !== undefined) sky.scrolled = Math.max(0, y); return sky.scrolled; },
    celebrate() { sky.celebrated += 1; return true; }, destroy() {}};
  const reply = (status, value) => ({ok: status >= 200 && status < 300, status, json: async () => { if (value === undefined) throw new Error("no body"); return value; }});
  const answer = value => typeof value === "function" ? value() : reply(200, value);
  page.win = {document, location: {search, protocol: "http:", pathname: "/", hash: ""}, history: {replaceState: (state, title, address) => { page.replaced.push(address); }},
    crypto: globalThis.crypto, clearTimeout() {}, setTimeout: next => { page.next = next; return 1; }, ...(storage === undefined ? {} : {localStorage: storage}),
    fetch: async (url, init = {}) => {
      page.asked.push(url);
      if (init.method === "POST") {
        page.sent.push({url, headers: init.headers, body: JSON.parse(init.body)});
        return page.post ? page.post(page.sent.length) : reply(202, {job_id: "job-1", status_url: "/api/jobs/job-1"});
      }
      if (url === "/api/run") return answer(page.view);
      if (url === "/api/catalog") return reply(200, catalog);
      if (url === "/api/plan") return answer(page.plan);
      if (url === "/api/graph") return answer(page.graph);
      // The status of a submitted job, which execution.js asks for until the job has ended.
      return reply(200, {job_id: "job-1", status: "succeeded", events: [], result: {}});
    }};
  page.reply = reply; page.elements = elements; page.document = document; page.sky = sky;
  page.text = node => (node.text ?? node.textContent ?? "") + (node.children || []).map(page.text).join("");
  page.find = (node, wanted) => wanted(node) ? node : (node.children || []).reduce((found, child) => found || page.find(child, wanted), null);
  page.all = (node, wanted, into = []) => { if (wanted(node)) into.push(node); for (const child of node.children || []) page.all(child, wanted, into); return into; };
  page.last = () => sky.sets[sky.sets.length - 1];
  // Everything the page says: its texts, its tab's title, and what stands in a title or a label of an element.
  page.said = () => {
    const out = [document.title];
    const walk = node => {
      if (!node || typeof node !== "object") return;
      out.push(node.text ?? node.textContent ?? "", node.title ?? "", node.value ?? "", ...Object.values(node.attrs || {}), node.className ?? "");
      for (const child of node.children || []) walk(child);
    };
    for (const node of Object.values(elements)) walk(node);
    return out.map(String).join("\n");
  };
  page.row = label => page.elements.rows.children.find(row => page.text(row.children[1]) === label);
  page.start = async () => {
    page.api = overview.start(page.win, {modules: {sky: {tree: realSky.tree, mount: (el, options) => { sky.options = options; return sky; }}}});
    await settle();
    return page;
  };
  page.show = async (next = {}) => { Object.assign(page, next); await page.api.refresh(); await settle(); return page; };
  return page;
}
const settle = async () => { for (let i = 0; i < 6; i++) await new Promise(resolve => setImmediate(resolve)); };
// A stage 800 px wide, narrower than the one that keeps a column free beside the flat tree.
const MIDDLE = {sky: [0, 0, 800, 400], stage: [0, 0, 800, 400]};
// A browser's storage: what it holds as text, and how often it was written.
function fakeStorage(held = {}) {
  const store = {held, writes: 0, getItem: key => Object.hasOwn(held, key) ? held[key] : null, setItem(key, value) { store.writes += 1; held[key] = String(value); },
    removeItem(key) { store.writes += 1; delete held[key]; }};
  return store;
}
function inEnglish() { overview.setLocale("en"); dashboard.setLocale("en"); flow.setLocale("en"); }
test.afterEach(inEnglish);

test("each kind of view is shown as its scene", async () => {
  // The discovery at work: dust alone, and which of its nine steps runs.
  const page = await fakePage({view: viewAt("run-1", 4)}).start();
  assert.equal(page.api.state().scene, "mapping");
  assert.equal(page.last().tree, null);
  assert.match(page.text(page.elements.line), /^Mapping the repository · step 4 of 9: Capability map$/);
  assert.equal(page.elements.select.hidden, true);
  // The plan is there and the run waits for its owner's Submit: the flat tree with its tick boxes.
  await page.show({view: viewAt("single", 1), plan: planOf("single")});
  assert.equal(page.api.state().scene, "select");
  assert.equal(page.last().mode, "2d");
  assert.equal(page.last().states, null);
  assert.equal(page.last().keep.size, planOf("single").capabilities.length);
  assert.equal(page.elements.select.hidden, false);
  assert.equal(page.elements.notice.hidden, true);
  assert.equal(page.elements.rows.children.length, planOf("single").capabilities.length);
  assert.equal(page.document.title, "Needs you · confkit · nanolize run");
  // The job appears: back in space, every kept capability with its state.
  await page.show({view: viewAt("single", 6), plan: planOf("single", "job"), graph: graphAt("single", 6)});
  assert.equal(page.api.state().scene, "kept");
  assert.equal(page.last().mode, "3d");
  assert.deepEqual([...page.last().states.keys()].sort(), graphAt("single", 6).nodes.map(node => node.id).sort());
  assert.equal(page.elements.select.hidden, true);
  assert.equal(page.elements.rows.children.length, 0);
  assert.equal(page.sky.celebrated, 0);
  // It delivered with every kept capability passing: one wave of light, once.
  await page.show({view: viewAt("single", 51), graph: graphAt("single", 51)});
  assert.equal(page.api.state().scene, "done");
  assert.equal(page.text(page.elements.line), "Delivered. Every rewritten capability is verified.");
  assert.equal(page.text(page.elements.state), "Succeeded");
  assert.equal(page.elements.bar.className, "ov-bar tone-ok");
  assert.equal(page.text(page.elements.percent), "100%");
  await page.show();
  assert.equal(page.sky.celebrated, 1);
});

test("a run that ended short of that says so and lights nothing", async () => {
  const gaps = viewAt("single", 51), graph = graphAt("single", 51);
  gaps.job.status = "completed_with_gaps";
  gaps.progress = {...gaps.progress, report: {route: "/report/"}};
  graph.nodes.filter(node => node.in_scope !== false).pop().leaf_test = "missing";
  const page = await fakePage({view: gaps, plan: planOf("single", "job"), graph}).start();
  assert.equal(page.api.state().scene, "done");
  assert.equal(page.sky.celebrated, 0);
  assert.equal(page.text(page.elements.state), "Completed with gaps");
  assert.match(page.text(page.elements.line), /^Delivered with gaps\. 1 of 7 capabilities cannot be fully verified\. .*Open the report$/);
  assert.equal(page.find(page.elements.line, node => node.tag === "a").href, "/report/");
  assert.equal(page.elements.bar.className, "ov-bar tone-warn");
  // A job that was cancelled: the bar stays where it was, in the color of a failure.
  await page.show({view: viewAt("run-1", 62), plan: planOf("run-1", "job"), graph: graphAt("run-1", 62)});
  assert.equal(page.api.state().scene, "done");
  assert.equal(page.text(page.elements.state), "Cancelled");
  assert.equal(page.text(page.elements.line), "The run was cancelled in stage 3: Freeze contract.");
  assert.equal(page.elements.bar.className, "ov-bar tone-bad");
  assert.notEqual(page.text(page.elements.percent), "100%");
  assert.equal(page.sky.celebrated, 0);
  // A job that failed.
  const failed = viewAt("single", 30);
  failed.job.status = "failed"; failed.model.terminal = true;
  await page.show({view: failed, plan: planOf("single", "job"), graph: graphAt("single", 30)});
  assert.equal(page.text(page.elements.state), "Failed");
  assert.match(page.text(page.elements.line), /^The run failed in stage \d: /);
  assert.equal(page.sky.celebrated, 0);
});

test("a run that waits for its owner in the middle shows one notice and the way to the detailed page", async () => {
  const paused = viewAt("single", 30);
  paused.job.status = "paused"; paused.job.pause = {reason: "awaiting_clarification", awaiting: ["clarification-1"]};
  paused.model.paused = true; paused.flow.focus = {...paused.flow.focus, state: "attention", what: "awaiting_clarification"};
  const page = await fakePage({view: paused, plan: planOf("single", "job"), graph: graphAt("single", 30)}).start();
  assert.equal(page.api.state().scene, "kept");
  assert.equal(page.elements.notice.hidden, false);
  assert.equal(page.text(page.elements.notice), "The controller has a question for you. Answer it on the detailed page.Open detailed progress");
  assert.equal(page.find(page.elements.notice, node => node.tag === "a").href, "/detail");
  assert.equal(page.elements.state.className, "pill paused");
  assert.match(page.document.title, /^Needs you · /);
  // It goes on: the notice leaves.
  await page.show({view: viewAt("single", 30)});
  assert.equal(page.elements.notice.hidden, true);
});

test("the bar says the stage, the percentage and the three counts", async () => {
  const view = viewAt("single", 22), graph = graphAt("single", 22);
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start();
  const expected = progress.progress(view, graph, progress.states(graph, view, flow.liveLeaves(view)));
  assert.equal(page.text(page.elements["stage-line"]), "Stage " + expected.stage.n + " / 6 · " + view.model.stages[expected.stage.n - 1].title);
  assert.equal(page.text(page.elements.percent), expected.percent + "%");
  assert.deepEqual(page.elements.counts.children.map(page.text).slice(0, 4), ["Selected " + expected.counts.leaves, "Frozen " + expected.counts.ready + " / " + expected.counts.leaves,
    "Rewritten " + expected.counts.wrote + " / " + expected.counts.leaves, "Verified " + expected.counts.pass + " / " + expected.counts.leaves]);
  assert.equal(page.elements.bar.attrs["aria-valuenow"], String(expected.percent));
  assert.equal(page.elements.bar.children[0].style.width, expected.percent + "%");
  // Five ticks, where the stages end.
  assert.deepEqual(page.elements.bar.children.slice(1).map(tick => tick.style.left), ["12%", "18%", "45%", "70%", "95%"]);
  // The bar never goes back while the page follows one job, and a replay that goes back starts again.
  const before = Number(page.text(page.elements.percent).slice(0, -1));
  await page.show({view: viewAt("single", 36), graph: graphAt("single", 36)});
  assert.ok(Number(page.text(page.elements.percent).slice(0, -1)) >= before);
  // Before a job there is nothing to count but the plan's capabilities; the pure function says the same.
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.equal(page.text(page.elements["stage-line"]), "Stage 2 / 6 · Select scope");
  assert.deepEqual(page.elements.counts.children.map(page.text), [planOf("single").capabilities.length + " capabilities mapped",
    2 * planOf("single").capabilities.length + " public classes and callables"]);
  const words = overview.barWords(expected, view, null, null, catalog);
  assert.equal(words.percent, expected.percent + "%");
  assert.equal(words.counts.length, 4 + (expected.counts.fail ? 1 : 0) + (expected.counts.gap ? 1 : 0));
  // Where the selection left capabilities out, the first count says of how many leaves the kept ones are.
  const some = {...expected, counts: {...expected.counts, leaves: 24, all: 68}};
  assert.equal(overview.barWords(some, view, null, null, catalog).counts[0], "Selected 24 of 68");
  assert.equal(overview.barWords({...some, counts: {...some.counts, all: 24}}, view, null, null, catalog).counts[0], "Selected 24");
  assert.equal(overview.barWords({...some, counts: {...some.counts, all: undefined}}, view, null, null, catalog).counts[0], "Selected 24");
});

test("a pair's main job that waits for its draft job says what the draft job does", async () => {
  // The main job's step is the import, which takes nothing until the draft job is ready: the run page says what the
  // draft job does in the line under its own, and that line is the one the sky says.
  const waiting = () => {
    const view = viewAt("pair", 0);
    const at = recorded.pair.frames.findIndex(frame => frame.view.draft && frame.view.draft.status === "running" && frame.view.job && !frame.view.model.terminal);
    assert.ok(at >= 0, "the replayed pair has a moment with a running draft job");
    const seen = viewAt("pair", at), steps = [...seen.flow.steps.filter(step => step.tool !== "import_draft"),
      {kind: "tool", id: "op-16", tool: "import_draft", stage: "rewrite", actor: "worker", by: "policy", state: "active", status: "running", outcome: "running", detail: {}}];
    return {...view, ...seen, flow: {...seen.flow, steps, focus: {...seen.flow.focus, state: "active", actor: "worker", stage: "rewrite", step: steps.length - 1, what: "import_draft"}}};
  };
  const view = waiting(), draft = flow.draftSentence(view, catalog);
  assert.equal(draft.state, "active");
  assert.match(flow.sentence(view, view.flow, catalog, dashboard.pauseText).text, /Import the draft job/);
  assert.equal(overview.nowText(view, null, catalog), draft.text);
  assert.doesNotMatch(overview.nowText(view, null, catalog), /Import the draft job/);
  // The draft job is ready, or there is none: the main job's own sentence, as on the run page.
  const own = seen => flow.sentence(seen, seen.flow, catalog, dashboard.pauseText, undefined, undefined, dashboard.endedText).text;
  const ready = {...view, draft: {...view.draft, status: "draft_ready"}};
  assert.equal(overview.nowText(ready, null, catalog), own(ready));
  const alone = {...view, draft: undefined};
  assert.equal(overview.nowText(alone, null, catalog), own(alone));
  // On the page.
  const page = await fakePage({view, plan: planOf("pair", "job"), graph: UNAVAILABLE}).start();
  assert.equal(page.text(page.elements.line), draft.text);
  page.api.stop();
});

test("the selection opens on the white cloud and is then laid flat, where the sky moves", async () => {
  // A page whose window animates: its timers are kept, so the test can let the opening's end come.
  const moving = (given = {}) => {
    const page = fakePage({view: viewAt("single", 1), plan: planOf("single"), ...given}), timers = [];
    page.win.requestAnimationFrame = () => 0;
    page.win.setTimeout = (next, wait) => { timers.push({next, wait}); page.next = next; return timers.length; };
    page.win.clearTimeout = () => {};
    page.timers = timers;
    return page;
  };
  const page = await moving().start(), count = planOf("single").capabilities.length;
  assert.equal(viewAt("single", 1).flow.focus.what, "submit");
  // The map first: every capability, white, in space; the selection's controls wait, and the line says what is shown.
  assert.deepEqual([page.api.state().scene, page.last().mode, page.last().keep, page.elements.select.hidden], ["cloud", "3d", null, true]);
  assert.equal(page.last().tree.nodes.filter(node => !node.synthetic).length, count);
  assert.equal(page.text(page.elements.line), "The capability map is complete: " + count + " capabilities");
  assert.equal(page.text(page.elements.state), "Waiting for Submit");
  assert.equal(page.elements.notice.hidden, true);
  // A poll during the opening changes nothing, and starts no second one.
  const opened = page.timers.filter(item => item.wait === overview.OPENING_MS);
  assert.equal(opened.length, 1);
  await page.show();
  assert.deepEqual([page.api.state().scene, page.timers.filter(item => item.wait === overview.OPENING_MS).length], ["cloud", 1]);
  // Its time is over: the same tree is laid flat, with the tick boxes and Submit.
  const before = page.last().tree;
  opened[0].next();
  await settle();
  assert.deepEqual([page.api.state().scene, page.last().mode, page.elements.select.hidden, page.elements.line.hidden], ["select", "2d", false, true]);
  assert.equal(page.last().tree, before, "the flat tree is the cloud's tree: the sky lays it flat, it does not draw another");
  assert.equal(page.last().keep.size, count);
  assert.ok(page.elements.rows.children.length > 0);
  // It does not open twice; after a Submit (a job exists) and back at a selection, it opens again.
  await page.show();
  assert.equal(page.api.state().scene, "select");
  await page.show({view: viewAt("single", 6), plan: planOf("single", "job"), graph: graphAt("single", 6)});
  assert.equal(page.api.state().scene, "kept");
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.deepEqual([page.api.state().scene, page.last().mode], ["cloud", "3d"]);
  page.api.stop();
  // Where the cloud stood on the stage just before (a plan that is there before the review asks), the tree follows at once.
  const calm = viewAt("single", 1);
  calm.flow.focus = {...calm.flow.focus, state: "active", what: "review"};
  const after = await moving({view: calm}).start();
  assert.equal(after.api.state().scene, "cloud");
  await after.show({view: viewAt("single", 1)});
  assert.deepEqual([after.api.state().scene, after.last().mode, after.timers.filter(item => item.wait === overview.OPENING_MS).length], ["select", "2d", 0]);
  after.api.stop();
  // A sky that is drawn still, a window that cannot animate, a reader who asked for less motion: the tree stands from the start.
  const still = await moving({search: "?freeze=3"}).start();
  assert.equal(still.api.state().scene, "select");
  const plain = await fakePage({view: viewAt("single", 1), plan: planOf("single")}).start();
  assert.equal(plain.api.state().scene, "select");
  const quiet = moving();
  quiet.win.matchMedia = () => ({matches: true});
  assert.equal((await quiet.start()).api.state().scene, "select");
  still.api.stop(); plain.api.stop(); quiet.api.stop();
  // In Chinese.
  const zh = await moving({lang: "zh-CN"}).start();
  assert.equal(zh.text(zh.elements.line), "功能图分析完成：共 " + count + " 个能力");
  zh.api.stop();
});

test("while the repository is mapped the line names the step furthest on", () => {
  const mapping = statuses => ({stages: {discover: {status: "active", steps: Object.entries(statuses).map(([id, status]) => ({id, status}))}}});
  const said = statuses => overview.sceneLine({name: "mapping"}, mapping(statuses), null, {counts: {}, stage: {n: 1}}, null, catalog).text;
  const ids = dashboard.DISCOVER_STEPS.map(step => step.id);
  assert.match(said({[ids[0]]: "active"}), /^Mapping the repository · step 1 of 9: /);
  // Two steps run at once (the first is made again while the fourth runs): the fourth is where the discovery is.
  assert.match(said({[ids[0]]: "active", [ids[1]]: "done", [ids[2]]: "done", [ids[3]]: "active"}), /^Mapping the repository · step 4 of 9: /);
  assert.equal(said({[ids[0]]: "done"}), "Mapping the repository");
  assert.equal(said({unknown: "active"}), "Mapping the repository");
});

test("a job whose plan and function graph cannot be read: the sky says why it is empty", async () => {
  const gone = () => page.reply(503, undefined), page = await fakePage({view: viewAt("single", 22), plan: planOf("single", "job"), graph: graphAt("single", 22)}).start();
  const note = page.elements.void;
  assert.equal(note.hidden, true, "a tree to draw: nothing to say");
  const empty = await fakePage({view: viewAt("single", 22), plan: gone, graph: gone}).start(), told = empty.elements.void;
  assert.equal(empty.api.state().scene, "kept");
  assert.equal(told.hidden, false);
  assert.match(empty.text(told), /^This run's function graph cannot be read right now.*The detailed page shows the run step by step\.Open detailed progress$/);
  assert.equal(empty.find(told, node => node.tag === "a").href, "/detail");
  assert.equal((empty.last().tree || {nodes: []}).nodes.length, 0);
  // The bar and the sentence of what the job does are there as ever.
  assert.match(empty.text(empty.elements.percent), /^\d+%$/);
  assert.equal(empty.elements.line.hidden, false);
  // Once an answer comes the note goes; while the repository is still mapped there is nothing to explain.
  await empty.show({plan: planOf("single", "job"), graph: graphAt("single", 22)});
  assert.equal(told.hidden, true);
  const early = await fakePage({view: viewAt("single", 0), plan: gone, graph: gone}).start();
  assert.deepEqual([early.api.state().scene, early.elements.void.hidden], ["mapping", true]);
  early.api.stop();
  // The same after the run ended, and in Chinese.
  const ended = await fakePage({view: viewAt("single", 51), plan: gone, graph: gone, lang: "zh-CN"}).start();
  assert.equal(ended.elements.void.hidden, false);
  assert.match(ended.text(ended.elements.void), /读不到这次运行的功能图/);
  page.api.stop(); empty.api.stop(); ended.api.stop();
});

test("an unattended run never asks: no selection, no notice, in any of its frames", async () => {
  const page = await fakePage({view: viewAt("single", 0)}).start();
  for (const id of ["single", "pair"]) {
    for (let frame = 0; frame < recorded[id].frames.length; frame += 3) {
      const view = viewAt(id, frame);
      if (view.review) view.review.unattended = true;
      await page.show({view, plan: view.review ? planOf(id, view.job ? "job" : "review") : UNAVAILABLE, graph: graphAt(id, frame)});
      assert.notEqual(page.api.state().scene, "select", id + " " + frame);
      assert.equal(page.elements.select.hidden, true, id + " " + frame);
      assert.equal(page.elements.notice.hidden, true, id + " " + frame);
      assert.equal(page.document.getElementById("rows").children.length, 0);
    }
  }
  // The same frame of a run somebody attends asks.
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.equal(page.api.state().scene, "select");
});

test("ticking, the presets and the request are the selection page's own", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const index = groups.createIndex(FULL.capabilities), choice = () => page.api.state().choice;
  let requested = {mode: "rewrite", scopePolicy: "explicit", retainPercent: 50, locked: [], excluded: []};
  const kept = () => planner.planCapabilities(FULL, requested).selection.kept;
  const button = label => page.find(page.elements.select, node => node.tag === "button" && page.text(node) === label);
  assert.deepEqual([...page.last().keep].sort(), kept());
  // What the core needs cannot be left out: a lock, and the box does not take a click.
  assert.deepEqual(["Core", "Extra"].map(label => [page.row(label).children[0].disabled, page.row(label).classList.contains("locked")]), [[true, true], [false, false]]);
  // Unticking a branch: what progressive-graph.selectGroup gives over the whole plan.
  const tick = (label, id, keep) => {
    const made = groups.selectGroup(FULL, index, requested, id, keep, planner);
    requested = {...requested, locked: made.locked, excluded: made.excluded};
    const box = page.row(label).children[0];
    box.checked = keep; box.fire("change");
    assert.deepEqual(choice().requested(), {locked: requested.locked, excluded: requested.excluded}, label);
    assert.deepEqual([...page.last().keep].sort(), kept(), label);
  };
  tick("Extra", "extra", false);
  // A branch that a kept capability outside it needs stays, as on the selection page; with that one left out it goes.
  assert.equal(page.row("Input and output").children[0].disabled, true);
  tick("Command line", "cli", false);
  assert.equal(page.row("Input and output").children[0].disabled, false);
  tick("Input and output", "io", false);
  assert.deepEqual(requested.excluded, ["cli", "extra", "io"]);
  tick("Write", "io.write", true);
  tick("Extra", "extra", true);
  assert.deepEqual(requested.excluded, ["cli"]);
  assert.match(page.text(page.elements.select), /Selected 6 of 7 · their own code 500 of 600 tokens · Custom selection/);
  // The presets, by the selection page's names.
  for (const [label, preset] of [["Core features", "core"], ["All features", "all"]]) {
    requested = {...requested, ...planner.scopePreset(FULL, preset)};
    button(label).fire("click");
    assert.deepEqual(choice().requested(), {locked: requested.locked, excluded: requested.excluded}, preset);
    assert.deepEqual([...page.last().keep].sort(), kept(), preset);
    assert.equal(button(label).attrs["aria-pressed"], "true");
  }
  assert.match(page.text(page.elements.select), /Selected 7 of 7 · their own code 600 of 600 tokens · All features/);
  // The number is said for what it is: the capabilities' own files, not the selection page's estimate.
  assert.match(page.find(page.elements.select, node => node.className === "ov-kept").title, /own files, added up.*The selection page's estimate for the rewrite is on the detailed page\.$/);
  button("Core features").fire("click");
  requested = {...requested, ...planner.scopePreset(FULL, "core")};
  assert.deepEqual(requested.excluded, ["cli", "extra", "io", "io.read", "io.write"]);
  // Submit: the selection page's request, with its key.
  const submit = page.find(page.elements.select, node => node.attrs && node.id === "submit-button");
  assert.equal(page.text(submit), "Submit & start");
  submit.fire("click");
  await settle();
  assert.equal(page.sent.length, 1);
  assert.equal(page.sent[0].url, "/api/jobs");
  assert.deepEqual(page.sent[0].body, {schema_version: 3, manifest_sha256: DIGEST, retain_percent: 50, locked: [], excluded: requested.excluded,
    operation_contract_digest: CONTRACT});
  assert.match(page.sent[0].headers["Idempotency-Key"], /^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$/);
  // The job appears: the page goes on by itself.
  const running = viewAt("single", 6);
  await page.show({view: running, plan: planAnswer({...FULL, excluded: requested.excluded}, "job"), graph: UNAVAILABLE});
  assert.equal(page.api.state().scene, "kept");
  assert.equal(page.elements.select.hidden, true);
  // Until the function graph can be read, what the submitted selection keeps is what is laid out.
  assert.deepEqual([...page.last().states].filter(([, entry]) => entry.state !== "out").map(([id]) => id).sort(), ["core", "root"]);
});

test("a selection the scope check refuses is sent again with a written reason, as on the selection page", async () => {
  const page = fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)});
  page.post = n => n === 1 ? page.reply(422, {code: "scope_check_blocked", message: "The scope check refuses this selection.", scope_check: {}})
    : page.reply(202, {job_id: "job-1", status_url: "/api/jobs/job-1"});
  await page.start();
  const submit = page.find(page.elements.select, node => node.id === "submit-button"), panel = page.find(page.elements.select, node => node.id === "execution-panel");
  submit.fire("click");
  await settle();
  assert.equal(page.text(submit), "Submit with this reason");
  assert.equal(submit.disabled, true);
  assert.equal(panel.hidden, false);
  assert.match(page.text(panel), /The scope check holds this selection back/);
  const field = page.find(panel, node => node.tag === "textarea");
  field.value = "The owner knows."; field.fire("input");
  assert.equal(submit.disabled, false);
  submit.fire("click");
  await settle();
  assert.equal(page.sent.length, 2);
  assert.deepEqual(page.sent[1].body, {...page.sent[0].body, scope_reason: "The owner knows."});
  assert.notEqual(page.sent[1].headers["Idempotency-Key"], page.sent[0].headers["Idempotency-Key"]);
  page.api.stop();
});

test("what the selection page would not let through is not offered here", async () => {
  // A plan shown in part: the rules would be applied to a part of it.
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL, "review", {truncated: true})}).start();
  assert.equal(page.api.state().scene, "cloud");
  assert.equal(page.elements.select.hidden, true);
  assert.match(page.text(page.elements.notice), /^This plan is shown in part here, so the scope cannot be chosen on this page\./);
  // A review that does not serve, a legacy plan, a plan that cannot be read: the detailed page has the selection.
  for (const extra of [{submit_url: null}, {scope_policy: "all"}, {mode: "prune"}, {operation_contract_digest: null}]) {
    await page.show({plan: planAnswer(FULL, "review", extra)});
    assert.equal(page.api.state().scene, "cloud", JSON.stringify(extra));
    assert.match(page.text(page.elements.notice), /^The run waits for your choice of scope\. Choose it on the detailed page\./);
    assert.equal(overview.selectable(page.plan), false);
  }
  await page.show({plan: UNAVAILABLE});
  assert.equal(page.api.state().scene, "mapping");
  assert.equal(page.elements.notice.hidden, false);
});

/* The selection page holds Submit back by understanding-graph.js submitGate over its plan's block and manifest
   (viewer.js). The overview page calls the same function with what /api/plan carries of them. */
const BLOCKS = {
  "no block": {understanding: undefined, manifest: {checks: []}},
  "reviewed, with checks": {understanding: REVIEWED, manifest: {checks: [{name: "tests"}]}},
  "not reviewed": {understanding: {...REVIEWED, review_status: "draft"}, manifest: {checks: [{name: "tests"}]}},
  "no status": {understanding: {}, manifest: {checks: [{name: "tests"}]}},
  "reviewed, no checks": {understanding: REVIEWED, manifest: {checks: []}},
  "reviewed, no manifest": {understanding: REVIEWED, manifest: undefined},
  "an earlier version's": {understanding: {schema_version: 1, review_status: "draft"}, manifest: {checks: []}},
  "another tool's": {understanding: {schema_version: 2, provider: "graphify"}, manifest: {checks: []}},
  "held by the manifest": {understanding: undefined, manifest: {checks: [], understanding: {...REVIEWED, review_status: "draft"}}},
  "not a block": {understanding: [1], manifest: {checks: []}},
};
test("Submit is held back for the plans the selection page holds it back for, in its words", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const seen = new Set();
  for (const [name, held] of Object.entries(BLOCKS)) {
    const full = {...FULL, ...held};
    // What the selection page decides: the block it reads (viewer.js) and its manifest.
    const expected = graphView.submitGate(full.understanding ?? full.manifest?.understanding, full.manifest);
    const answer = planAnswer(full), gate = overview.gateOf(answer);
    assert.deepEqual(gate, expected && {button: expected.button, message: expected.message.replace(overview.GATE_TAIL, "")}, name);
    seen.add(expected ? expected.button : "");
    await page.show({plan: answer});
    assert.equal(page.api.state().scene, "select", name);
    const submit = page.find(page.elements.select, node => node.id === "submit-button"), panel = page.find(page.elements.select, node => node.id === "execution-panel");
    assert.deepEqual([submit.disabled === true, page.text(submit)], [Boolean(expected), expected ? expected.button : "Submit & start"], name);
    submit.fire("click");
    await settle();
    assert.equal(page.sent.length, expected ? 0 : 1, name);
    if (expected) {
      assert.equal(panel.hidden, false, name);
      assert.ok(page.text(panel).startsWith(gate.message), name);
      assert.equal(page.find(panel, node => node.tag === "a").href, "/detail", name);
    }
    page.sent.length = 0;
  }
  assert.deepEqual([...seen].sort(), ["", "Checks needed", "Review needed"]);
  // A page that could not load the selection page's script cannot tell: it holds a plan with a block back.
  assert.deepEqual([overview.gateOf(planAnswer(FULL), {graph: null}).button, overview.gateOf(planAnswer({...FULL, understanding: undefined}), {graph: null})], ["Review needed", null]);
  // An answer without these (a job's, or none) holds nothing back: there is nothing to submit.
  assert.deepEqual([overview.gateOf(planAnswer(FULL, "job")), overview.gateOf(null), overview.gateOf({review: "x"})], [null, null, null]);
  // The words are the ones understanding-graph.js writes today, and the selection page still decides by that function.
  const written = fs.readFileSync(path.join(ASSETS, "understanding-graph.js"), "utf8");
  for (const text of overview.GATE_WORDS) assert.ok(written.includes(text.length > 40 ? text + overview.GATE_TAIL : JSON.stringify(text)), text);
  assert.ok(viewerSource.includes("graphView.submitGate(understanding, original.manifest)"));
  assert.ok(viewerSource.includes("const understanding = original.understanding ?? original.manifest?.understanding;"));
  // In Chinese the gate is said in Chinese.
  await page.api.stop();
  const zh = await fakePage({view: viewAt("single", 1), plan: planAnswer({...FULL, ...BLOCKS["reviewed, no checks"]}), lang: "zh-CN"}).start();
  assert.equal(zh.text(zh.find(zh.elements.select, node => node.id === "submit-button")), overview.ZH["Checks needed"]);
  assert.ok(zh.text(zh.find(zh.elements.select, node => node.id === "execution-panel")).startsWith(overview.ZH[overview.GATE_WORDS[3]]));
});

const CHECKED = {schema_version: 1, operation: "scope_check", mode: "block", status: "checked", index: "read", without_index: {missing: [], reduced: []},
  classes: {kept_uses_removed: {pairs: 2, sites: 5, guarded_pairs: 1}, init_imports_removed_module: {imports: 0}, init_reexports_removed: {pairs: 0},
    runs_at_import: {imports: 0, calls: 0, with_registrations: 0}, undeclared_dependencies: {pairs: 1}, interface_gaps: {symbols: 0, capabilities: 0},
    hints: {pairs: 3, pairs_without_fact: 1}, unreachable_resources: {files: 0, named: 0, named_by_name: 0}, readiness: {status: "not_run"}, bind_missing: {holds: false}},
  blocking: ["kept_uses_removed"]};
test("the notes the selection page shows before Submit are counted beside it, with the way to them", async () => {
  // A reviewed plan with nothing to say: no notes, nothing shown.
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const link = () => page.find(page.elements.select, node => node.tag === "a" && node.className === "ov-notes");
  assert.deepEqual([overview.notesOf(planAnswer(FULL)).count, link().hidden], [0, true]);
  // The scope check: one note for each class the selection page gives a row (scopeSummary), in its words.
  const full = {...FULL, scope_check: CHECKED, warnings: ["A file could not be measured."], limitations: ["Performance claim speed: bench.py.", "Bounded evidence."],
    protected_files: ["a.py", "b.py"], complete: false};
  const rows = graphView.scopeSummary(graphView.scopeCheck(full)).rows;
  assert.equal(rows.length, 3);
  const found = overview.notesOf(planAnswer(full));
  assert.deepEqual(found.notes.filter(note => note.kind === "scope").map(note => [note.text, note.holds]),
    rows.map(row => [row.label + ": " + row.sentence, row.blocks !== ""]));
  assert.deepEqual(found.notes.filter(note => note.kind === "plan").map(note => note.text),
    ["2 unmapped original source files count toward the baseline; review their capability mapping before rewriting.",
      "The inventory of this plan is incomplete: the sizes shown are subtotals of what was measured.",
      "A file could not be measured.", "Performance claim speed: bench.py.", "Bounded evidence."]);
  assert.deepEqual([found.count, found.more], [8, 0]);
  await page.show({plan: planAnswer(full)});
  assert.deepEqual([link().hidden, page.text(link()), link().href, link().classList.contains("holds")], [false, "8 notes", "/detail", true]);
  assert.ok(link().title.startsWith("Notes of the selection page: open the detailed page to read them\n\n· Scope check (Holds a submission back) · Kept files that use left-out files: In 2 pairs of files"));
  assert.match(link().title, /\n\+2 more on the detailed page$/);
  // A review that only reports holds nothing back; a check that could not be made is one note that says so.
  await page.show({plan: planAnswer({...FULL, scope_check: {...CHECKED, mode: "report"}})});
  assert.deepEqual([page.text(link()), link().classList.contains("holds")], ["3 notes", false]);
  assert.deepEqual(overview.notesOf(planAnswer({...FULL, scope_check: {operation: "scope_check", status: "unavailable"}})).notes,
    [{kind: "scope", text: "The scope check could not be made for the selection this page opened with.", holds: false}]);
  // One note; a plan without a structure index, and one whose block an earlier version wrote, say so as on the selection page.
  await page.show({plan: planAnswer({...FULL, limitations: ["Bounded evidence."]})});
  assert.equal(page.text(link()), "1 note");
  assert.deepEqual(overview.notesOf(planAnswer({...FULL, understanding: undefined})).notes.map(note => note.text), [overview.PLAN_NOTES.unbound]);
  assert.deepEqual(overview.notesOf(planAnswer({...FULL, understanding: {schema_version: 1}})).notes.map(note => note.text), [overview.PLAN_NOTES.earlier]);
  // Notes the answer left out are counted; an answer without the review's part, or a malformed one, has none.
  assert.deepEqual(overview.notesOf({review: {...reviewReads(FULL), notes: ["one", 7, null, " "], notes_total: 12}}).count, 1 + 8);
  for (const plan of [null, {}, {review: null}, {review: "x"}, planAnswer(FULL, "job")])
    assert.deepEqual(overview.notesOf(plan), {notes: [], more: 0, count: 0});
  assert.deepEqual(overview.notesOf({review: {scope_check: "x", notes: "y", notes_total: "z", protected_files: -1}}).notes.map(note => note.text), [overview.PLAN_NOTES.unbound]);
  // The sentences this page writes for the selection page are the ones viewer.js writes.
  for (const text of Object.values(overview.PLAN_NOTES)) assert.ok(viewerSource.includes(text.replace("{n}", "")), text);
  // In Chinese: the page's own words are Chinese, the selection page's sentences stay as it writes them.
  const zh = await fakePage({view: viewAt("single", 1), plan: planAnswer(full), lang: "zh-CN"}).start();
  const told = zh.find(zh.elements.select, node => node.tag === "a" && node.className === "ov-notes");
  assert.equal(zh.text(told), "8 条说明");
  assert.ok(told.title.startsWith(overview.ZH["Notes of the selection page: open the detailed page to read them"] + "\n\n· 范围检查 (会拦下提交) · Kept files that use left-out files: In 2 pairs of files"));
});

test("a refusal of the scope check is said in the selection page's words", async () => {
  const refused = {operation: "scope_check", mode: "block", index: "read", classes: {kept_uses_removed: {pairs: 2, sites: 5}, bind_missing: {holds: true}}};
  const page = fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)});
  page.post = () => page.reply(422, {code: "scope_check_blocked", message: "The scope check refuses this selection.", scope_check: refused});
  await page.start();
  page.find(page.elements.select, node => node.id === "submit-button").fire("click");
  await settle();
  const held = graphView.scopeHeld(graphView.scopeCheck({scope_check: refused})), panel = page.text(page.find(page.elements.select, node => node.id === "execution-panel"));
  assert.equal(held.length, 2);
  for (const sentence of held) assert.ok(panel.includes(sentence), sentence);
  assert.ok(viewerSource.includes("describeRefusal: (refused, names) => [...(refused && graphView ? graphView.scopeHeld(graphView.scopeCheck({scope_check: refused})) : []),"));
  page.api.stop();
});

test("a Submit whose kept code names code that it drops is held back, and the page says which capability names what", async () => {
  /* Before: a capability kept as the original's could name code the selection drops (a build script that lists the
     packages of dropped projects); the job started, and its delivery did not install. Now the service holds such a
     Submit back with the scope check's code and says who names what in ids (kept_names); the page says it in its
     own language, with the field for the written reason that starts the selection as it is. */
  for (const [lang, sentence, loose] of [
    ["en", "“Command line” is kept as the original's and names code of Extra, Read, which this selection drops. Kept code is never edited: take its mark off (it is then rewritten for this selection), or select what it names.",
      "A file that is kept as the original's names code of Write, which this selection drops. Kept code is never edited: select what it names."],
    ["zh-CN", "“Command line”被标为保留，但它的代码里写着 Extra、Read 的代码，而这个选择丢弃了它们。保留的代码不会被任何人修改：请去掉它的保留标记（它会随这个选择重写），或者把它指向的能力选回来。",
      "有一个保留的文件里写着 Write 的代码，而这个选择丢弃了它们。保留的代码不会被任何人修改：请把它指向的能力选回来。"]]) {
    const page = fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), lang});
    page.post = n => n === 1 ? page.reply(422, {code: "scope_check_blocked", error: "The scope check refuses this selection: code that is kept as the original's names code this selection drops.",
      kept_names: [{capability: "cli", names: ["extra", "io.read"]}, {capability: null, names: ["io.write"]}, "no entry"]}) : page.reply(202, {job_id: "job-1", status_url: "/api/jobs/job-1"});
    await page.start();
    const button = page.find(page.elements.select, node => node.id === "submit-button"), panel = () => page.find(page.elements.select, node => node.id === "execution-panel");
    button.fire("click");
    await settle();
    const lines = page.all(panel(), node => node.tag === "li").map(page.text);
    assert.deepEqual(lines, [sentence, loose]);
    assert.equal(page.sent.length, 1);
    assert.ok(page.find(panel(), node => node.tag === "textarea"), "the field for the reason is there");
    // With the reason written the same selection is sent again, the reason beside it.
    const field = page.find(panel(), node => node.tag === "textarea");
    field.value = "The command line is installed apart."; field.fire("input");
    button.fire("click");
    await settle();
    assert.deepEqual([page.sent.length, page.sent[1].body.scope_reason], [2, "The command line is installed apart."]);
    page.api.stop();
  }
});

/* The selection page gives a tick box no click when every functional member under it is protected
   (viewer.js: summaryState.protectedCount === summaryState.total), and names the reason in this order:
   a foundation, required by the core, pinned, a necessary dependency of kept capabilities. */
test("the rows that take no click are the selection page's, each for its reason, and no other row", async () => {
  assert.ok(viewerSource.includes("Boolean(summaryState && summaryState.protectedCount === summaryState.total)"));
  assert.ok(viewerSource.includes("return progressive.summarize(planned(), hierarchy, id, current.selection.kept, requested.locked);"));
  const big = planOf("tqdm-3"), small = {...FULL, locked: ["extra"]};  // a real plan (tqdm: 28 capabilities, 45 dependencies) and a small one with a pin
  for (const [name, answer, full] of [["small", planAnswer(small), small], ["recorded", big, overview.plannerPlan(big)]]) {
    const page = await fakePage({view: viewAt("single", 1), plan: answer}).start();
    const index = groups.createIndex(full.capabilities), choice = page.api.state().choice, ids = full.capabilities.map(node => node.id);
    const check = step => {
      const requested = choice.requested(), kept = [...choice.kept()];
      const expected = ids.filter(id => { const found = groups.summarize(full, index, id, kept, requested.locked); return found.total > 0 && found.protectedCount === found.total; });
      const locked = page.elements.rows.children.filter(row => row.classList.contains("locked")).map(row => row.dataset.capability);
      const disabled = page.elements.rows.children.filter(row => row.children[0].disabled).map(row => row.dataset.capability);
      assert.deepEqual(locked.sort(), [...expected].sort(), name + " " + step);
      assert.deepEqual(disabled.sort(), [...expected].sort(), name + " " + step);
      for (const row of page.elements.rows.children) {
        const id = row.dataset.capability, why = choice.why(id);
        assert.equal(Boolean(why), expected.includes(id), id);
        assert.deepEqual([row.children[0].title, row.children[2].title], [overview.lockWords(why), overview.lockWords(why)], id);
        if (!why) continue;
        // The reason, in the selection page's order.
        const node = full.capabilities.find(item => item.id === id), users = full.capabilities.filter(item => kept.includes(item.id) && (item.depends_on || []).includes(id));
        assert.equal(why.kind, node.required ? "foundation" : choice.core.has(id) ? "core" : requested.locked.includes(id) ? "pinned" : users.length ? "needed" : "group", id);
        if (why.kind === "needed") assert.deepEqual(why.users, users.map(item => item.label), id);
      }
      return expected;
    };
    const open = check("as opened");
    assert.ok(open.length > 0 && open.length < ids.length, name);
    const button = label => page.find(page.elements.select, node => node.tag === "button" && page.text(node) === label);
    button("Core features").fire("click");
    check("core");
    button("All features").fire("click");
    const all = check("all");
    // Leaving out what nothing holds frees what only it needed.
    const free = page.elements.rows.children.find(row => !row.children[0].disabled);
    if (free) { free.children[0].checked = false; free.children[0].fire("change"); assert.ok(check("one left out").length <= all.length, name); }
    page.api.stop();
  }
  // The reasons in words.
  const choice = overview.chooser(planAnswer({...FULL, locked: ["extra"]}));
  assert.deepEqual(["core", "io.read", "extra", "cli", "root"].map(id => choice.why(id)),
    [{kind: "foundation"}, {kind: "needed", users: ["Write"]}, {kind: "pinned"}, null, null]);
  assert.equal(overview.lockWords(choice.why("io.read")), "Needed by selected capabilities: Write. Untick those first.");
  assert.equal(overview.lockWords({kind: "needed", users: ["a", "b", "c", "d", "e", "f"]}), "Needed by selected capabilities: a, b, c, d, +2 more. Untick those first.");
  assert.equal(overview.lockWords(null), "");
});

/* The flat tree: run-sky.js lays it out (layout2d: an outline in columns, each row a box) and the page writes one
   row over each box. The stand-in sky lays the tree out with that function for a canvas of 800 x 400. */
const placeOf = node => (/translate\((-?\d+)px,(-?\d+)px\)/.exec(node.style.transform || "") || []).slice(1).map(Number);
test("the selection's rows are written from the layout's row boxes, in the order they are read", async () => {
  const plan = planOf("tqdm-3"), page = await fakePage({view: viewAt("single", 1), plan, size: [800, 400], boxes: MIDDLE}).start();
  // The scene starts from the layout's own folds: none is given, and the layout says which groups it shut.
  assert.equal(page.last().mode, "2d");
  assert.equal(page.last().collapsed, null);
  assert.deepEqual(page.last().pad, {top: 84, right: 20, bottom: 14, left: 20});
  const flat = page.sky.flat(), byId = new Map(flat.rows.map(row => [row.id, row]));
  assert.deepEqual(flat.collapsed, ["frontends", "integrations", "notifications"]);
  assert.equal(page.elements.tree.classList.contains("on"), true);
  // A row for every capability; the ones under a shut group have no box and are not shown.
  const rows = page.elements.rows.children;
  assert.equal(rows.length, plan.capabilities.length);
  assert.deepEqual(rows.filter(row => !row.hidden).map(row => row.dataset.capability), flat.rows.map(row => row.id), "shown, in reading order");
  assert.ok(rows.filter(row => row.hidden).length > 0 && rows.filter(row => row.hidden).every(row => !byId.has(row.dataset.capability)));
  // Each row stands on its box (the layer starts under the selection's controls) and is as wide; its anatomy is the layout's.
  for (const row of rows.filter(item => !item.hidden)) {
    const box = byId.get(row.dataset.capability);
    assert.deepEqual(placeOf(row), [Math.round(box.x), Math.round(box.y)], row.dataset.capability);
    assert.equal(row.style.width, Math.round(box.w) + "px");
    assert.equal(row.tag, "label", "the whole row is the tick box's label");
    assert.equal(row.htmlFor, row.children[0].id);
  }
  assert.deepEqual(["--row", "--lead", "--box", "--type"].map(name => page.elements.tree.style[name]), [flat.row + "px", flat.lead + "px", flat.box + "px", flat.type + "px"]);
  // A group: a fold mark that says what a click does, and how many capabilities it holds, brighter while it is shut.
  const group = id => rows.find(row => row.dataset.capability === id), parts = row => ({box: row.children[0], name: row.children[1], lock: row.children[2], fold: row.children[3], count: row.children[4]});
  const shut = parts(group("frontends")), open = parts(group("development")), leafRow = rows.find(row => !row.hidden && row.children.length === 4);
  assert.deepEqual([shut.fold.attrs["aria-expanded"], shut.fold.attrs["aria-label"], group("frontends").classList.contains("shut"), page.text(shut.count)],
    ["false", "Show what is under " + page.text(shut.name), true, "5"]);
  assert.deepEqual([open.fold.attrs["aria-expanded"], open.fold.attrs["aria-label"], group("development").classList.contains("shut"), page.text(open.count)],
    ["true", "Hide what is under " + page.text(open.name), false, "3"]);
  assert.ok(leafRow && leafRow.children[3].className === "ov-keep", "a leaf has a box, a name, a lock and the mark of what is kept as the original's, and no fold mark");
  assert.match(group("tqdm").className, /\broot\b/);
  // The tick of a group whose members are hidden still stands for them.
  assert.equal(shut.box.checked, true);
  page.api.stop();
});

test("a group opens and shuts in place, from the layout's own folds; what the owner opened is remembered", async () => {
  const store = fakeStorage({"nanolize.overview.folds": JSON.stringify({old: ["x"]})});
  const plan = planOf("tqdm-3"), page = await fakePage({view: viewAt("single", 1), plan, size: [800, 400], boxes: MIDDLE, storage: store}).start();
  const row = id => page.elements.rows.children.find(item => item.dataset.capability === id), fold = id => row(id).children[3];
  const kept = () => JSON.parse(store.held["nanolize.overview.folds"]);
  assert.equal(store.writes, 0, "nothing is kept until the owner opens or shuts a group");
  const shown = () => page.elements.rows.children.filter(item => !item.hidden).map(item => item.dataset.capability);
  const before = shown();
  // Opening one group: the others the layout shut stay shut, and what came before the group stays where it was
  // (the group itself may go to the head of the next column, since it is not split).
  const places = Object.fromEntries(before.slice(0, before.indexOf("frontends")).map(id => [id, placeOf(row(id))]));
  assert.ok(Object.keys(places).length >= 3);
  fold("frontends").fire("click", {preventDefault() {}});
  assert.deepEqual([...page.last().collapsed].sort(), ["integrations", "notifications"]);
  assert.deepEqual([kept()[DIGEST].slice().sort(), kept().old], [["integrations", "notifications"], ["x"]], "kept in the browser by the plan's digest, beside other plans'");
  assert.equal(shown().length, before.length + 5);
  assert.deepEqual([fold("frontends").attrs["aria-expanded"], row("frontends").classList.contains("shut")], ["true", false]);
  for (const [id, at] of Object.entries(places)) assert.deepEqual(placeOf(row(id)), at, id + " did not move");
  assert.deepEqual(shown(), page.sky.flat().rows.map(item => item.id), "still in reading order");
  // Shutting a group the layout left open, and opening everything: an empty set is obeyed as given.
  fold("development").fire("click", {preventDefault() {}});
  assert.deepEqual([...page.last().collapsed].sort(), ["development", "integrations", "notifications"]);
  for (const id of ["development", "integrations", "notifications"]) fold(id).fire("click", {preventDefault() {}});
  assert.deepEqual([page.last().collapsed instanceof Set, page.last().collapsed.size, shown().length], [true, 0, plan.capabilities.length]);
  // A tick does not fold anything back.
  const box = row("frontends").children[0];
  box.checked = false; box.fire("change");
  assert.equal(page.last().collapsed.size, 0);
  // The job starts and the page comes back to the same plan (a replay that goes back): the tree is as it was left.
  await page.show({view: viewAt("single", 6), plan: planOf("tqdm-3", "job"), graph: UNAVAILABLE});
  assert.equal(page.elements.rows.children.length, 0);
  await page.show({view: viewAt("single", 1), plan});
  assert.deepEqual([page.last().collapsed instanceof Set, page.last().collapsed.size], [true, 0]);
  // Another plan starts from its own layout's folds again.
  await page.show({plan: {...planOf("tqdm-3"), manifest_sha256: "b".repeat(64)}});
  assert.equal(page.last().collapsed, null);
  page.api.stop();
  assert.deepEqual(kept()[DIGEST], [], "everything open is kept as that");
});

test("the folds the owner left are there after a reload, and a browser that refuses storage changes nothing", async () => {
  const plan = planOf("tqdm-3"), start = storage => fakePage({view: viewAt("single", 1), plan, size: [800, 400], boxes: MIDDLE, storage}).start();
  const fold = (page, id) => page.elements.rows.children.find(item => item.dataset.capability === id).children[3];
  const store = fakeStorage(), first = await start(store);
  fold(first, "frontends").fire("click", {preventDefault() {}});
  fold(first, "development").fire("click", {preventDefault() {}});
  const left = [...first.last().collapsed].sort();
  assert.deepEqual(left, ["development", "integrations", "notifications"]);
  first.api.stop();
  // A reload: a new page over the same storage starts from what was left, not from the layout's own folds.
  const again = await start(store);
  assert.deepEqual([...again.last().collapsed].sort(), left);
  assert.equal(again.elements.rows.children.find(item => item.dataset.capability === "development").classList.contains("shut"), true);
  again.api.stop();
  // What is kept is the plan's: another plan starts from its layout; ids the plan does not have, or that are no group, are dropped.
  const other = await fakePage({view: viewAt("single", 1), plan: {...plan, manifest_sha256: "b".repeat(64)}, size: [800, 400], boxes: MIDDLE, storage: store}).start();
  assert.equal(other.last().collapsed, null);
  other.api.stop();
  const leaf = plan.capabilities.find(item => !plan.capabilities.some(kid => kid.parent === item.id)).id;
  const odd = await start(fakeStorage({"nanolize.overview.folds": JSON.stringify({[DIGEST]: ["frontends", "no-such-id", leaf, 7, null]})}));
  assert.deepEqual([...odd.last().collapsed], ["frontends"]);
  odd.api.stop();
  // Storage that throws, that holds something else, or that is not there: the layout's own folds, and a click still folds.
  const refusing = {getItem() { throw new Error("denied"); }, setItem() { throw new Error("denied"); }};
  for (const storage of [refusing, fakeStorage({"nanolize.overview.folds": "not json"}), fakeStorage({"nanolize.overview.folds": "[1,2]"}),
    fakeStorage({"nanolize.overview.folds": JSON.stringify({[DIGEST]: "frontends"})}), null, undefined]) {
    const page = await start(storage);
    assert.equal(page.last().collapsed, null);
    fold(page, "frontends").fire("click", {preventDefault() {}});
    assert.deepEqual([...page.last().collapsed].sort(), ["integrations", "notifications"]);
    page.api.stop();
  }
  // No more than eight plans are kept: the oldest goes.
  const full = fakeStorage({"nanolize.overview.folds": JSON.stringify(Object.fromEntries(Array.from({length: 8}, (_, n) => ["plan" + n, ["g"]])))});
  const page = await start(full);
  fold(page, "frontends").fire("click", {preventDefault() {}});
  assert.deepEqual(Object.keys(JSON.parse(full.held["nanolize.overview.folds"])), [...Array.from({length: 7}, (_, n) => "plan" + (n + 1)), DIGEST]);
  page.api.stop();
});

test("the keyboard walks the rows in order: Space ticks, Enter and the arrows open and shut a group", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), size: [800, 400]}).start();
  const row = id => page.elements.rows.children.find(item => item.dataset.capability === id), order = page.sky.flat().rows.map(item => item.id);
  const key = (id, name) => { let stopped = false; row(id).fire("keydown", {key: name, preventDefault() { stopped = true; }}); return stopped; };
  const shut = id => row(id).classList.contains("shut");
  // One stop for each row: its tick box (Space ticks it, as a box does), or the row itself where the box takes no
  // click, so that a locked row is still reached; the fold mark is the pointer's.
  for (const id of order) {
    const locked = row(id).children[0].disabled === true;
    assert.equal(row(id).attrs.tabindex, locked ? "0" : undefined, id);
    if (row(id).children[3]) assert.equal(row(id).children[3].attrs.tabindex, "-1", id);
  }
  assert.deepEqual([row("core").children[0].disabled, row("extra").children[0].disabled], [true, false]);
  // Enter shuts and opens; the left arrow shuts an open group and the right arrow opens a shut one, and neither does more.
  assert.deepEqual([key("io", "Enter"), shut("io")], [true, true]);
  assert.deepEqual([...page.last().collapsed], ["io"]);
  assert.deepEqual([key("io", "ArrowLeft"), shut("io")], [false, true]);
  assert.deepEqual([key("io", "ArrowRight"), shut("io")], [true, false]);
  assert.deepEqual([key("io", "ArrowRight"), shut("io")], [false, false]);
  assert.deepEqual([key("io", "ArrowLeft"), shut("io")], [true, true]);
  assert.deepEqual([key("io", "Enter"), shut("io")], [true, false]);
  // On a leaf Enter does nothing (and submits nothing); the arrows up and down go to the row before and after.
  const sets = page.sky.sets.length;
  assert.equal(key("extra", "Enter"), true);
  assert.equal(page.sky.sets.length, sets);
  const at = order.indexOf("io"), stop = id => row(id).children[0].disabled ? row(id) : row(id).children[0];
  key("io", "ArrowDown");
  assert.equal(page.focused.pop(), stop(order[at + 1]));
  key("io", "ArrowUp");
  assert.equal(page.focused.pop(), stop(order[at - 1]));
  assert.notEqual(stop(order[at + 1]) === row(order[at + 1]), stop("extra") === row("extra"), "one of the two is locked, the other is not");
  assert.equal(key(order[order.length - 1], "ArrowDown"), true);
  assert.equal(page.focused.length, 0, "the last row has no next");
  // Space on a row whose box takes no click says why; on any other row it is left to the box.
  assert.equal(key("core", " "), true);
  assert.equal(page.text(page.find(page.elements.select, node => node.className === "ov-said")), "Foundation: it is selected in every scope.");
  assert.equal(key("extra", " "), false);
  // A row that takes the focus is marked in the sky and brought onto the stage when it is under a bar.
  row("extra").fire("focusin");
  assert.equal(page.sky.focused, "extra");
  row("extra").fire("focusout");
  assert.equal(page.sky.focused, null);
  page.api.stop();
  const tall = await fakePage({view: viewAt("single", 1), plan: planOf("tqdm-3"), size: [800, 400], boxes: {sky: [0, 0, 800, 400], stage: [0, 0, 800, 400]}}).start();
  for (const item of tall.elements.rows.children.filter(node => node.classList.contains("shut"))) item.children[3].fire("click", {preventDefault() {}});
  const rows = tall.sky.flat().rows, low = rows.reduce((found, item) => item.y > found.y ? item : found, rows[0]);
  assert.ok(low.y + low.h > 400, "a row lies under the foot of the stage");
  tall.elements.rows.children.find(item => item.dataset.capability === low.id).fire("focusin");
  assert.equal(tall.sky.scrolled, low.y + low.h - 392);
  tall.api.stop();
});

test("captions of groups that run on, the project's name over several roots, and what goes on below", async () => {
  // A flat group of 60 on a short stage runs on into the next columns under a caption, and below the stage.
  const many = {...FULL, capabilities: [FULL.capabilities[0], ...Array.from({length: 60}, (_, n) => ({id: "leaf" + n, label: "Leaf " + n, parent: "root", required: n === 0, depends_on: [], files: ["f" + n]}))]};
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(many), size: [800, 400], boxes: {sky: [0, 0, 800, 460], stage: [0, 60, 800, 340]}}).start();
  const flat = page.sky.flat(), below = flat.rows.filter(row => row.y + row.h / 2 > 400).length;
  assert.ok(below > 0);
  assert.deepEqual([page.elements.more.hidden, page.text(page.elements.more)], [false, below + " more below"]);
  // The canvas lies under the bars: the scene is fitted between them, no name is written under one, and the rows
  // stand in the stage (60 px lower than the canvas's corner) at the boxes the sky gives from that corner.
  assert.deepEqual([page.last().pad.top, page.last().pad.bottom, page.last().inset], [60 + 84, 60 + 14, {top: 60, right: 0, bottom: 60, left: 0}]);
  const first = page.elements.rows.children[0], box = flat.rows[0];
  assert.deepEqual(placeOf(first), [Math.round(box.x), Math.round(box.y - 60)]);
  // The cue brings the rest up, and says how many are still below.
  page.elements.more.fire("click");
  assert.ok(page.sky.scrolled >= 120);
  page.sky.heard.move();
  const left = page.sky.flat().rows.filter(row => row.y + row.h / 2 > 400).length;
  assert.ok(left < below);
  assert.deepEqual([page.elements.more.hidden, page.text(page.elements.more)], left ? [false, left + " more below"] : [true, below + " more below"]);
  assert.deepEqual(placeOf(page.elements.rows.children[0]), [Math.round(box.x), Math.round(box.y - 60 - page.sky.scrolled)]);
  // In space nothing is below.
  await page.show({view: viewAt("single", 6), plan: planAnswer(many, "job"), graph: UNAVAILABLE});
  assert.equal(page.elements.more.hidden, true);
  page.api.stop();
  // A group taller than a column goes on in the next one under a caption that names it: written, not a row.
  const deep = {...FULL, capabilities: [FULL.capabilities[0], {id: "big", label: "Big group", parent: "root", required: false, depends_on: [], files: []},
    ...Array.from({length: 8}, (_, g) => ({id: "g" + g, label: "Part " + g, parent: "big", required: false, depends_on: [], files: []})),
    ...Array.from({length: 48}, (_, n) => ({id: "x" + n, label: "Leaf " + n, parent: "g" + (n % 8), required: n === 0, depends_on: [], files: ["f" + n]}))]};
  const wide = await fakePage({view: viewAt("single", 1), plan: planAnswer(deep), size: [1400, 500]}).start();
  for (const item of wide.elements.rows.children.filter(row => row.classList.contains("shut"))) item.children[3].fire("click", {preventDefault() {}});
  const laid = wide.sky.flat();
  assert.ok(laid.continued.length > 0, "the opened group runs on");
  assert.deepEqual(wide.elements.captions.children.map(wide.text), laid.continued.map(item => deep.capabilities.find(cap => cap.id === item.of).label + ", continued"));
  assert.deepEqual(wide.elements.captions.children.map(placeOf), laid.continued.map(item => [Math.round(item.x), Math.round(item.y)]));
  assert.equal(wide.elements.rows.children.length, deep.capabilities.length, "a caption is no row");
  wide.api.stop();
  // Several roots: the sky hangs them from one made-up root, which is no capability. Its row is the project's name.
  const roots = {...FULL, name: "forest", capabilities: FULL.capabilities.slice(1).map(item => ({...item, parent: item.parent === "root" ? null : item.parent}))};
  const forest = await fakePage({view: viewAt("single", 1), plan: planAnswer(roots), size: [800, 400]}).start();
  assert.equal(forest.elements.rows.children.length, roots.capabilities.length);
  assert.deepEqual(forest.elements.captions.children.map(node => [forest.text(node), node.className]), [["forest", "ov-caption project"]]);
  forest.api.stop();
});

test("the card of a row stands in the column the tree keeps free, and on a narrower stage it is a sheet clear of the row", async () => {
  const plan = planOf("tqdm-3"), page = await fakePage({view: viewAt("single", 1), plan, size: [1200, 700]}).start();
  const card = page.document.getElementById("card"), flat = page.sky.flat(), spot = () => [parseInt(card.style.left, 10), parseInt(card.style.top, 10)];
  // A wide stage: the tree is laid out left of a column 300 px wide, and the card stands in that column for every
  // row, so it lies over no row at all. With nothing in hand the column says what it is for.
  assert.equal(page.last().pad.right, 28 + 300);
  assert.equal(page.document.body.classList.contains("sided"), true);
  assert.deepEqual([card.hidden, card.classList.contains("idle"), card.classList.contains("docked"), spot()], [false, true, true, [1200 - 28 - 300, 8]]);
  assert.match(page.text(card), /^Point at a capability/);
  for (const row of flat.rows) {
    page.sky.heard.hover({id: row.id, x: row.x + flat.lead + flat.box / 2, y: row.y + row.h / 2});
    assert.deepEqual([card.hidden, card.classList.contains("docked"), card.classList.contains("sheet"), card.classList.contains("idle")], [false, true, false, false], row.id);
    assert.deepEqual(spot(), [1200 - 28 - 300, 8], row.id + ": the same place for every row");
    assert.ok(row.x + row.w <= spot()[0] - 10, row.id + ": the row ends before the column, at " + Math.round(row.x + row.w));
    assert.ok(page.text(card).startsWith(plan.capabilities.find(item => item.id === row.id).label));
  }
  // What follows a Submit stands at the head of that column, and the card under it; it leaves the card its room.
  const panel = page.find(page.elements.select, node => node.id === "execution-panel");
  panel.hidden = false; panel.offsetHeight = 140;
  await page.show();
  page.sky.heard.hover({id: flat.rows[3].id, x: 0, y: 0});
  assert.deepEqual(spot(), [1200 - 28 - 300, 8 + 140 + 10]);
  assert.deepEqual([panel.style.maxHeight, card.style.maxHeight], [700 - 250 + "px", 700 - (8 + 140 + 10) - 8 + "px"], "the panel leaves the card its room, and the card ends with the stage");
  // The pointer leaves: the column is idle again. In space the card is beside the star and goes with the pointer.
  page.sky.heard.hover({id: null});
  assert.deepEqual([card.hidden, card.classList.contains("idle")], [false, true]);
  await page.show({view: viewAt("single", 22), plan: planOf("tqdm-3", "job"), graph: graphAt("single", 22)});
  assert.deepEqual([card.hidden, page.document.body.classList.contains("sided"), page.last().pad.right], [true, false, 28]);
  page.sky.heard.hover({id: "tqdm", x: 300, y: 200});
  assert.deepEqual([card.hidden, card.classList.contains("docked"), card.classList.contains("sheet")], [false, false, false]);
  page.api.stop();
  // A stage between a phone's and a wide one's: no column; the card is a sheet in the half of the stage the row is not in.
  const middle = await fakePage({view: viewAt("single", 1), plan, size: [800, 400], boxes: MIDDLE}).start();
  const mid = middle.sky.flat().rows, slip = middle.document.getElementById("card");
  assert.deepEqual([slip.hidden, middle.document.body.classList.contains("sided"), middle.last().pad.right], [true, false, 20]);
  for (const row of mid) {
    middle.sky.heard.hover({id: row.id, x: row.x + 30, y: row.y + row.h / 2});
    const top = parseInt(slip.style.top, 10), upper = row.y + row.h / 2 <= (8 + 400) / 2;
    assert.deepEqual([slip.classList.contains("sheet"), top], [true, upper ? 400 - 180 - 8 : 8], row.id);
    assert.ok(upper ? row.y + row.h <= top : row.y >= top + 180, row.id + ": the sheet is clear of the row");
  }
  middle.api.stop();
  // A phone: a sheet across the foot of the stage; across its head when the row is at the foot.
  const phone = await fakePage({view: viewAt("single", 1), plan, size: [400, 700], boxes: {sky: [0, 0, 400, 700], stage: [0, 0, 400, 700]}}).start();
  const rows = phone.sky.flat().rows, sheet = phone.document.getElementById("card"), high = rows[1], low = rows.find(row => row.y > 560 && row.y + row.h < 700);
  phone.sky.heard.hover({id: high.id, x: high.x + 30, y: high.y + 20});
  assert.deepEqual([sheet.classList.contains("sheet"), sheet.style.left, sheet.style.top], [true, "8px", 700 - 180 - 8 + "px"]);
  assert.ok(low, "a row at the foot of the stage");
  phone.sky.heard.hover({id: low.id, x: low.x + 30, y: low.y + 20});
  assert.deepEqual([sheet.style.left, sheet.style.top], ["8px", "8px"]);
  // In space on a phone: the same sheet, away from the star.
  await phone.show({view: viewAt("single", 22), plan: planOf("tqdm-3", "job"), graph: graphAt("single", 22)});
  phone.sky.heard.hover({id: "tqdm", x: 200, y: 120});
  // (at the foot it stands over the line of what the run does now, not on it: 28 px and the line's height)
  assert.deepEqual([sheet.classList.contains("sheet"), sheet.style.top], [true, 700 - 180 - 8 - 28 + "px"]);
  phone.sky.heard.hover({id: "tqdm", x: 200, y: 600});
  assert.equal(sheet.style.top, "8px");
  phone.api.stop();
});

test("under the sky a job at work says what it does now, in the run page's own sentence, and the sky keeps clear of the line", async () => {
  const page = await fakePage({view: viewAt("single", 0)}).start(), line = page.elements.line;
  const said = view => flow.sentence(view, view.flow, catalog, dashboard.pauseText, undefined, undefined, dashboard.endedText).text;
  let seen = 0;
  for (const id of ["single", "parallel", "pair", "run-1"]) for (let frame = 0; frame < recorded[id].frames.length; frame += 3) {
    const view = viewAt(id, frame);
    if (!view.job || view.model.terminal) continue;
    await page.show({view, plan: planOf(id, "job"), graph: graphAt(id, frame)});
    const waits = view.flow.focus.state === "attention" || view.job.status === "paused";
    assert.equal(page.api.state().scene, "kept", id + " " + frame);
    // A job that waits for its owner says so in the notice; any other says what it does, word for word as the run page.
    assert.deepEqual([line.hidden, line.hidden ? "" : page.text(line)], waits ? [true, ""] : [false, said(view)], id + " " + frame);
    if (!waits) { assert.ok(said(view).length > 8 && line.className.startsWith("ov-line s-kept")); seen += 1; }
  }
  assert.ok(seen > 30);
  assert.equal(overview.nowText(viewAt("single", 20), null, catalog), said(viewAt("single", 20)));
  assert.equal(overview.nowText({}, {flow: {}}, catalog), "", "a page without that function says nothing of its own");
  // The line's room: the scene is fitted above it and no name is written under it, however tall a narrow window makes it.
  const view = viewAt("single", 20), room = () => [page.last().pad.bottom, page.last().inset.bottom];
  await page.show({view, plan: planOf("single", "job"), graph: graphAt("single", 20)});
  assert.deepEqual(room(), [52, 0]);
  line.offsetHeight = 64;
  await page.show();
  assert.deepEqual(room(), [64 + 34, 64 + 26]);
  // The discovery is done and no plan can be read yet: the run page's sentence, not "Mapping the repository".
  const idle = viewAt("run-1", 9);
  assert.equal(idle.flow.focus.state, "idle");
  await page.show({view: idle, plan: UNAVAILABLE, graph: UNAVAILABLE});
  assert.deepEqual([page.api.state().scene, page.text(line)], ["mapping", said(idle)]);
  assert.notEqual(page.text(line), "Mapping the repository");
  page.api.stop();
  // In Chinese the sentence is the run page's Chinese one.
  const zh = await fakePage({view: viewAt("single", 20), plan: planOf("single", "job"), graph: graphAt("single", 20), lang: "zh-CN"}).start();
  assert.equal(zh.text(zh.elements.line), said(viewAt("single", 20)));
  assert.match(zh.text(zh.elements.line), /[一-鿿]/);
  zh.api.stop();
});

test("the sheet: the lock always shows, what follows a Submit has its own place, the list stacks on a phone", async () => {
  const sheet = fs.readFileSync(path.join(ASSETS, "run-overview.css"), "utf8"), rule = selector => {
    const at = sheet.indexOf("\n" + selector + " {");
    assert.ok(at >= 0, selector);
    return sheet.slice(at, sheet.indexOf("}", at));
  };
  // The lock neither shrinks nor is cut; the name beside it is what gives way.
  assert.match(rule(".ov-lock"), /flex: none;/);
  assert.doesNotMatch(rule(".ov-lock"), /overflow: hidden|flex: 0 /);
  assert.match(rule(".ov-name"), /flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis;/);
  // What follows a Submit is in the flow of the selection's controls (the tree starts below them), and on a wide stage
  // in the column at the tree's side; it hangs over the tree nowhere.
  assert.doesNotMatch(rule(".ov-panel"), /position: absolute/);
  assert.match(rule(".sided .ov-panel:not(.gate)"), /position: absolute; right: 28px; top: calc\(100% \+ 8px\); z-index: 2; width: 300px;/);
  // A phone: the table is stacked rows, its head left out, a cell with nothing to say left out.
  const phone = sheet.slice(sheet.indexOf("@media (max-width: 640px)"));
  for (const part of [".ov-table thead { display: none; }", ".ov-table tbody tr { display: grid;", ".ov-table tbody th { grid-column: 1 / -1;", ".ov-list-tests.none, .ov-list-now.none { display: none; }",
    ".ov-notice { left: 12px; right: 12px; transform: none;"]) assert.ok(phone.includes(part), part);
  // The rows carry what the sheet stacks by: a class on each cell, how deep the capability stands, what is empty.
  const view = viewAt("single", 36), graph = graphAt("single", 36), plan = planOf("single", "job");
  const page = await fakePage({view, plan, graph, search: "?list=1"}).start();
  const rows = page.all(page.elements.list, node => node.tag === "tr").slice(1);
  for (const row of rows) {
    const node = plan.capabilities.find(item => item.label === page.text(row.children[0]));
    assert.deepEqual(row.children.slice(1).map(cell => cell.className.split(" ")[0]), ["ov-list-state", "ov-list-tests", "ov-list-now"]);
    assert.equal(row.style["--depth"], String(node.parent == null ? 0 : plan.capabilities.find(item => item.id === node.parent).parent == null ? 1 : 2), node.id);
    assert.equal(/\bnone\b/.test(row.children[3].className), page.text(row.children[3]) === "—");
  }
  assert.ok(rows.some(row => /\bnone\b/.test(row.children[3].className)) && rows.some(row => !/\bnone\b/.test(row.children[2].className)));
  // While a scope is chosen the list starts under the selection's controls, which stay in reach.
  const select = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), search: "?list=1"}).start();
  select.elements.select.offsetHeight = 96;
  await select.show();
  assert.deepEqual([select.elements.list.hidden, select.elements.list.style.top, select.elements.select.hidden], [false, "96px", false]);
  await select.show({view: viewAt("single", 6), plan: planAnswer(FULL, "job"), graph: UNAVAILABLE});
  assert.equal(select.elements.list.style.top, "0px");
  page.api.stop(); select.api.stop();
});

test("the counts at the foot are the sky's legend, and the bar names its stages", async () => {
  const view = viewAt("single", 36), graph = graphAt("single", 36);
  graph.nodes.filter(node => node.in_scope !== false).pop().leaf_test = "missing";
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start();
  // Each count has the dot of its state, in the look the sky gives a capability in that state.
  const counts = page.elements.counts.children;
  assert.deepEqual(counts.map(node => node.className), ["t-dim", "t-ready", "t-wrote", "t-pass", "t-gap c-warn"]);
  for (const node of counts) assert.deepEqual([node.children[0].tag, node.children[0].className], ["i", "ov-dot"]);
  assert.match(page.text(counts[4]), /^Cannot be verified \d+$/);
  const expected = progress.progress(view, graph, progress.states(graph, view, flow.liveLeaves(view)));
  assert.deepEqual(overview.barWords(expected, view, null, null, catalog).dots, ["dim", "ready", "wrote", "pass", "gap"]);
  assert.deepEqual(overview.barWords({...expected, counts: {...expected.counts, fail: 2}}, view, null, null, catalog).dots, ["dim", "ready", "wrote", "pass", "fail", "gap"]);
  // The sheet has a dot for every look the legend and the card name.
  const sheet = fs.readFileSync(path.join(ASSETS, "run-overview.css"), "utf8");
  for (const look of ["dim", "cloud", "small", "ready", "wrote", "pass", "fail", "gap", "out", "picked"]) assert.ok(sheet.includes(".t-" + look + " .ov-dot"), look);
  // Before a scope is chosen: a capability is a white point, the public classes and callables round it the small ones.
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.deepEqual(page.elements.counts.children.map(node => node.className), ["t-cloud", "t-small"]);
  // One of a thing is said as one.
  assert.deepEqual(overview.barWords({counts: {}, stage: {}}, {}, {available: true, capabilities: [{id: "a"}]}, null, null).counts, ["1 capability mapped"]);
  assert.deepEqual(overview.barWords({counts: {}, stage: {}}, {}, {available: true, capabilities: [{id: "a", interface: ["run"]}]}, null, null).counts,
    ["1 capability mapped", "1 public class or callable"]);
  assert.deepEqual(overview.cardOf("a", {scene: "cloud", caps: new Map([["a", {id: "a", label: "A", interface: ["run"]}]]), nodes: new Map(), states: null}).rows, [["Interface", "1 public class or callable"]]);
  assert.deepEqual(overview.barWords({counts: {}, stage: {}}, {}, null, null, null).counts, []);
  // Under the bar each stage's name stands below its own part of it; the stage the run is in is the bright one.
  await page.show({view, plan: planOf("single", "job"), graph});
  const names = page.elements.stages.children;
  assert.deepEqual(names.map(page.text), view.model.stages.map(stage => stage.title));
  assert.deepEqual(names.map(node => node.style.width), progress.STAGE_IDS.map(id => progress.WEIGHTS[id] + "%"));
  assert.deepEqual(names.map(node => node.className.replace("ov-stage-name", "").trim()), progress.STAGE_IDS.map((id, n) => n + 1 < expected.stage.n ? "done" : n + 1 === expected.stage.n ? "now" : ""));
  page.api.stop();
});

test("a run that delivered with gaps says what the gaps are, from the run's own records, and never a count of zero", async () => {
  const delivered = () => { const view = viewAt("single", 51); view.job.status = "completed_with_gaps"; return view; };
  const line = (view, counts) => overview.sceneLine({name: "done", outcome: "gaps"}, view, null, {counts, stage: {}}, null, catalog).text;
  // Every capability passes and the delivery fell short elsewhere: the sentence is the run page's own (endNote).
  const short = delivered();
  short.job.result = {...short.job.result, original_checks: {summary: {unverified: 3}}};
  const note = dashboard.endNote(short);
  assert.ok(note && /Left-out original tests verified/.test(note.text), JSON.stringify(note));
  assert.equal(line(short, {leaves: 22, pass: 22, gap: 0}), "Delivered with gaps. " + note.text);
  const page = await fakePage({view: short, plan: planOf("single", "job"), graph: graphAt("single", 51)}).start();
  assert.equal(page.text(page.elements.line), "Delivered with gaps. " + note.text);
  assert.doesNotMatch(page.text(page.elements.line), /\b0 /);
  assert.equal(page.elements.line.className, "ov-line s-done t-warn");
  // Capabilities the function graph marks: counted first, then the run page's sentence.
  assert.equal(line(short, {leaves: 22, pass: 19, gap: 2, fail: 1}),
    "Delivered with gaps. 2 of 22 capabilities cannot be fully verified. 1 of 22 capabilities fail their tests. " + note.text);
  // The delivery's record counts the original tests a conversion left out: the numbers stand beside the criterion's name.
  const counted = delivered();
  counted.job.result = {...counted.job.result, original_checks: {summary: {unverified: 1, tests: 22}}};
  assert.equal(line(counted, {leaves: 24, pass: 22, gap: 2}),
    "Delivered with gaps. 2 of 24 capabilities cannot be fully verified. " + dashboard.endNote(counted).text.replace("Left-out original tests verified", "Left-out original tests verified (1 of 22 verified by nothing)"));
  assert.match(line(counted, {leaves: 24, pass: 22, gap: 2}), /Left-out original tests verified \(1 of 22 verified by nothing\)/);
  // A gap the delivery recorded itself is said in the run page's words for it.
  const recorded = delivered();
  recorded.job.result = {...recorded.job.result, acceptance: {gaps: ["unstable_observations"]}};
  assert.match(line(recorded, {leaves: 7, pass: 7}), /^Delivered with gaps\. .*Recorded by the delivery as a gap: Unstable observations\.$/);
  // Records that name nothing this page can read: no count, no reason made up, the way to the page that has it.
  for (const view of [{job: {status: "completed_with_gaps"}}, {}, null])
    assert.equal(line(view, {leaves: 22, pass: 22, gap: 0, fail: 0}), "Delivered with gaps. The detailed page says which.");
  // In Chinese the sentence is Chinese, the run page's part in the run page's Chinese.
  overview.setLocale("zh-CN"); dashboard.setLocale("zh-CN");
  assert.equal(line(short, {leaves: 22, pass: 21, gap: 1}), "已交付，但有缺口。 22 个能力中有 1 个无法完整验证。 " + dashboard.endNote(short).text);
  inEnglish();
  // The cloud of a run nobody attends says who submits; its counts are the bar's, not the line's.
  assert.equal(overview.sceneLine({name: "cloud", unattended: true}, {}, planOf("single"), {counts: {}, stage: {}}, null, catalog).text, "The host agent submits the scope: nobody is asked.");
  assert.equal(overview.sceneLine({name: "cloud", unattended: false}, {}, planOf("single"), {counts: {}, stage: {}}, null, catalog), null);
  page.api.stop();
});

test("the one-time key leaves the address once the service has answered for the cookie", async () => {
  // The link nanolize gives: /?key=... The key stays while nothing has answered, and goes with the first answer.
  const page = fakePage({view: () => { throw new Error("offline"); }, search: "?key=abc123&list=1"});
  await page.start();
  assert.deepEqual(page.replaced, []);
  await page.show({view: viewAt("single", 22), plan: planOf("single", "job"), graph: graphAt("single", 22)});
  assert.deepEqual(page.replaced, ["/?list=1"], "the key is gone, what else the address says stays");
  await page.show();
  assert.equal(page.replaced.length, 1, "once");
  page.api.stop();
  // The key alone: the bare path, with its fragment.
  const bare = fakePage({view: viewAt("single", 22), search: "?key=abc123"});
  bare.win.location.hash = "#x";
  await bare.start();
  assert.deepEqual(bare.replaced, ["/#x"]);
  // A service that does not take the cookie (401): the key stays, so the link still opens the page.
  const refused = fakePage({view: () => refused.reply(401, {error: "open the link"}), search: "?key=abc123"});
  await refused.start();
  assert.deepEqual(refused.replaced, []);
  // No key in the address, or a browser that cannot rewrite it: nothing happens and nothing throws.
  const plain = await fakePage({view: viewAt("single", 22), search: "?list=1"}).start();
  assert.deepEqual(plain.replaced, []);
  const old = fakePage({view: viewAt("single", 22), search: "?key=abc123"});
  delete old.win.history;
  await old.start();
  assert.equal(old.api.state().scene, "kept");
  // It is the run page's rule (run-dashboard.js), which does the same at /detail.
  assert.ok(fs.readFileSync(path.join(ASSETS, "run-dashboard.js"), "utf8").includes('if (/[?&]key=/.test(win.location.search || "")) {'));
  for (const item of [bare, refused, plain, old]) item.api.stop();
});

test("the tab says the run's state as the run page's tab does, with the run page's own icon", async () => {
  const page = await fakePage({view: viewAt("run-1", 4)}).start();
  const paused = viewAt("single", 30);
  paused.job.status = "paused"; paused.job.pause = {reason: "awaiting_clarification", awaiting: ["clarification-1"]};
  paused.model.paused = true; paused.flow.focus = {...paused.flow.focus, state: "attention", what: "awaiting_clarification"};
  const failed = viewAt("single", 30);
  failed.job.status = "failed"; failed.model.terminal = true;
  const kinds = [];
  for (const [view, plan, graph] of [[viewAt("run-1", 4), UNAVAILABLE, UNAVAILABLE], [viewAt("single", 1), planOf("single"), UNAVAILABLE],
    [viewAt("single", 22), planOf("single", "job"), graphAt("single", 22)], [paused, planOf("single", "job"), graphAt("single", 30)],
    [viewAt("single", 51), planOf("single", "job"), graphAt("single", 51)], [failed, planOf("single", "job"), graphAt("single", 30)]]) {
    await page.show({view, plan, graph});
    const tab = dashboard.tabState(view, dashboard.overall(view, dashboard.model(view)));
    assert.equal(page.document.title, tab.title);
    assert.equal(page.elements.favicon.attrs.href, dashboard.tabIcon(tab.kind));
    kinds.push(tab.kind);
  }
  assert.deepEqual(kinds, ["active", "attention", "active", "attention", "done", "failed"]);
  assert.match(decodeURIComponent(page.elements.favicon.attrs.href), /fill="#E6364E"/);
  // A view without a project names none.
  await page.show({view: {project: null}, plan: UNAVAILABLE, graph: UNAVAILABLE});
  assert.equal(page.document.title, "nanolize run");
  // The icon is drawn in one place: this page holds no picture of its own.
  assert.doesNotMatch(source, /<svg|data:image/);
  assert.ok(fs.readFileSync(path.join(ASSETS, "run-dashboard.js"), "utf8").includes('icon.setAttribute("href", tabIcon(kind))'));
});

/* A value the records do not hold must not reach the page as a word. */
const STRAY = /\bnull\b|\bundefined\b|\bNaN\b|\[object |\{\w+\}/;
test("nothing that is missing is written as a word, in any scene", async () => {
  const bare = value => JSON.parse(JSON.stringify(value, (key, item) => ["label", "description", "title", "project", "tokens", "interface", "interface_total", "files", "surface"].includes(key) ? null : item));
  const page = await fakePage({view: viewAt("run-1", 4), search: "?list=1"}).start();
  const looks = [];
  for (const [id, frame] of [["run-1", 0], ["run-1", 4], ["single", 1], ["single", 6], ["single", 22], ["single", 36], ["single", 51], ["run-1", 62], ["pair", 20], ["parallel", 30]]) {
    const view = viewAt(id, frame), job = Boolean(view.job), plan = view.review || job ? planOf(id, job ? "job" : "review") : UNAVAILABLE, graph = graphAt(id, frame);
    const paused = copy(view);
    if (paused.job) { paused.job.status = "paused"; paused.job.pause = {reason: null}; paused.flow = {focus: {state: "attention", what: null}}; }
    looks.push([id + " " + frame, view, plan, graph], [id + " " + frame + " bare", bare(view), bare(plan), bare(graph)],
      [id + " " + frame + " no plan", view, UNAVAILABLE, graph], [id + " " + frame + " paused", paused, plan, graph],
      [id + " " + frame + " emptied", {run_id: view.run_id, job: view.job ? {status: view.job.status} : undefined, review: view.review ? {} : undefined, flow: view.flow}, bare(plan), graph]);
  }
  for (const lang of ["en", "zh-CN"]) {
    page.api.stop();
    const next = await fakePage({view: looks[0][1], search: "?list=1", lang}).start();
    for (const [name, view, plan, graph] of looks) {
      await next.show({view, plan, graph});
      assert.doesNotMatch(next.said(), STRAY, lang + " " + name);
      // Every capability's card, as the pointer would open it.
      for (const node of next.last() && next.last().tree ? next.last().tree.nodes : []) {
        next.sky.heard.hover({id: node.id, x: 10, y: 10});
        assert.doesNotMatch(next.text(next.elements.card), STRAY, lang + " " + name + " card " + node.id);
      }
      next.sky.heard.hover({id: null});
    }
    next.api.stop();
  }
  // The pure words: a slot whose value is missing stays empty, and a line of a run with nothing counted has no hole.
  inEnglish();
  assert.equal(overview.T("Selected {n} of {of}", {n: null, of: undefined}), "Selected  of ");
  assert.equal(overview.T("Selected {n} of {of}", {n: 0}), "Selected 0 of {of}");
  for (const outcome of ["ok", "gaps", "failed", "stopped"]) for (const status of ["succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled", undefined]) {
    const line = overview.sceneLine({name: "done", outcome}, {job: {status}}, null, {counts: {}, stage: {}}, null, null);
    assert.doesNotMatch(line.text, STRAY, outcome + " " + status);
  }
  assert.doesNotMatch(JSON.stringify(overview.barWords({counts: {leaves: 3}, stage: {}}, {}, null, null, null)), STRAY);
  assert.doesNotMatch(JSON.stringify(overview.cardOf("x", {scene: "kept", caps: new Map([["x", {label: null, description: null, depends_on: ["y", 3]}]]), nodes: new Map(),
    states: new Map([["x", {state: "wrote", gap: false, leaf: true, tests: {total: 2, passed: null}, live: null}]])})), /undefined|NaN|\{\w+\}/);
});

test("the hover card says what a capability is and how far it is; Escape closes it", async () => {
  const view = viewAt("single", 36), graph = graphAt("single", 36);
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start();
  const states = progress.states(graph, view, flow.liveLeaves(view));
  const leaf = [...states].find(([, entry]) => entry.leaf && entry.tests.total > 0)[0], node = graph.nodes.find(item => item.id === leaf);
  page.sky.heard.hover({id: leaf, x: 300, y: 200});
  const card = page.elements.card, text = page.text(card);
  assert.equal(card.hidden, false);
  assert.ok(text.startsWith(node.label));
  assert.ok(text.includes(overview.STATE_WORDS[states.get(leaf).state]));
  assert.ok(text.includes("Tests" + states.get(leaf).tests.passed + " / " + states.get(leaf).tests.total + " passing"));
  assert.match(text, /Code1 file · [\d,]+ tokens/);
  // Beside the star, clear of its ring (its radius, the ring, 14 px), on the side with more room; never off the stage.
  assert.deepEqual([card.style.left, card.style.top], ["329px", "180px"]);
  page.sky.radius = {[leaf]: {r: 10}};
  page.sky.heard.hover({id: leaf, x: 900, y: 690});
  // ... nor over the line at the foot of the sky: it stands 28 px and the line's height clear of the stage's end.
  assert.deepEqual([card.style.left, card.style.top], [900 - 33 - 300 + "px", 700 - 180 - 8 - 28 + "px"]);
  page.elements.line.offsetHeight = 44;
  page.sky.heard.hover({id: leaf, x: 900, y: 690});
  assert.equal(card.style.top, 700 - 180 - 8 - 28 - 44 + "px");
  page.elements.line.offsetHeight = 0;
  page.document.listeners.keydown[0]({key: "Escape"});
  assert.equal(card.hidden, true);
  assert.equal(page.sky.focused, null);
  page.sky.heard.hover({id: null});
  assert.equal(card.hidden, true);
  // The pure card: one line of the description, what it depends on, who works on it, and why a lock holds.
  const caps = new Map(planAnswer(FULL).capabilities.map(item => [item.id, item]));
  const told = overview.cardOf("io.write", {scene: "kept", caps, nodes: new Map(),
    states: new Map([["io.write", {state: "wrote", gap: true, leaf: true, tests: {total: 4, passed: 1}, live: [{look: "running", word: "author · repair", job: "main"}]}]])});
  assert.deepEqual([told.title, told.state, told.tone, told.now], ["Write", "Rewritten · cannot be fully verified", "gap", "author · repair"]);
  assert.deepEqual(told.rows, [["Tests", "1 / 4 passing"], ["Code", "1 file · 100 tokens"], ["Interface", "2 public classes and callables"], ["Depends on", "Read"]]);
  assert.equal(overview.cardOf("core", {scene: "cloud", caps, nodes: new Map(), states: null}).description, "The core.");
  // A leaf without a test: one the job's records exempt says so; any other has none yet.
  const bare = {state: "pass", gap: false, leaf: true, tests: {total: 0, passed: 0}, live: null};
  assert.deepEqual(["exempted", null].map(mark => overview.cardOf("extra", {scene: "done", caps, nodes: new Map([["extra", {id: "extra", leaf_test: mark}]]), states: new Map([["extra", bare]])}).rows[0]),
    [["Tests", "exempted from a leaf test"], ["Tests", "none yet"]]);
  const choice = overview.chooser(planAnswer(FULL));
  assert.equal(overview.cardOf("core", {scene: "select", caps, nodes: new Map(), states: null, choice}).lock, "Foundation: it is selected in every scope.");
  assert.equal(overview.cardOf("io.read", {scene: "select", caps, nodes: new Map(), states: null, choice}).lock, "Needed by selected capabilities: Write. Untick those first.");
  assert.deepEqual([overview.cardOf("extra", {scene: "select", caps, nodes: new Map(), states: null, choice}).lock, overview.cardOf("io", {scene: "select", caps, nodes: new Map(), states: null, choice}).state],
    ["", "Selected 2 of 2"]);
});

test("the list of capabilities, a stopped sky, and a canvas that cannot be used", async () => {
  const view = viewAt("single", 36), graph = graphAt("single", 36), plan = planOf("single", "job");
  const page = await fakePage({view, plan, graph, search: "?list=1&freeze=3"}).start();
  assert.equal(page.elements.list.hidden, false);
  const rows = page.all(page.elements.list, node => node.tag === "tr");
  assert.equal(rows.length, 1 + plan.capabilities.length);
  assert.deepEqual(rows[0].children.map(page.text), ["Capability", "State", "Tests", "Now"]);
  const states = progress.states(graph, view, flow.liveLeaves(view));
  for (const row of rows.slice(1)) {
    const id = plan.capabilities.find(item => item.label === page.text(row.children[0])).id;
    assert.ok(page.text(row.children[1]).startsWith(overview.STATE_WORDS[states.get(id).state]), id);
  }
  // ?freeze=3: the sky is to rewrite and is drawn as at that time.
  assert.deepEqual([page.sky.options.auto, page.sky.frames[page.sky.frames.length - 1]], [false, 3]);
  // The toggle shuts it.
  page.elements["list-toggle"].fire("click");
  assert.deepEqual([page.elements.list.hidden, page.elements["list-toggle"].attrs["aria-pressed"]], [true, "false"]);
  // No 2D context: the list is the page.
  const plain = await fakePage({view, plan, graph, canvas: false}).start();
  assert.equal(plain.elements.list.hidden, false);
  assert.equal(plain.sky.sets.length, 0);
  assert.equal(plain.text(plain.elements.percent), page.text(page.elements.percent));
  // window.NanolizeRunPage is what start() returns: refresh() asks again.
  assert.equal(typeof page.api.refresh, "function");
});

test("nothing throws when the plan or the graph cannot be had", async () => {
  const page = await fakePage({view: viewAt("single", 0)}).start();
  const bad = [() => page.reply(404, {error: "not found"}), () => page.reply(503, undefined), () => { throw new Error("offline"); },
    () => page.reply(200, null), () => page.reply(200, {schema_version: 1, available: false}), () => page.reply(200, {available: true, capabilities: "x", nodes: 3})];
  for (const frame of [0, 1, 6, 22, 36, 51]) {
    for (const plan of bad) for (const graph of bad) {
      await page.show({view: viewAt("single", frame), plan, graph});
      assert.match(page.text(page.elements["stage-line"]), /^Stage \d \/ 6 · /, "frame " + frame);
      assert.match(page.text(page.elements.percent), /^\d+%$/);
    }
  }
  // A plan that fails after the page had one keeps the page's copy; the run's own view failing says so after three polls.
  await page.show({view: viewAt("single", 6), plan: planOf("single", "job"), graph: graphAt("single", 6)});
  const drawn = page.last().tree.nodes.length;
  await page.show({plan: bad[1], graph: bad[0]});
  assert.equal(page.api.state().scene, "kept");
  page.view = () => page.reply(503, undefined);
  for (let i = 0; i < 3; i++) await page.show();
  assert.match(page.text(page.elements.notice), /not responding/);
  assert.ok(drawn > 0);
  // A partial view: no model, no flow, no stages.
  await page.show({view: {project: "bare"}, plan: UNAVAILABLE, graph: UNAVAILABLE});
  assert.equal(page.text(page.elements.title), "bare");
  assert.equal(page.text(page.elements["stage-line"]), "Stage 1 / 6 · Discover");
  // The service was started again: the page says so and stops asking.
  page.view = () => page.reply(401, {error: "open the link"});
  await page.show();
  assert.match(page.text(page.elements.notice), /service was started again/);
});

test("a count under the bar lights the capabilities it counts, and a click keeps them lit", async () => {
  const view = viewAt("single", 22), graph = graphAt("single", 22);
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start(), counts = page.elements.counts;
  const states = progress.states(graph, view, flow.liveLeaves(view)), tree = page.last().tree;
  const leavesOf = is => [...states].filter(([, entry]) => entry.leaf && entry.state !== "out" && is(entry)).map(([id]) => id);
  const item = key => counts.children.find(node => node.dataset.key === key);
  // The first count (how many are selected) picks nothing out; the others say what they count.
  assert.deepEqual(counts.children.map(node => node.dataset.key || ""), overview.barWords(progress.progress(view, graph, states), view, null, null, catalog).keys);
  assert.deepEqual(counts.children.slice(0, 4).map(node => node.dataset.key || ""), ["", "ready", "wrote", "pass"]);
  assert.deepEqual([item("wrote").attrs.role, item("wrote").tabIndex], ["button", 0]);
  assert.equal(page.sky.lit ?? null, null);
  // Pointed at: the sky is told those leaves and every group over them; pointed away: nothing.
  const wrote = leavesOf(entry => entry.wrote === true);
  assert.ok(wrote.length > 0 && wrote.length < leavesOf(() => true).length, "the moment has some written and some not");
  counts.fire("pointerover", {target: item("wrote")});
  for (const id of wrote) { assert.ok(page.sky.lit.has(id), id); assert.ok(page.sky.lit.has(tree.byId[id].parent)); }
  assert.ok(page.sky.lit.has(tree.root));
  assert.ok(leavesOf(entry => !entry.wrote).every(id => !page.sky.lit.has(id)), "a leaf that is not written is not lit");
  assert.equal(item("wrote").classList.contains("on"), true);
  counts.fire("pointerout", {target: item("wrote")});
  assert.deepEqual([page.sky.lit, item("wrote").classList.contains("on")], [null, false]);
  // A click keeps them lit (aria-pressed) when the pointer has left; a poll that changes nothing keeps the element and the light.
  counts.fire("click", {target: item("wrote")});
  counts.fire("pointerout", {target: item("wrote")});
  assert.deepEqual([page.sky.lit.size > 0, item("wrote").attrs["aria-pressed"]], [true, "true"]);
  const same = item("wrote"), told = page.sky.lights;
  await page.show();
  assert.equal(item("wrote"), same, "the counts are not written again while they say the same");
  assert.equal(page.sky.lights, told, "nor is the sky told again");
  // Another count under the pointer wins while it is there; Escape lets go of the one that was clicked.
  counts.fire("pointerover", {target: item("ready")});
  assert.ok(leavesOf(entry => entry.ready === true).every(id => page.sky.lit.has(id)));
  counts.fire("pointerout", {target: item("ready")});
  assert.ok(wrote.every(id => page.sky.lit.has(id)));
  page.document.listeners.keydown[0]({key: "Escape"});
  assert.deepEqual([page.sky.lit, item("wrote").attrs["aria-pressed"]], [null, "false"]);
  // The keyboard: Enter on a count that has the focus is the click.
  counts.fire("keydown", {target: item("pass"), key: "Enter", preventDefault() {}});
  assert.equal(page.sky.lit === null, leavesOf(entry => entry.state === "pass").length === 0);
  counts.fire("keydown", {target: item("pass"), key: "Enter", preventDefault() {}});
  assert.equal(page.sky.lit, null);
  // A count of none lights nothing (the whole sky would go faint for no answer).
  const early = viewAt("single", 6), earlyGraph = graphAt("single", 6);
  await page.show({view: early, graph: earlyGraph});
  if (!leavesOf.call(null, () => false).length) { counts.fire("pointerover", {target: item("pass")}); assert.equal(page.sky.lit, null); }
  // Before a job there is nothing to pick out: the counts are words alone.
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.ok(counts.children.every(node => !node.dataset.key));
  page.api.stop();
});

test("a search finds capabilities by a part of their name: the sky keeps them lit and goes to them", async () => {
  const view = viewAt("single", 22), graph = graphAt("single", 22);
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start(), find = page.elements.find, tree = page.last().tree;
  const type = async text => { find.value = text; find.fire("input", {target: find}); await settle(); };
  const found = text => tree.nodes.filter(node => !node.synthetic && (node.label.toLowerCase().includes(text) || String(node.id).toLowerCase().includes(text))).map(node => node.id);
  assert.equal(page.elements.finder.hidden, false, "a tree on the stage: the box is there");
  const part = tree.nodes.find(node => node.leaf).label.slice(0, 4).toLowerCase(), hits = found(part);
  assert.ok(hits.length >= 1 && hits.length < tree.nodes.length - 1);
  // Whatever the case; the sky is told what was found and the groups over it, and the page says how many.
  await type("  " + part.toUpperCase() + " ");
  assert.equal(page.text(page.elements.found), hits.length + " found");
  assert.ok(hits.every(id => page.sky.lit.has(id) && page.sky.lit.has(tree.byId[id].parent)) && page.sky.lit.has(tree.root));
  assert.ok(tree.nodes.some(node => node.leaf && !page.sky.lit.has(node.id)), "what was not found is not lit");
  // Enter goes to the next one found (the sky frames it and its card opens), Shift+Enter to the one before.
  find.fire("keydown", {key: "Enter", preventDefault() {}});
  assert.deepEqual([page.sky.framed, page.sky.focused], [hits[0], hits[0]]);
  find.fire("keydown", {key: "Enter", preventDefault() {}});
  assert.equal(page.sky.framed, hits[1 % hits.length]);
  find.fire("keydown", {key: "Enter", shiftKey: true, preventDefault() {}});
  assert.equal(page.sky.framed, hits[0]);
  // A search wins over the legend while it lasts.
  const item = page.elements.counts.children.find(node => node.dataset.key === "ready");
  page.elements.counts.fire("pointerover", {target: item});
  assert.ok(hits.every(id => page.sky.lit.has(id)) && item.classList.contains("on") === false);
  page.elements.counts.fire("pointerout", {target: item});
  // Nothing found: said, and nothing is picked out. Escape ends the search and shows the whole tree again.
  await type("zzz-no-such-thing");
  assert.deepEqual([page.text(page.elements.found), page.sky.lit], ["none found", null]);
  await type(part);
  find.fire("keydown", {key: "Escape", stopPropagation() {}});
  assert.deepEqual([find.value, page.text(page.elements.found), page.sky.lit, page.sky.framed, page.sky.focused], ["", "", null, null, null]);
  // In Chinese; and while the repository is mapped there is nothing to search.
  const zh = await fakePage({view, plan: planOf("single", "job"), graph, lang: "zh-CN"}).start();
  assert.equal(zh.elements.find.placeholder, "查找能力");
  zh.elements.find.value = part; zh.elements.find.fire("input", {target: zh.elements.find});
  assert.equal(zh.text(zh.elements.found), "找到 " + hits.length + " 个");
  const early = await fakePage({view: viewAt("single", 0)}).start();
  assert.equal(early.elements.finder.hidden, true);
  page.api.stop(); zh.api.stop(); early.api.stop();
});

test("in the flat tree a search marks the rows it finds and opens the groups over them, for as long as it lasts", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start(), find = page.elements.find;
  const type = async text => { find.value = text; find.fire("input", {target: find}); await settle(); };
  const before = page.last().collapsed;
  // Shut a group, then look for a capability under it.
  const group = page.last().tree.nodes.find(node => !node.leaf && !node.synthetic && node.parent != null), leaf = page.last().tree.nodes.find(node => node.leaf && node.parent === group.id);
  page.row(group.label).children.find(node => node.className === "ov-fold").fire("click", {preventDefault() {}});
  await settle();
  assert.ok(page.last().collapsed.has(group.id));
  await type(leaf.label.toLowerCase());
  assert.equal(page.last().collapsed.has(group.id), false, "the group over what was found is open");
  assert.deepEqual([page.row(leaf.label).classList.contains("hit"), page.row(leaf.label).classList.contains("miss")], [true, false]);
  assert.ok(page.elements.rows.children.some(row => row.classList.contains("miss")));
  // Enter brings the found row to the keyboard.
  find.fire("keydown", {key: "Enter", preventDefault() {}});
  assert.ok(page.focused.length > 0);
  // The search over, the folds are what the owner left: the group is shut again, and no row is marked.
  find.fire("keydown", {key: "Escape", stopPropagation() {}});
  await settle();
  assert.equal(page.last().collapsed.has(group.id), true);
  assert.ok(page.elements.rows.children.every(row => !row.classList.contains("miss") && !row.classList.contains("hit")));
  assert.equal(before === null || before instanceof Set, true);
  page.api.stop();
});

test("what the selection left out can be shown; the sky's zoom has a way back; a click on a group frames it", async () => {
  // A graph that leaves one leaf out: the first count says of how many, and shows what was left out when pointed at.
  const view = viewAt("single", 22), whole = graphAt("single", 22), gone = whole.nodes.filter(node => !whole.nodes.some(other => other.parent === node.id))[0];
  const graph = {...whole, nodes: whole.nodes.map(node => node.id === gone.id ? {...node, in_scope: false} : node)};
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start(), counts = page.elements.counts, first = counts.children[0];
  assert.match(page.text(first), /^Selected \d+ of \d+$/);
  assert.equal(first.dataset.key, "out");
  assert.ok(!page.sky.ghostly);
  counts.fire("pointerover", {target: first});
  assert.deepEqual([page.sky.ghostly, page.sky.lit ?? null, first.classList.contains("on")], [true, null, true]);
  counts.fire("pointerout", {target: first});
  assert.equal(page.sky.ghostly, false);
  counts.fire("click", {target: first});
  counts.fire("pointerout", {target: first});
  assert.deepEqual([page.sky.ghostly, first.attrs["aria-pressed"]], [true, "true"]);
  page.document.listeners.keydown[0]({key: "Escape"});
  assert.equal(page.sky.ghostly, false);
  // A search that finds a capability that was left out shows the left-out as well.
  page.elements.find.value = gone.label.toLowerCase(); page.elements.find.fire("input", {target: page.elements.find});
  assert.equal(page.sky.ghostly, true);
  page.elements.find.fire("keydown", {key: "Escape", stopPropagation() {}});
  assert.equal(page.sky.ghostly, false);
  // Where nothing was left out the first count picks nothing out.
  const all = await fakePage({view, plan: planOf("single", "job"), graph: whole}).start();
  assert.ok(!all.elements.counts.children[0].dataset.key);
  // The sky says when it is zoomed or frames a part: the way back is there then, and takes it back.
  const back = page.elements.whole;
  page.sky.heard.view({zoom: 2.4, framed: null});
  assert.equal(back.hidden, false);
  page.sky.heard.view({zoom: 1, framed: "x"});
  assert.equal(back.hidden, false);
  page.sky.framed = "x";
  back.fire("click");
  assert.equal(page.sky.framed, null);
  page.sky.heard.view({zoom: 1, framed: null});
  assert.equal(back.hidden, true);
  // A click on a group frames what stands under it; a leaf's click frames nothing; neither does a click in the flat tree.
  const tree = page.last().tree, group = tree.nodes.find(node => !node.leaf && !node.synthetic), leaf = tree.nodes.find(node => node.leaf);
  page.sky.heard.choose({id: group.id});
  assert.equal(page.sky.framed, group.id);
  const framings = page.sky.framings;
  page.sky.heard.choose({id: leaf.id});
  page.sky.heard.choose({id: null});
  assert.equal(page.sky.framings, framings);
  const picking = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start(), was = picking.sky.framings || 0;
  picking.sky.heard.choose({id: picking.last().tree.nodes.find(node => !node.leaf && !node.synthetic).id});
  assert.equal(picking.sky.framings || 0, was);
  page.api.stop(); all.api.stop(); picking.api.stop();
});

test("the selection's bar says how much of the code is kept, as a share that moves with every tick, and what a lock means", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const meter = page.find(page.elements.select, node => node.className === "ov-meter"), key = page.find(page.elements.select, node => node.className === "ov-key");
  assert.deepEqual([meter.hidden, page.text(meter.children[1]), meter.children[0].children[0].style.width], [false, "100% of the code selected", "100%"]);
  assert.equal(page.text(key), "A lock: the box takes no click. Point at the row to read why.");
  // Unticking a capability that has code takes its share off.
  const free = page.elements.rows.children.find(row => !row.children[0].disabled && !row.classList.contains("group"));
  free.children[0].checked = false; free.children[0].fire("change");
  await settle();
  const share = Number(page.text(meter.children[1]).match(/(\d+)% of the code selected/)[1]);
  assert.ok(share < 100 && share > 0, String(share));
  assert.equal(meter.children[0].children[0].style.width, share + "%");
  // A plan that measures no tokens has no share to show.
  const bare = planAnswer(FULL);
  for (const item of bare.capabilities) delete item.tokens;
  const plain = await fakePage({view: viewAt("single", 1), plan: bare}).start();
  assert.equal(plain.find(plain.elements.select, node => node.className === "ov-meter").hidden, true);
  page.api.stop(); plain.api.stop();
});

test("3D | 2D: the run's tree is laid flat like the selection's, each capability in its state, and goes back to space", async () => {
  const view = viewAt("single", 22), graph = graphAt("single", 22);
  const page = await fakePage({view, plan: planOf("single", "job"), graph}).start(), button = page.elements.flat, rows = () => page.document.getElementById("rows").children;
  const states = progress.states(graph, view, flow.liveLeaves(view));
  // In space from the start: the button stands with the sky's own controls, and no row is written.
  assert.deepEqual([button.hidden, button.attrs["aria-pressed"], page.last().mode, page.api.state().flat, rows().length, page.elements.tools.hidden], [false, "false", "3d", false, 0, false]);
  assert.equal(button.title, "Lay the sky flat: the tree of the selection, every capability in the color of how far it is");
  button.fire("click");
  // The sky is told the flat tree with the run's states: each point keeps the look it has in space.
  const told = page.last();
  assert.deepEqual([told.mode, told.states instanceof Map, told.keep, told.held, button.attrs["aria-pressed"], button.title, page.api.state().flat],
    ["2d", true, null, null, "true", "Back to the sky in space", true]);
  assert.deepEqual(["flat", "columned", "sided"].map(name => page.document.body.classList.contains(name)), [true, true, false]);
  assert.deepEqual([told.pad.right, told.pad.top], [28 + 300, 56], "the tree keeps the column at its side free for the card, and the head for the sky's controls");
  // Every capability of the plan has a row with nothing to tick: its state, as the run's records have it.
  assert.equal(rows().length, told.tree.nodes.filter(node => !node.synthetic).length);
  for (const row of rows()) {
    const entry = states.get(row.dataset.capability);
    assert.ok(/\bov-row run\b/.test(row.className) && row.children[0].className === "ov-star" && !page.find(row, node => node.tag === "input"), "a row of the run has no tick box");
    assert.equal(row.dataset.state, entry ? entry.state : "dim", row.dataset.capability);
    assert.match(row.attrs["aria-label"], new RegExp(": " + overview.STATE_WORDS[row.dataset.state]));
  }
  assert.ok(new Set(rows().map(row => row.dataset.state)).size > 1, "the moment has capabilities in more than one state");
  assert.ok(rows().some(row => !row.hidden), "and its rows are placed");
  // The card of a row stands in the column at the tree's side; with nothing in hand the column says what it is for.
  const card = page.elements.card;
  assert.ok(card.classList.contains("idle") && /how far it is, its tests, and who works on it now/.test(page.text(card)));
  const leaf = rows().find(row => !row.hidden && !/\bgroup\b/.test(row.className));
  leaf.fire("mouseenter");
  assert.equal(page.sky.focused, leaf.dataset.capability);
  page.sky.heard.hover({id: leaf.dataset.capability, x: 100, y: 200});
  assert.deepEqual([card.hidden, card.classList.contains("docked"), card.style.left], [false, true, (1200 - 28 - 300) + "px"]);
  page.sky.heard.hover({id: null});
  // A count of the legend picks its rows out: the others go quiet.
  const counts = page.elements.counts, item = key => counts.children.find(node => node.dataset.key === key);
  counts.fire("pointerover", {target: item("wrote")});
  const wrote = [...states].filter(([, entry]) => entry.leaf && entry.state !== "out" && entry.wrote).map(([id]) => id);
  assert.ok(wrote.length > 0 && wrote.every(id => !rows().find(row => row.dataset.capability === id).classList.contains("miss")));
  assert.ok(rows().some(row => row.classList.contains("miss")), "a row the count does not count is quiet");
  counts.fire("pointerout", {target: item("wrote")});
  assert.ok(rows().every(row => !row.classList.contains("miss")));
  // A group shuts and opens by a click on its row, and by the keyboard; the folds are the flat tree's own.
  const group = rows().find(row => !row.hidden && /\bgroup\b/.test(row.className) && !/\broot\b/.test(row.className)), shown = () => rows().filter(row => !row.hidden).length, before = shown();
  group.fire("click", {preventDefault() {}});
  assert.ok(page.last().collapsed.has(group.dataset.capability) && shown() < before && group.classList.contains("shut"));
  group.fire("keydown", {key: "Enter", preventDefault() {}});
  assert.ok(!page.last().collapsed.has(group.dataset.capability) && shown() === before);
  // A poll changes nothing of it; the button again takes the tree back to space, and the rows go.
  await page.show();
  assert.deepEqual([page.last().mode, page.api.state().flat], ["2d", true]);
  button.fire("click");
  assert.deepEqual([page.last().mode, page.last().collapsed, button.attrs["aria-pressed"], page.api.state().flat, rows().length, page.document.body.classList.contains("flat"), page.last().pad.right],
    ["3d", null, "false", false, 0, false, 28]);
  // What somebody works on right now is said on its row, in the run page's word, each word once.
  const busy = Object.keys(recorded).flatMap(id => recorded[id].frames.map((frame, at) => [id, at])).find(([id, at]) => {
    const live = flow.liveLeaves(recorded[id].frames[at].view);
    return recorded[id].frames[at].view.job && [...live.values()].some(marks => marks.some(mark => mark.look === "running")) && graphAt(id, at).available !== false;
  });
  assert.ok(busy, "the recorded runs have a moment at which somebody writes or designs");
  const live = await fakePage({view: viewAt(...busy), plan: planOf(busy[0], "job"), graph: graphAt(...busy), search: "?flat=1"}).start();
  assert.deepEqual([live.last().mode, live.api.state().flat], ["2d", true], "?flat=1 starts flat");
  const said = live.document.getElementById("rows").children.map(row => row.children.at(-1)).filter(tag => !tag.hidden).map(tag => live.text(tag));
  assert.ok(said.length > 0 && said.every(text => text && !/Draft job/.test(text) && new Set(text.split(" · ")).size === text.split(" · ").length), JSON.stringify(said));
  // A selection is the selection's tree, and the run that follows it starts in space again.
  button.fire("click");
  await page.show({view: viewAt("single", 1), plan: planOf("single"), graph: UNAVAILABLE});
  assert.deepEqual([page.api.state().scene, page.api.state().flat, page.last().mode, page.find(page.document.getElementById("rows"), node => node.tag === "input") !== null], ["select", false, "2d", true]);
  await page.show({view, plan: planOf("single", "job"), graph});
  assert.deepEqual([page.api.state().scene, page.api.state().flat, page.last().mode, rows().length], ["kept", false, "3d", 0]);
  // A page whose canvas cannot be drawn on has no such button; in Chinese the button says what it does.
  const blind = await fakePage({view, plan: planOf("single", "job"), graph, canvas: false, search: "?flat=1"}).start();
  assert.deepEqual([blind.elements.flat.hidden, blind.api.state().flat], [true, false]);
  const zh = await fakePage({view, plan: planOf("single", "job"), graph, lang: "zh-CN"}).start();
  assert.equal(zh.elements.flat.title, "平铺成 2D 功能图：和选择范围时同一棵树，每个能力按进度着色");
  for (const one of [page, live, blind, zh]) one.api.stop();
});

test("Static: the sky stands still while the button is pressed, and the choice is kept in the browser", async () => {
  // A page whose sky moves (a window that animates): the button is there.
  const moving = (given = {}) => {
    const page = fakePage({view: viewAt("single", 22), plan: planOf("single", "job"), graph: graphAt("single", 22), ...given});
    page.win.requestAnimationFrame = () => 0;
    return page;
  };
  const store = fakeStorage(), page = await moving({storage: store}).start(), button = page.elements.static;
  assert.deepEqual([button.hidden, page.text(button), button.attrs["aria-pressed"], page.sky.turns, page.elements.tools.hidden], [false, "Static", "false", true, false]);
  button.fire("click");
  assert.deepEqual([button.attrs["aria-pressed"], page.sky.turns, store.held["nanolize.overview.static"], button.title], ["true", false, "1", "Let the sky turn again"]);
  // A poll changes nothing of it; a reload finds it as it was left.
  await page.show();
  assert.equal(page.sky.turns, false);
  const again = await moving({storage: store}).start();
  assert.deepEqual([again.elements.static.attrs["aria-pressed"], again.sky.turns], ["true", false]);
  again.elements.static.fire("click");
  assert.deepEqual([again.elements.static.attrs["aria-pressed"], again.sky.turns, "nanolize.overview.static" in store.held, again.elements.static.title],
    ["false", true, false, "Stop the sky from turning"]);
  // The sky's controls are there while a tree stands in space: not while the repository is mapped, nor over the flat tree.
  const early = await moving({view: viewAt("single", 0), plan: UNAVAILABLE, graph: UNAVAILABLE}).start();
  assert.equal(early.elements.tools.hidden, true);
  const picking = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  assert.equal(picking.elements.tools.hidden, true);
  // Where the sky does not turn anyway (no animation, a still picture) there is no such button, and nothing is stopped.
  const plain = await fakePage({view: viewAt("single", 22), plan: planOf("single", "job"), graph: graphAt("single", 22), storage: fakeStorage({"nanolize.overview.static": "1"})}).start();
  assert.deepEqual([plain.elements.static.hidden, plain.sky.turns], [true, true]);
  // A browser that refuses storage changes nothing but the keeping.
  const refusing = {getItem() { throw new Error("no"); }, setItem() { throw new Error("no"); }, removeItem() { throw new Error("no"); }};
  const bare = await moving({storage: refusing}).start();
  bare.elements.static.fire("click");
  assert.deepEqual([bare.elements.static.attrs["aria-pressed"], bare.sky.turns], ["true", false]);
  // In Chinese.
  const zh = await moving({lang: "zh-CN"}).start();
  assert.equal(zh.text(zh.elements.static), "静止");
  for (const one of [page, again, early, picking, plain, bare, zh]) one.api.stop();
});

test("a group's card counts what stands under it", () => {
  const view = viewAt("single", 22), graph = graphAt("single", 22), plan = planOf("single", "job");
  const states = progress.states(graph, view, flow.liveLeaves(view)), index = progress.index(graph);
  const caps = new Map(plan.capabilities.map(item => [item.id, item]));
  const group = plan.capabilities.find(item => plan.capabilities.some(other => other.parent === item.id) && item.parent != null);
  assert.ok(group, "the plan has a group under its root");
  const under = plan.capabilities.filter(item => item.parent === group.id), kept = under.filter(item => states.get(item.id) && states.get(item.id).state !== "out");
  const card = overview.cardOf(group.id, {scene: "kept", caps, nodes: index.nodes, states}, null), row = label => (card.rows.find(item => item[0] === label) || [])[1];
  assert.match(row("Holds"), new RegExp("^" + kept.length + " capabilities: "));
  for (const state of ["pass", "wrote", "ready", "dim"]) {
    const n = kept.filter(item => states.get(item.id).state === state).length, word = {pass: "verified", wrote: "rewritten", ready: "frozen", dim: "to rewrite"}[state];
    assert.equal(row("Holds").includes(n + " " + word), n > 0, state);
  }
  // Its code is all of it: its own files and tokens and those of everything under it, and never "0 tokens" for a group that has leaves with code.
  const files = [group, ...under].reduce((sum, item) => sum + item.files, 0), tokens = [group, ...under].reduce((sum, item) => sum + (item.tokens || 0), 0);
  assert.equal(row("Code, with all under it"), (files === 1 ? "1 file" : files.toLocaleString("en-US") + " files") + (under.some(item => typeof item.tokens === "number") || typeof group.tokens === "number" ? " · " + tokens.toLocaleString("en-US") + " tokens" : ""));
  assert.equal(row("Code"), undefined);
  // In the selection the state says how many are kept; the row says how many there are.
  const picking = overview.cardOf(group.id, {scene: "select", caps, nodes: new Map(), states: null, choice: null}, null);
  assert.equal((picking.rows.find(item => item[0] === "Holds") || [])[1], under.length + " capabilities");
  // A leaf's card is as before.
  const leaf = under[0], plain = overview.cardOf(leaf.id, {scene: "kept", caps, nodes: index.nodes, states}, null);
  assert.ok(!plain.rows.some(item => item[0] === "Holds") && plain.rows.some(item => item[0] === "Code"));
});

test("how long: the run beside its state, the step after the line, the delivery's facts over its line", async () => {
  const at = (view, plan = planOf("single", "job")) => { const page = fakePage({view, plan, graph: graphAt("single", recorded.single.frames.findIndex(frame => frame.view.updated_at === view.updated_at))});
    page.win.NANOLIZE_CLOCK = () => Date.parse(view.updated_at); return page; };
  // A job at work.
  const going = viewAt("single", 22), now = Date.parse(going.updated_at), page = await at(going).start();
  const ran = dashboard.runSpan(going, now);
  assert.ok(ran && !ran.ended);
  assert.equal(page.text(page.elements.time), "running for " + dashboard.span(ran.seconds));
  const since = overview.nowSince(going, null, catalog);
  assert.equal(since, Date.parse(flow.sentence(going, going.flow, catalog, dashboard.pauseText).since));
  assert.equal(page.elements.line.children[0].dataset.time, since <= now ? " ·\u00a0" + dashboard.span((now - since) / 1000).replace(/ /g, "\u00a0") : undefined);
  assert.equal(page.text(page.elements.line), flow.sentence(going, going.flow, catalog, dashboard.pauseText).text, "the time is no word of the line");
  assert.equal(page.elements.facts.hidden, true);
  assert.equal(overview.nowSince({}, {flow: {}}, catalog), null);
  // The discovery: a mark for each of its nine steps, and the run's time with them.
  const mapping = viewAt("single", 0), early = await at(mapping, UNAVAILABLE).start(), line = early.elements.line;
  const marks = early.find(line, node => node.tag === "ol");
  assert.equal(early.api.state().scene, "mapping");
  if (mapping.stages.discover.steps.some(step => step.status === "active")) {
    assert.equal(marks.children.length, dashboard.DISCOVER_STEPS.length);
    assert.ok(marks.children.every(mark => /^s-(done|skipped|active|failed|pending)$/.test(mark.className) && mark.title.length > 2));
    assert.equal(marks.children.filter(mark => mark.className === "s-active").length, mapping.stages.discover.steps.filter(step => step.status === "active").length);
    assert.match(early.text(line), /^Mapping the repository · step \d of 9: /, "the marks add no word to the line");
  }
  const said = statuses => overview.sceneLine({name: "mapping"}, {stages: {discover: {status: "active", steps: Object.entries(statuses).map(([id, status]) => ({id, status}))}}}, null, {counts: {}, stage: {n: 1}}, null, catalog);
  const ids = dashboard.DISCOVER_STEPS.map(step => step.id);
  assert.deepEqual(said({[ids[0]]: "done", [ids[1]]: "skipped", [ids[2]]: "active", [ids[3]]: "nonsense"}).steps.map(step => step.status),
    ["done", "skipped", "active", "pending", "pending", "pending", "pending", "pending", "pending"]);
  assert.equal(said({[ids[0]]: "done"}).steps, null, "no step runs: no marks");
  // A delivery: what it has to show for it stands over its line, in the run page's words, with the time it took.
  const done = viewAt("single", 51), ended = await at(done).start(), facts = ended.elements.facts;
  const own = dashboard.resultFacts(done).filter(fact => !fact.note && !fact.href).slice(0, 2), whole = dashboard.runSpan(done, Date.parse(done.updated_at));
  assert.equal(facts.hidden, own.length === 0);
  if (own.length) {
    assert.deepEqual(facts.children.map(fact => [ended.text(fact.children[0]), ended.text(fact.children[1])]),
      [...own.map(fact => [fact.label, fact.value]), ["Time", dashboard.span(whole.seconds)]]);
    assert.match(facts.style.bottom, /^\d+px$/);
  }
  assert.equal(ended.text(ended.elements.time), "ran " + dashboard.span(whole.seconds));
  assert.equal(ended.elements.line.children[0].dataset.time, undefined, "a run that ended has no step that goes on");
  page.api.stop(); early.api.stop(); ended.api.stop();
});

const slots = value => [...value.matchAll(/\{(\w+)\}/g)].map(match => match[1]).sort();
test("every string of the page has a Chinese translation with the same slots, and none is stale", () => {
  const literals = pattern => [...source.matchAll(pattern)].map(match => JSON.parse(`"${match[1]}"`));
  const used = new Set(literals(/(?<![.\w])T\("((?:[^"\\]|\\.)*)"/g));
  // The words taken from the run page are in the run page's table.
  const shared = literals(/\bD\.T\("((?:[^"\\]|\\.)*)"/g);
  assert.ok(shared.length >= 5);
  assert.deepEqual(shared.filter(key => !Object.hasOwn(dashboard.ZH, key)), [], "not a word of the run page");
  for (const value of [...Object.values(overview.STATE_WORDS), ...Object.values(overview.KEPT_WHY), ...overview.EXECUTION_WORDS, overview.EXECUTION_PARTS.join(""), ...overview.GATE_WORDS,
    ...Object.values(overview.PLAN_NOTES)]) used.add(value);
  assert.deepEqual([...used].filter(key => !Object.hasOwn(overview.ZH, key)), [], "untranslated");
  assert.deepEqual(Object.keys(overview.ZH).filter(key => !used.has(key)), [], "stale translations");
  for (const [key, value] of Object.entries(overview.ZH)) assert.deepEqual(slots(value), slots(key), key);
  // The words execution.js writes, which the page puts in its language, are the ones it writes today.
  const written = fs.readFileSync(path.join(ASSETS, "execution.js"), "utf8");
  for (const words of [...overview.EXECUTION_WORDS, ...overview.EXECUTION_PARTS]) assert.ok(written.includes(JSON.stringify(words)), words);
  // The shared words come from the run page: its stage titles are the ones this page falls back to.
  for (const title of Object.values(overview.STAGE_TITLES)) assert.ok(Object.hasOwn(dashboard.ZH, title), title);
});

test("the Chinese page says the bar, the scene and the selection in Chinese", async () => {
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), lang: "zh-CN"}).start();
  assert.equal(page.text(page.elements["detail-link"]), "详细进度");
  assert.equal(page.text(page.elements["stage-line"]), "阶段 2 / 6 · 选择范围");
  assert.equal(page.text(page.elements.state), "等待提交");  // this page's Submit, by the name this page gives it
  assert.match(page.text(page.elements.select), /核心功能全部功能Agent选中 100% 的代码选中 7 \/ 7 · 自身代码 600 \/ 600 tokens · 全部功能/);
  assert.match(page.text(page.elements.select), /带锁的行不能取消勾选，指向它可以看到原因。/);
  assert.equal(page.document.title, "等你处理 · confkit · nanolize 运行进度");
  await page.show({view: viewAt("single", 22), plan: planOf("single", "job"), graph: graphAt("single", 22)});
  assert.match(page.text(page.elements["stage-line"]), /^阶段 [34] \/ 6 · (冻结契约|重写)$/);
  assert.match(page.elements.counts.children.map(page.text).join(" "), /^选中 7 已冻结 \d+ \/ 7 已重写 \d+ \/ 7 已验证 \d+ \/ 7/);
  await page.show({view: viewAt("run-1", 4), plan: UNAVAILABLE, graph: UNAVAILABLE});
  assert.equal(page.text(page.elements.line), "正在分析仓库 · 第 4 / 9 步：" + dashboard.ZH["Capability map"]);
});

test("the page holds what its service and its policy need", () => {
  const html = fs.readFileSync(path.join(ASSETS, "run-overview.html"), "utf8");
  for (const id of ["sky", "title", "state", "detail-link", "list-toggle", "stage-line", "percent", "bar", "stages", "counts", "card", "select", "list", "notice", "stage", "tree", "rows",
    "captions", "more", "line"])
    assert.equal(html.split(' id="' + id + '"').length, 2, id);
  assert.match(html, /<a class="button" id="detail-link" href="\/detail">/);
  assert.ok(html.includes('<span class="nz-mark"><i class="nz-sym" aria-hidden="true"></i><i class="nz-word">nanolize</i></span>'));
  assert.deepEqual([...html.matchAll(/<script src="([^"]+)"><\/script>/g)].map(match => match[1]),
    ["/wordmark.js", "/run-flow.js", "/run-dashboard.js", "/planner.js", "/progressive-graph.js", "/execution.js", "/understanding-graph.js", "/run-progress.js", "/run-sky.js",
      "/run-overview.js"]);
  assert.match(html, /<link rel="icon" id="favicon" href="data:,">/);
  assert.doesNotMatch(html, /<style\b|\sstyle\s*=|\son[a-z]+\s*=|https?:\/\//);
  // The sheet names colors by the theme's names alone.
  const sheet = fs.readFileSync(path.join(ASSETS, "run-overview.css"), "utf8");
  assert.deepEqual(sheet.match(/#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|url\(|@import/g), null);
});

test("capabilities their owner keeps as the original's: the mark of a row, what the tree, the bar and Submit say, and what a job shows", async () => {
  /* Before: the page offered a tick for each capability, kept or left out. Code that should stay as it is was
     named when the run started (carry=), or not at all. Now a row has a mark: what stands under it stays the
     original's code, in the color of such code, and Submit names it (a selection's `carried`). */
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const choice = () => page.api.state().choice, mark = label => page.row(label).children.at(-1);
  const kept = label => page.row(label).classList.contains("kept");
  const keys = () => page.elements.select.children[1].children.filter(node => String(node.className).includes("ov-key")).map(node => [node.className, node.hidden]);
  // Every row of a capability that maps code, and of a group over one, has the mark; nothing is kept so yet.
  assert.deepEqual(["Root", "Core", "Input and output", "Read", "Extra"].map(label => [mark(label).className, mark(label).hidden, mark(label).attrs["aria-pressed"]]),
    ["Root", "Core", "Input and output", "Read", "Extra"].map(() => ["ov-keep", false, "false"]));
  assert.deepEqual(keys(), [["ov-key ov-key-keep", false], ["ov-key", false]]);
  assert.deepEqual(choice().payload(), {schema_version: 3, manifest_sha256: DIGEST, retain_percent: 50, locked: [], excluded: []}, "a selection that keeps none names none");
  // A click on a leaf's mark: the row is kept so, the group over it in part, and the tree is told which chosen rows are held.
  const click = node => node.fire("click", {preventDefault() {}, stopPropagation() {}});
  click(mark("Read"));
  assert.deepEqual([kept("Read"), mark("Read").attrs["aria-pressed"], mark("Input and output").attrs["aria-pressed"], page.row("Input and output").classList.contains("kept-part"), kept("Write")],
    [true, "true", "mixed", true, false]);
  assert.deepEqual([...page.last().held].sort(), ["io.read"]);
  assert.match(page.text(page.elements.select), /“Read” is kept: its code stays as it is, nobody rewrites it, and it counts on neither side of the size\./);
  assert.deepEqual(choice().carried(), ["io.read"]);
  // K on a group keeps all that stands under it; once more has it rewritten again.
  const press = (label, key) => page.row(label).fire("keydown", {key, preventDefault() {}});
  press("Input and output", "k");
  assert.deepEqual([kept("Input and output"), kept("Read"), kept("Write"), choice().carried()], [true, true, true, ["io.read", "io.write"]]);
  assert.deepEqual([...page.last().held].sort(), ["io", "io.read", "io.write"]);
  // The bar: of what is kept, how much stays kept (200 of 600 tokens), at the end of the meter.
  const meter = page.find(page.elements.select, node => node.className === "ov-meter");
  assert.equal(page.text(meter.children[1]), "100% of the code selected · 33% kept");
  assert.deepEqual([meter.children[0].children[1].style.left, meter.children[0].children[1].style.width], ["67%", "33%"]);
  // The card says so, and by whose word.
  assert.deepEqual(overview.cardOf("io.read", {scene: "select", caps: new Map(planAnswer(FULL).capabilities.map(item => [item.id, item])), nodes: new Map(), states: null, choice: choice()}).rows[0], ["Why", "Your choice"]);
  // A capability that is left out is not kept as the original's: its mark goes, and Submit does not name it; ticked again, it is as it was left.
  const box = page.row("Write").children[0];
  page.row("Command line").children[0].checked = false; page.row("Command line").children[0].fire("change");
  box.checked = false; box.fire("change");
  assert.deepEqual([mark("Write").hidden, choice().carried()], [true, ["io.read"]]);
  box.checked = true; box.fire("change");
  assert.deepEqual([mark("Write").hidden, kept("Write"), choice().carried()], [false, true, ["io.read", "io.write"]]);
  press("Input and output", "K");
  assert.deepEqual([choice().carried(), kept("Read"), [...page.last().held]], [[], false, []]);
  assert.match(page.text(page.elements.select), /“Input and output” is rewritten again\./);
  // Submit names what is kept, in the selection's own request.
  click(mark("Extra"));
  const submit = page.find(page.elements.select, node => node.attrs && node.id === "submit-button");
  submit.fire("click");
  await settle();
  assert.deepEqual(page.sent[0].body, {schema_version: 3, manifest_sha256: DIGEST, retain_percent: 50, locked: [], excluded: ["cli"], carried: ["extra"],
    operation_contract_digest: CONTRACT});
  page.api.stop();

  // What the run's settings keep already (carry= at the entry, the rule) is shown so and takes no click.
  const fixedPlan = planAnswer(FULL);
  fixedPlan.capabilities.find(item => item.id === "extra").kept = {state: "whole", reason: "kept_by_rule"};
  fixedPlan.capabilities.find(item => item.id === "io.read").kept = {state: "part", reason: "owner_choice"};
  const fixed = await fakePage({view: viewAt("single", 1), plan: fixedPlan}).start();
  const held = fixed.row("Extra").children.at(-1);
  assert.deepEqual([held.hidden, held.disabled, held.attrs["aria-pressed"], fixed.row("Extra").classList.contains("kept"), held.title],
    [false, true, "true", true, "Kept by the run's settings: it cannot be changed here."]);
  click(held);
  assert.deepEqual(fixed.api.state().choice.carried(), []);
  // (One that is kept in part can still be kept whole.)
  assert.deepEqual([fixed.row("Read").children.at(-1).disabled, fixed.row("Read").classList.contains("kept")], [false, false]);
  assert.deepEqual([...fixed.last().held], ["extra"]);
  fixed.api.stop();

  // A job: what its plan keeps whole is "kept" before its function graph can be read, and by the graph after.
  const jobPlan = planAnswer({...FULL, excluded: ["cli"]}, "job");
  jobPlan.capabilities.find(item => item.id === "extra").kept = {state: "whole", reason: "owner_choice"};
  const planned = overview.plannedStates(jobPlan);
  assert.deepEqual([planned.get("extra").state, planned.get("extra").kept, planned.get("core").state, planned.get("cli").state], ["kept", true, "dim", "out"]);
  // The bar's words: the kept leaves have their own count, and the shares of the others are of what is written.
  const words = overview.barWords({percent: 40, stage: {n: 4, id: "rewrite", of: 6}, counts: {leaves: 6, kept: 2, all: 7, ready: 3, wrote: 1, pass: 0, fail: 0, gap: 0}}, viewAt("single", 22), jobPlan, undefined, catalog);
  assert.deepEqual(words.counts, ["Selected 6 of 7", "Kept 2", "Frozen 3 / 4", "Rewritten 1 / 4", "Verified 0 / 4"]);
  assert.deepEqual([words.dots, words.keys], [["dim", "kept", "ready", "wrote", "pass"], ["out", "kept", "ready", "wrote", "pass"]]);
  overview.setLocale("zh-CN");
  assert.equal(overview.barWords({percent: 40, stage: {n: 4, id: "rewrite", of: 6}, counts: {leaves: 6, kept: 2, all: 6}}, viewAt("single", 22), jobPlan, undefined, catalog).counts[1], "保留 2");
  overview.setLocale("en");
});

test("what the service did not keep as the original's is said: on the way that listed it, and after a reply", async () => {
  /* Before: the agent could propose to keep a capability whose files name code that the same selection drops (a
     build script that lists the packages of dropped projects), and the page kept it. Kept code is never edited,
     so the result did not install. Now the service takes such a capability out of what is kept (review_chat:
     unkept), and the page says which and why. */
  for (const [lang, short, why, more] of [["en", "Not kept: Command line", "Command line names code of Extra, Read. Kept code is never edited, so its files would name files that are not there: it is rewritten for this selection instead.", /Not kept: Extra\. Extra names code this selection drops\. Kept code is never edited/],
    ["zh-CN", "没有保留：Command line", "Command line 的代码里写着 Extra、Read 的代码。保留的代码不会被任何人修改，所以它会指向不存在的文件：这部分改为随这个选择重写。", /没有保留：Extra。Extra 的代码里写着这个选择丢弃的代码。保留的代码不会被任何人修改/]]) {
    const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), lang}).start();
    const select = page.elements.select, one = wanted => page.find(select, wanted), every = wanted => page.all(select, wanted);
    one(node => node.tag === "button" && page.text(node) === "Agent").fire("click");
    await settle();
    page.post = () => page.reply(200, {status: "done", language: lang, options: [
      {title: "Core only", when: "w", summary: "s", selection: {locked: [], excluded: ["extra", "io", "io.read", "io.write"], carried: []}, kept: 3, of: 7, held: 0, share: 30, held_share: 0,
        unkept: [{capability: "cli", names: ["extra", "io.read"]}, {capability: "nowhere", names: []}]},
      {title: "Everything", when: "w", summary: "s", selection: {locked: [], excluded: [], carried: ["cli"]}, kept: 7, of: 7, held: 1, share: 100, held_share: 17}]});
    const flip = one(node => node.className === "ov-switch-box");
    flip.checked = true; flip.fire("change");
    await settle();
    const ways = every(node => node.className === "ov-way");
    assert.deepEqual(ways.map(way => way.children.length), [4, 3], "the way that lost a kept capability has one line more");
    assert.deepEqual([ways[0].children[3].className, page.text(ways[0].children[3]), ways[0].children[3].title], ["unkept", short, why]);
    // A reply whose selection the service changed so: the panel says it under the agent's words.
    page.post = () => page.reply(200, {reply: "Kept Extra as it is.", selection: {locked: [], excluded: ["io", "io.read", "io.write", "cli"], carried: []}, view: null, unkept: [{capability: "extra", names: []}]});
    one(node => node.className === "ov-ask-line").value = "Keep Extra as it is";
    one(node => node.className === "ov-ask").fire("submit", {preventDefault() {}});
    await settle();
    assert.match(page.text(one(node => node.id === "agent-panel")), more);
    assert.deepEqual(page.api.state().choice.carried(), []);
    page.api.stop();
  }
});

test("the agent's panel: the ways it suggests put a whole selection in place, a message changes the selection, and nothing is submitted", async () => {
  /* Before: a person who did not know the repository chose alone, tick by tick; the agent of the review answered
     on the selection page only. Now the bar has "Agent": a switch shows the ways the review's agent suggests
     (the service's /api/advice), each a button that puts its whole selection in place, kept code and all, and a
     line takes a message (/api/chat). */
  const page = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL)}).start();
  const select = page.elements.select, choice = () => page.api.state().choice;
  const one = wanted => page.find(select, wanted), every = wanted => page.all(select, wanted);
  const chip = one(node => node.tag === "button" && page.text(node) === "Agent"), panel = one(node => node.id === "agent-panel");
  assert.deepEqual([panel.hidden, chip.attrs["aria-pressed"]], [true, "false"]);
  chip.fire("click");
  await settle();
  assert.deepEqual([panel.hidden, chip.attrs["aria-pressed"]], [false, "true"]);
  assert.match(page.text(panel), /Suggest ways to choose.*The agent reads the repository and suggests a few ways to choose/);
  assert.ok(page.asked.includes("/api/advice"), "what the review's agent advised last is asked for once, with no run");
  assert.deepEqual(page.sent, []);
  // The switch asks for the advice, with the selection the page shows and its language.
  const core = ["cli", "extra", "io", "io.read", "io.write"];
  const advice = {status: "done", language: "en", options: [
    {title: "Core only", when: "You only call the core.", summary: "Keeps the core.", selection: {locked: [], excluded: core, carried: []}, kept: 2, of: 7, held: 0, share: 17, held_share: 0},
    {title: "Everything, reading and writing as they are", when: "You need it all and cannot test the files.", summary: "Keeps all; Read and Write stay the original's.",
      selection: {locked: [], excluded: [], carried: ["io.read", "io.write"]}, kept: 7, of: 7, held: 2, share: 100, held_share: 33}]};
  page.post = () => page.reply(200, advice);
  const flip = () => one(node => node.className === "ov-switch-box");
  flip().checked = true; flip().fire("change");
  await settle();
  assert.deepEqual(page.sent[0], {url: "/api/advice", headers: page.sent[0].headers, body: {selection: {locked: [], excluded: [], carried: []}, language: "en", again: false}});
  const ways = () => every(node => node.className === "ov-way");
  assert.deepEqual(ways().map(way => [page.text(way.children[0]), page.text(way.children[2]), way.attrs["aria-pressed"], way.title]),
    [["Core only", "Selects 2 of 7 · 17% of the code", "false", "Keeps the core."],
      ["Everything, reading and writing as they are", "Selects 7 of 7 · 100% of the code · 2 kept", "false", "Keeps all; Read and Write stay the original's."]]);
  // A click puts the whole selection in place: what is kept, and what is kept as the original's. The tree shows it.
  ways()[1].fire("click");
  await settle();
  assert.deepEqual([choice().carried(), choice().requested().excluded, ways()[1].attrs["aria-pressed"], ways()[0].attrs["aria-pressed"]], [["io.read", "io.write"], [], "true", "false"]);
  assert.equal(page.row("Read").classList.contains("kept"), true);
  assert.match(page.text(select), /“Everything, reading and writing as they are” is selected\. Adjust it in the tree before Submit\./);
  ways()[0].fire("click");
  await settle();
  assert.deepEqual([choice().carried(), choice().requested().excluded, ways()[0].attrs["aria-pressed"]], [[], core, "true"]);
  // A tick on the tree afterwards: no way is the selection any more.
  page.row("Extra").children[0].checked = true; page.row("Extra").children[0].fire("change");
  await settle();
  assert.deepEqual(ways().map(way => way.attrs["aria-pressed"]), ["false", "false"]);
  // A message: the selection as three lists and the conversation; the reply stands in the panel, its selection is applied.
  page.post = () => page.reply(200, {reply: "Kept the core as it is.", selection: {locked: [], excluded: ["cli", "io", "io.read", "io.write"], carried: ["core"]}, view: "core"});
  const line = () => one(node => node.className === "ov-ask-line"), form = () => one(node => node.className === "ov-ask");
  line().value = "Keep the core as it is";
  form().fire("submit", {preventDefault() {}});
  await settle();
  const asked = page.sent.at(-1);
  assert.deepEqual([asked.url, asked.body.messages, asked.body.selection], ["/api/chat", [{role: "user", text: "Keep the core as it is"}], {locked: [], excluded: ["cli", "io", "io.read", "io.write"], carried: []}]);
  assert.deepEqual([choice().carried(), page.row("Core").classList.contains("kept"), line().value], [["core"], true, ""]);
  assert.match(page.text(panel), /Kept the core as it is\./);
  assert.match(page.text(select), /The agent changed the selection\. Adjust it in the tree before Submit\./);
  // A selection the rules refuse is not applied, and the panel says why; one that changes nothing changes nothing.
  page.post = () => page.reply(200, {reply: "Dropped the core.", selection: {locked: [], excluded: ["core"], carried: []}, view: null});
  line().value = "Drop the core"; form().fire("submit", {preventDefault() {}});
  await settle();
  assert.match(page.text(panel), /Not applied: Exclusion conflicts with core or pinned capabilities: core/);
  assert.deepEqual(choice().carried(), ["core"]);
  // A service that refuses says so in the panel; the message stays in the line, and nothing changes.
  page.post = () => page.reply(429, {error: "The agent is still answering other messages; send this one again in a moment"});
  line().value = "Again"; form().fire("submit", {preventDefault() {}});
  await settle();
  assert.match(page.text(panel), /The agent is still answering other messages/);
  assert.equal(line().value, "Again");
  // Asked again, the agent is asked for another advice.
  page.post = () => page.reply(200, {...advice, options: advice.options.slice(0, 1)});
  one(node => node.className === "ov-again").fire("click");
  await settle();
  assert.deepEqual([page.sent.at(-1).url, page.sent.at(-1).body.again, ways().length], ["/api/advice", true, 1]);
  // Nothing of this started a job: every request went to the agent's two routes.
  assert.deepEqual([...new Set(page.sent.map(item => item.url))].sort(), ["/api/advice", "/api/chat"]);
  // A Submit that has something to say has the column: the agent's panel gives way, and its chip takes no click
  // and is not shown as pressed until that is gone (before: the chip stayed pressed over a panel that was not there).
  const said = one(node => node.className === "ov-panel"), box = page.row("Extra").children[0];
  said.hidden = false; box.fire("change");
  await settle();
  if (!said.hidden) assert.deepEqual([panel.hidden, chip.disabled, chip.attrs["aria-pressed"]], [true, true, "false"]);
  said.hidden = true; box.fire("change");
  await settle();
  assert.deepEqual([panel.hidden, Boolean(chip.disabled), chip.attrs["aria-pressed"]], [false, false, "true"]);
  // The switch off hides the ways; the panel closes from the bar.
  flip().checked = false; flip().fire("change");
  await settle();
  assert.equal(ways().length, 0);
  chip.fire("click");
  await settle();
  assert.equal(panel.hidden, true);
  page.api.stop();

  // In Chinese, and a review that has advice already shows it when the panel opens.
  const zh = await fakePage({view: viewAt("single", 1), plan: planAnswer(FULL), lang: "zh-CN"}).start();
  const known = zh.win.fetch;
  zh.win.fetch = async (url, init = {}) => url === "/api/advice" && init.method === "GET" ? zh.reply(200, advice) : known(url, init);
  const zhChip = zh.find(zh.elements.select, node => node.tag === "button" && zh.text(node) === "Agent");
  zhChip.fire("click");
  await settle();
  const zhPanel = zh.find(zh.elements.select, node => node.id === "agent-panel");
  assert.match(zh.text(zhPanel), /推荐选法.*重新推荐.*Core only.*选中 2 \/ 7 · 代码的 17%.*选中 7 \/ 7 · 代码的 100% · 2 个保留/);
  assert.equal(zh.find(zhPanel, node => node.className === "ov-ask-line").placeholder, "问 agent，或让它帮你选…");
  zh.api.stop();
});
