// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* Optional real-browser regression suite, with no product dependencies.
 * NANOLIZE_PLAYWRIGHT_MODULE=/path/to/playwright NANOLIZE_CHROMIUM_PATH=/path/to/chromium \
 *   node --test tests/browser_tree_smoke.cjs
 * Set LD_LIBRARY_PATH when the local browser needs separately installed libs.
 * NANOLIZE_BROWSER_PYTHON selects an installed nanolize interpreter; otherwise .venv/bin/python.
 * Fixtures/screenshots live under a new /tmp directory; target repositories and
 * existing preview servers are never modified. Pass --test-name-pattern to run
 * only the local or public version.
 */
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawnSync} = require("node:child_process");
const {pathToFileURL} = require("node:url");
const {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");

const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

function layoutFixture() {
  const capabilities = [
    {id: "app", label: "Inference workflow", parent: null, required: true},
    {id: "runtime", label: "Generation runtime", parent: "app", required: true},
    {id: "tokenize", label: "Tokenize prompts", parent: "runtime", required: true, lines: 12},
    {id: "prefill", label: "Prefill attention", parent: "runtime", required: true, lines: 35, depends_on: ["dense"]},
    {id: "decode", label: "Decode tokens", parent: "runtime", required: true, lines: 40, depends_on: ["dense"]},
    {id: "sampler", label: "Weighted token sampler", parent: "decode", required: true, lines: 15},
    {id: "models", label: "Model architectures", parent: "app"},
    {id: "dense", label: "Dense text model", parent: "models", lines: 45},
    {id: "moe", label: "Mixture of experts", parent: "models", lines: 70},
    {id: "multimodal", label: "Image and text inputs", parent: "models", lines: 60},
    {id: "serving", label: "Serving interfaces", parent: "app"},
    {id: "http", label: "HTTP requests", parent: "serving", lines: 35, depends_on: ["decode"]},
    {id: "streaming", label: "Stream model responses with application backpressure / 流式响应", parent: "serving", lines: 30, depends_on: ["http"]},
    {id: "batch", label: "Offline batches", parent: "serving", lines: 20, depends_on: ["decode"]},
    {id: "observability", label: "Observability", parent: "app"},
    {id: "metrics", label: "Metrics <script>globalThis.treeInjected=true</script>", parent: "observability", lines: 18},
    {id: "profiler", label: "Profile execution", parent: "observability", lines: 25, depends_on: ["metrics"]},
    {id: "outputs", label: "Output formats", parent: "app"},
    {id: "text", label: "Plain text output", parent: "outputs", required: true, lines: 10, depends_on: ["decode"]},
    {id: "report", label: "Readable reports", parent: "outputs", lines: 20, depends_on: ["metrics", "text"]},
    {id: "json", label: "Structured JSON report", parent: "outputs", lines: 12, depends_on: ["report"]}
  ];
  const inventory = {"src/startup.py": {lines: 8, sha256: "a".repeat(64)},
    "src/shared.py": {lines: 14, sha256: "a".repeat(64)},
    "kernels/attention.cu": {lines: 32, sha256: "a".repeat(64)}};
  const byId = new Map(capabilities.map(capability => [capability.id, capability]));
  for (const node of capabilities) {
    node.description = "Synthetic browser fixture: " + node.label;
    node.required = Boolean(node.required);
    node.depends_on = node.depends_on || [];
    node.evidence = ["README.md", "examples/synthetic.py"];
    node.files = node.lines ? ["src/" + node.id + ".py"] : [];
    if (node.lines) inventory[node.files[0]] = {lines: node.lines, sha256: "a".repeat(64)};
    if (["prefill", "decode", "http"].includes(node.id)) node.files.push("src/shared.py");
    if (["prefill", "decode"].includes(node.id)) node.files.push("kernels/attention.cu");
    node.paths = [...node.files];
    node.own_lines = node.files.reduce((sum, file) => sum + inventory[file].lines, 0);
    node.depth = 0;
    for (let parent = node.parent; parent !== null; parent = byId.get(parent).parent) node.depth++;
    delete node.lines;
  }
  const checks = [
    {name: "Core generation contract", role: "original", capabilities: ["tokenize", "prefill", "decode", "sampler", "dense", "text"]},
    {name: "Reporting adaptation", role: "adapted", capabilities: ["metrics", "report", "json"]},
    {name: "All workflows contract", role: "contract", capabilities: capabilities.map(node => node.id)}
  ].map(check => ({...check, argv: ["python", "-B", "-c", "pass"], compare: "exit", timeout: 30}));
  const manifest = {schema_version: 1, name: "Capability tree · synthetic layout fixture",
    goal: "Exercise a broad, four-level graph without running a model or target project.",
    capabilities: capabilities.map(node => Object.fromEntries(["id", "label", "parent", "required", "description", "paths", "depends_on", "evidence"].map(key => [key, node[key]]))), checks};
  const base = {schema_version: 1, operation: "capability_plan", mode: "rewrite", scope_policy: "explicit", name: manifest.name, goal: manifest.goal,
    root: "/synthetic-browser-fixture", complete: true, warnings: [], limitations: [],
    git_head: "a".repeat(40), manifest,
    manifest_sha256: crypto.createHash("sha256").update(JSON.stringify(manifest)).digest("hex"),
    inventory, capabilities, protected_files: ["src/startup.py"], retain_percent: 50, locked: [], excluded: [],
    baseline: {source_files: Object.keys(inventory).length,
      source_lines: Object.values(inventory).reduce((sum, facts) => sum + facts.lines, 0)}};
  return {...base, ...planner.planCapabilities(base)};
}

function makePages(plan, directory) {
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const script = [
    "import json,sys",
    "from pathlib import Path",
    "from nanolize.viewer import write_capability_view",
    "from nanolize.public_view import render_public_preview",
    "plan=json.load(sys.stdin)",
    "root=Path(sys.argv[1])",
    "write_capability_view(plan,root/'local.html')",
    "(root/'public.html').write_bytes(render_public_preview(root/'local.html','2030-01-02T03:04:05Z'))"
  ].join("\n");
  const result = spawnSync(python, ["-c", script, directory], {cwd: ROOT,
    env: {...process.env, PYTHONPATH: path.join(ROOT, "src") + path.delimiter + (process.env.PYTHONPATH || "")},
    input: JSON.stringify(plan), encoding: "utf8", timeout: 20000});
  assert.equal(result.status, 0, result.stderr || String(result.error || "Could not render fixture"));
}

function chainFixture() {
  const base = layoutFixture();
  base.capabilities = Array.from({length: 10}, (_, depth) => ({
    id: "chain" + depth, label: depth === 9 ? "Unique deep search target" : "Chain level " + depth,
    parent: depth ? "chain" + (depth - 1) : null, required: depth === 0,
    depends_on: [], paths: ["src/chain" + depth + ".py"], files: ["src/chain" + depth + ".py"],
    evidence: [], description: "Synthetic deep-chain search fixture.", own_lines: 5, depth
  }));
  base.inventory = Object.fromEntries(base.capabilities.map(node => [node.files[0], {lines: 5}]));
  base.baseline = {source_files: 10, source_lines: 50};
  base.protected_files = [];
  base.name = "Deep-chain search fixture";
  base.manifest = {...base.manifest, name: base.name, checks: [],
    capabilities: base.capabilities.map(node => Object.fromEntries(["id", "label", "parent", "required",
      "description", "paths", "depends_on", "evidence"].map(key => [key, node[key]])))};
  base.manifest_sha256 = crypto.createHash("sha256").update(JSON.stringify(base.manifest)).digest("hex");
  return {...base, ...planner.planCapabilities(base)};
}

function broadFixture() {
  const base = layoutFixture();
  const capability = (id, label, parent, depth, fields = {}) => ({
    id, label, parent, depth, required: parent === null, depends_on: [], paths: [], files: [],
    evidence: [], description: "Synthetic broad-tree fixture.", own_lines: 0, ...fields
  });
  base.capabilities = [capability("root", "Broad functional project", null, 0)];
  for (let group = 0; group < 11; group++) {
    base.capabilities.push(capability("group" + group, "Functional domain " + group, "root", 1));
    for (let flow = group * 8; flow < (group + 1) * 8; flow++) {
      const file = "src/flow" + flow + ".py";
      base.capabilities.push(capability("flow" + flow, "Functional workflow " + flow, "group" + group, 2, {
        paths: [file], files: [file], own_lines: 5,
        features: Array.from({length: flow < 27 ? 4 : 3}, (_, step) => ({id: "step" + step,
          label: "Workflow " + flow + " detailed step " + step,
          description: "A functional step follows its owning workflow."}))
      }));
    }
  }
  base.inventory = Object.fromEntries(base.capabilities.flatMap(node => node.files.map(file => [file, {lines: 5}])));
  base.baseline = {source_files: 88, source_lines: 440};
  base.protected_files = [];
  base.name = "Broad functional tree fixture";
  base.manifest = {...base.manifest, name: base.name, checks: [], capabilities: base.capabilities.map(node => ({
    ...Object.fromEntries(["id", "label", "parent", "required", "description", "paths", "depends_on", "evidence"]
      .map(key => [key, node[key]])), ...(node.features ? {features: node.features} : {})
  }))};
  base.manifest_sha256 = crypto.createHash("sha256").update(JSON.stringify(base.manifest)).digest("hex");
  return {...base, ...planner.planCapabilities(base)};
}

function nodeRow(page, id) { return page.locator('.node-row[data-capability-id="' + id + '"]'); }

async function expandAll(page) {
  const advanced = page.locator("#advanced-display");
  if (!await advanced.evaluate(element => element.open)) await advanced.locator("summary").click();
  await page.locator("#expand-all").click();
  await settleCamera(page);
}

async function assertGeometry(page, plan) {
  const geometry = await page.evaluate(() => {
    const cards = [...document.querySelectorAll('.node-row[data-capability-id]')]
      .filter(node => node.getBoundingClientRect().width > 0);
    const nodes = Object.fromEntries(cards.map(node => {
      const rect = node.getBoundingClientRect();
      return [node.dataset.capabilityId, {x: rect.x, y: rect.y, width: rect.width, height: rect.height}];
    }));
    const links = [...document.querySelectorAll('path.tree-link')].map(link => {
      const matrix = link.getScreenCTM();
      const first = link.getPointAtLength(0), last = link.getPointAtLength(link.getTotalLength());
      const start = new DOMPoint(first.x, first.y).matrixTransform(matrix);
      const end = new DOMPoint(last.x, last.y).matrixTransform(matrix);
      return {source: link.dataset.source, target: link.dataset.target,
        start: {x: start.x, y: start.y}, end: {x: end.x, y: end.y}, length: link.getTotalLength()};
    });
    const viewport = document.getElementById('capability-tree').getBoundingClientRect();
    const sizing = document.querySelector('.automatic-sizing').getBoundingClientRect();
    return {nodes, links, viewportBottom: viewport.bottom, sizingTop: sizing.top};
  });
  assert.equal(Object.keys(geometry.nodes).length, plan.capabilities.length);
  assert(geometry.sizingTop >= geometry.viewportBottom - 1, "The automatic-sizing note must remain below the diagram");
  const rows = Object.entries(geometry.nodes);
  for (let i = 0; i < rows.length; i++) {
    const [id, a] = rows[i];
    for (const [otherId, b] of rows.slice(i + 1)) {
      const overlapX = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
      const overlapY = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
      assert(!(overlapX > 1 && overlapY > 1), "Overlapping capability cards: " + id + " and " + otherId);
    }
  }
  const near = (point, rect) => point.x >= rect.x - 10 && point.x <= rect.x + rect.width + 10 &&
    point.y >= rect.y - 10 && point.y <= rect.y + rect.height + 10;
  for (const node of plan.capabilities) {
    if (node.parent === null) continue;
    const parent = geometry.nodes[node.parent], child = geometry.nodes[node.id];

    const links = geometry.links.filter(link => link.source === node.parent && link.target === node.id);
    assert.equal(links.length, 1, "Expected one hierarchy connector for " + node.id);
    assert(links[0].length > 0 && near(links[0].start, parent) && near(links[0].end, child),
      "Connector endpoints should touch their source and target cards: " + node.id);

  }
  const siblings = plan.capabilities.filter(node => node.parent === "app").map(node => geometry.nodes[node.id]);
  assert.equal(siblings.length, 5);
  assert.equal(new Set(siblings.map(rect => Math.round(rect.y))).size, 1, "Broad domains share a row");
  assert.equal(new Set(siblings.map(rect => Math.round(rect.x))).size, 5, "Each domain owns a separate column");
}

async function settleCamera(page) {
  await page.evaluate(()=>{delete window.__cameraTestSample;delete window.__cameraTestStable;});
  await page.waitForFunction(()=>{
    const current=NanolizeCapabilityView.camera(),previous=window.__cameraTestSample;
    const same=previous&&["x","y","zoom"].every(key=>Math.abs(current[key]-previous[key])<1e-7);
    window.__cameraTestSample=current;window.__cameraTestStable=same?(window.__cameraTestStable||0)+1:0;
    return !current.transitioning&&window.__cameraTestStable>=4;
  },null,{polling:"raf",timeout:5000});
}

async function frameFits(page,vertical=true) {
  return page.locator("#capability-tree").evaluate((canvas,vertical)=>{
    const viewport=canvas.getBoundingClientRect(),stage=canvas.querySelector(".tree-stage").getBoundingClientRect();
    return stage.left>=viewport.left-1&&stage.right<=viewport.left+canvas.clientWidth+1&&
      (!vertical||(stage.top>=viewport.top-1&&stage.bottom<=viewport.top+canvas.clientHeight+1));
  },vertical);
}

async function exercise(page, plan, output, mode) {
  const errors = [], consoleErrors = [], requests = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") consoleErrors.push(message.text()); });
  page.on("request", request => requests.push(request.url()));
  await page.goto(pathToFileURL(path.join(output, mode + ".html")).href, {waitUntil: "load"});
  assert.equal(await page.locator("#workflow-mode").count(), 0, "The unified flow has no prune/rewrite selector");
  assert.equal(await page.locator("#workflow-heading").innerText(), "Select capabilities and rewrite");
  if (mode === "public") {
    assert.equal(await page.locator("body").getAttribute("data-nanolize-public"), "true");
    assert((await page.locator(".public-banner").innerText()).includes("2030-01-02 03:04:05 UTC"));
  }
  const initialVisible = await page.locator(".node-row[data-capability-id]:visible").count();
  assert(initialVisible > 0 && initialVisible < plan.capabilities.length,
    "The initial overview should disclose coarse modules rather than every capability");
  assert.equal(await page.locator(".function-node").count(), 0);
  assert(await page.locator("#scope-breadcrumbs").isVisible());
  await page.screenshot({path: path.join(output, mode + "-overview.png"), fullPage: true});
  await expandAll(page);
  assert.equal(await page.locator(".node-row[data-capability-id]:visible").count(), plan.capabilities.length);
  await assertGeometry(page, plan);
  assert.equal(await page.locator("#fit-tree").innerText(), "Fit frame");
  assert(await frameFits(page,false),
    "The initial desktop tree should fit its depth columns without horizontal panning");
  assert.equal(await page.evaluate(() => globalThis.treeInjected), undefined, "Labels must remain text");

  const initialSource = await page.locator("#line-summary").innerText();
  const initialKept = await page.locator("#kept-value").innerText();
  await page.evaluate(() => NanolizeCapabilityView.focus("runtime"));
  assert.equal(await page.locator(".node-row[data-capability-id]:visible").count(), plan.capabilities.length, "Inspecting preserves other open branches");
  assert.equal(await page.locator("#line-summary").innerText(), initialSource, "Drilling into a group must not remove source");
  assert.equal(await page.locator("#kept-value").innerText(), initialKept, "Drilling into a group must not remove capabilities");
  await page.locator("#collapse-all").click();
  await page.locator("#tree-search").fill("Weighted token sampler");
  assert(await nodeRow(page, "sampler").isVisible());
  assert((await page.locator(".node-row[data-capability-id]:visible").count()) <= 13);
  assert.equal(await page.locator("#line-summary").innerText(), initialSource);
  await page.locator("#tree-search").fill("");
  await expandAll(page);

  await page.locator("#fit-tree").click();
  const fitZoom = parseFloat(await page.locator("#zoom-level").innerText());
  await page.locator("#zoom-in").click();
  await settleCamera(page);
  assert(parseFloat(await page.locator("#zoom-level").innerText()) > fitZoom);
  await page.locator("#capability-tree").focus();
  const beforeKey = parseFloat(await page.locator("#zoom-level").innerText());
  await page.locator("#capability-tree").press("+");
  await settleCamera(page);
  assert(parseFloat(await page.locator("#zoom-level").innerText()) > beforeKey);
  await page.locator("#capability-tree").press("-");
  await settleCamera(page);
  assert.equal(parseFloat(await page.locator("#zoom-level").innerText()), beforeKey);
  await page.locator("#capability-tree").press("0");
  assert.equal(parseFloat(await page.locator("#zoom-level").innerText()), fitZoom);
  for (let i = 0; i < 9; i++) await page.locator("#zoom-in").click();
  await settleCamera(page);
  await page.locator("#capability-tree").scrollIntoViewIfNeeded();
  const beforeDrag = await page.locator("#capability-tree").evaluate(viewport => {
    viewport.scrollLeft = Math.min(150, Math.max(0, (viewport.scrollWidth - viewport.clientWidth) / 2));
    viewport.scrollTop = Math.min(100, Math.max(0, (viewport.scrollHeight - viewport.clientHeight) / 2));
    return {x: viewport.scrollLeft, y: viewport.scrollTop, width: viewport.scrollWidth, clientWidth: viewport.clientWidth};
  });
  assert(beforeDrag.width > beforeDrag.clientWidth, "The wide fixture should support canvas panning when zoomed");
  const viewport = await page.locator("#capability-tree").boundingBox();
  const start = {x: viewport.x + viewport.width - 12, y: viewport.y + viewport.height - 15};
  await page.mouse.move(start.x, start.y); await page.mouse.down();
  await page.mouse.move(start.x - 90, start.y - 55, {steps: 6}); await page.mouse.up();
  const afterDrag = await page.locator("#capability-tree").evaluate(canvas => ({x: canvas.scrollLeft, y: canvas.scrollTop}));
  assert(afterDrag.x > beforeDrag.x + 10 || afterDrag.y > beforeDrag.y + 10, "Dragging blank canvas should pan it");
  // The tree ignores clicks for 300 ms after a pan, so that releasing a drag opens nothing. On an
  // idle machine the steps below reach the next click inside the tree before that has passed.
  await page.waitForTimeout(400);
  await page.locator("#fit-tree").click();

  assert.equal(Number(await page.locator("#kept-value").innerText()), plan.capabilities.length);
  assert.equal(await page.locator("#budget-slider, #budget-number").count(), 0);
  const required = planner.graph(plan).keepClosure(plan.capabilities.filter(node => node.required).map(node => node.id));
  assert.equal(Number(await page.locator("#kept-value").innerText()), plan.capabilities.length, "Automatic sizing must not prune functionality");
  assert.equal(await page.locator(".node-row.is-removed").count(), 0);
  for (const id of required) {
    const checkbox = nodeRow(page, id).locator(".node-check");
    assert(await checkbox.isChecked());
    if (!plan.capabilities.some(node => node.parent === id)) assert(await checkbox.isDisabled());
  }
  await page.locator('[data-filter="kept"]').click();
  assert((await page.locator(".node-row[data-capability-id]:visible").count()) > 0);
  assert.equal(Number(await page.locator("#kept-value").innerText()), plan.capabilities.length);
  assert.equal(await page.locator(".node-row.is-removed").count(), 0);
  await page.locator('[data-filter="all"]').click();
  await expandAll(page);
  await page.getByRole("button", {name: "Inspect Structured JSON report", exact: true}).click();
  await page.getByRole("button", {name: "Pin to keep", exact: true}).click();
  for (const id of ["report", "metrics", "observability", "outputs", "text"]) {
    assert(await nodeRow(page, id).locator(".node-check").isChecked(), "Pinned report needs " + id);
  }
  await page.getByRole("button", {name: "Inspect Readable reports", exact: true}).click();
  assert.equal(await page.locator('.dependency-edge[data-source="report"][data-target="metrics"]').count(), 1,
    "Inspecting a capability should reveal its cross-branch dependency");
  assert.match(await page.locator(".automatic-sizing").innerText(), /Automatic simplification/);
  await page.getByRole("button", {name: "Inspect Structured JSON report", exact: true}).click();
  await page.getByRole("button", {name: "Unpin", exact: true}).click();
  await page.getByRole("button", {name: "Inspect " + plan.capabilities.find(node => node.id === "profiler").label, exact: true}).click();
  await page.getByRole("button", {name: "Exclude module", exact: true}).click();
  assert(!(await nodeRow(page, "profiler").locator(".node-check").isChecked()));
  for (const id of ["metrics", "report", "json"]) assert(await nodeRow(page, id).locator(".node-check").isChecked());
  assert((await page.locator("#check-list").innerText()).includes("Adapt"));
  const pending = page.waitForEvent("download"); await page.locator("#export-button").click();
  const download = await pending; await download.saveAs(path.join(output, mode + "-selection.json"));
  const exported = JSON.parse(fs.readFileSync(path.join(output, mode + "-selection.json"), "utf8"));
  assert.deepEqual(exported, {schema_version: 3, manifest_sha256: plan.manifest_sha256,
    retain_percent: plan.retain_percent, locked: [], excluded: ["profiler"]});
  assert.equal(await page.locator("#check-state").innerText(), "Not run", "Selecting a node must not imply validation");

  await page.reload(); await expandAll(page); await page.locator("#fit-tree").click();
  await page.screenshot({path: path.join(output, mode + "-desktop.png"), fullPage: true});
  await page.setViewportSize({width: 390, height: 844});
  await page.locator("#fit-tree").click();
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "The page must not overflow on mobile");
  await page.screenshot({path: path.join(output, mode + "-mobile.png"), fullPage: true});
  assert.deepEqual(errors, []); assert.deepEqual(consoleErrors, []);
  assert(requests.every(url => url.startsWith("file:")), "A self-contained tree should make no network requests");
}

module.exports = {layoutFixture, expandAll, settleCamera, frameFits};

if (require.main === module) for (const mode of ["local", "public"]) {
  test("actual " + mode + " tree layout and interactions", {skip: !enabled, timeout: 90000}, async t => {
    const output = fs.mkdtempSync(path.join(os.tmpdir(), "nanolize-tree-" + mode + "-"));
    const plan = layoutFixture(); makePages(plan, output);
    t.diagnostic("Generated fixture directory: " + output);
    const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
    const browser = await chromium.launch({headless: true, executablePath: process.env.NANOLIZE_CHROMIUM_PATH,
      args: ["--no-sandbox"]});
    const page = await browser.newPage({viewport: {width: 1440, height: 1100}, acceptDownloads: true});
    page.setDefaultTimeout(10000);
    try {
      await exercise(page, plan, output, mode);
      t.diagnostic("Fixture, exported decisions and screenshots: " + output);
    } catch (error) {
      await page.screenshot({path: path.join(output, mode + "-failure.png"), fullPage: true});
      t.diagnostic("Failure screenshot: " + path.join(output, mode + "-failure.png"));
      throw error;
    } finally { await browser.close(); }
  });
}

if (require.main === module) test("a unique deep search match is inside the desktop and mobile canvas", {
  skip: !enabled, timeout: 45000
}, async t => {
  const output = fs.mkdtempSync(path.join(os.tmpdir(), "nanolize-tree-deep-search-"));
  const plan = chainFixture(); makePages(plan, output);
  const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser = await chromium.launch({headless: true, executablePath: process.env.NANOLIZE_CHROMIUM_PATH,
    args: ["--no-sandbox"]});
  const page = await browser.newPage(); page.setDefaultTimeout(10000);
  try {
    await page.goto(pathToFileURL(path.join(output, "local.html")).href);
    const originalSource = await page.locator("#line-summary").innerText();
    for (const viewport of [{width: 1440, height: 1100}, {width: 390, height: 844}]) {
      await page.setViewportSize(viewport);
      await page.locator("#tree-search").fill("");
      await page.locator("#tree-search").fill("Unique deep search target");
      const geometry = await page.evaluate(() => {
        const canvas = document.getElementById("capability-tree"), viewport = canvas.getBoundingClientRect();
        const target = document.querySelector('.node-row[data-capability-id="chain9"]').getBoundingClientRect();
        return {top: viewport.top + canvas.clientTop, bottom: viewport.top + canvas.clientTop + canvas.clientHeight,
          left: viewport.left + canvas.clientLeft, right: viewport.left + canvas.clientLeft + canvas.clientWidth,
          target: {top: target.top, bottom: target.bottom, left: target.left, right: target.right}};
      });
      assert(geometry.target.top >= geometry.top - 1 && geometry.target.bottom <= geometry.bottom + 1 &&
        geometry.target.left >= geometry.left - 1 && geometry.target.right <= geometry.right + 1,
      "The unique deep match must be fully visible inside the canvas at " + viewport.width + "px");
      assert.match(await page.locator("#tree-map-summary").innerText(), /Search: 1 match/);
      assert.equal(await page.locator("#line-summary").innerText(), originalSource, "Search must not change the source scope");
      await page.screenshot({path: path.join(output, "deep-search-" + viewport.width + ".png"), fullPage: true});
    }
    t.diagnostic("Deep-chain fixture and screenshots: " + output);
  } catch (error) {
    await page.screenshot({path: path.join(output, "failure.png"), fullPage: true});
    t.diagnostic("Deep search failure screenshot: " + path.join(output, "failure.png"));
    throw error;
  } finally { await browser.close(); }
});

if (require.main === module) test("hundreds of functional leaves start coarse and remain available in the full tree", {
  skip: !enabled, timeout: 60000
}, async t => {
  const output = fs.mkdtempSync(path.join(os.tmpdir(), "nanolize-tree-broad-"));
  const plan = broadFixture(); makePages(plan, output);
  const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser = await chromium.launch({headless: true, executablePath: process.env.NANOLIZE_CHROMIUM_PATH,
    args: ["--no-sandbox"]});
  const page = await browser.newPage({viewport: {width: 1512, height: 1080}});
  const errors = []; page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(10000);
  try {
    await page.goto(pathToFileURL(path.join(output, "local.html")).href);
    assert((await page.locator(".node-row").count()) <= 13);
    assert.equal(await page.locator(".function-node").count(), 0);
    // Before: the first frame was fitted whole. Eleven domains in a row are in view at 27% then, where no
    // label can be read (a real report opened at 28% on a desktop and at 9% on a phone). The map opens on
    // the project root at a zoom its cards can be read at; Fit frame shows all the domains.
    const opened = await page.locator("#capability-tree").evaluate(canvas => {
      const frame = canvas.getBoundingClientRect(), root = canvas.querySelector('.tree-item[data-capability-id="root"]');
      const box = root.getBoundingClientRect(), label = root.querySelector(".node-label").getBoundingClientRect();
      return {zoom: NanolizeCapabilityView.camera().zoom, overview: canvas.classList.contains("is-map-overview"),
        dx: box.left + box.width / 2 - (frame.left + canvas.clientLeft + canvas.clientWidth / 2),
        inside: box.top >= frame.top && box.bottom <= frame.top + canvas.clientHeight, label: label.height};
    });
    assert(opened.zoom === .65 && !opened.overview && Math.abs(opened.dx) < 2 && opened.inside && opened.label >= 12,
      "The broad tree opens on its root, readable: " + JSON.stringify(opened));
    assert(!(await frameFits(page, false)), "Eleven domains are wider than the first view");
    await page.locator("#fit-tree").click();
    assert(await frameFits(page), "Fit frame brings all broad domains into view");
    assert((await page.evaluate(() => NanolizeCapabilityView.camera().zoom)) < .3);
    await page.evaluate(() => NanolizeCapabilityView.overview());
    assert.equal(await page.evaluate(() => NanolizeCapabilityView.camera().zoom), .65, "The overview returns to the opening view");
    const originalScope = await page.locator("#kept-value").innerText();
    await expandAll(page);
    assert.equal(await page.locator(".node-row").count(), 391);
    assert.equal(await page.locator(".function-node").count(), 291);
    assert.equal(await page.locator("#kept-value").innerText(), originalScope);
    assert.equal(await page.locator("#fit-tree").innerText(), "Fit frame");
    const initial = await page.locator("#capability-tree").evaluate(canvas => {
      const viewport = canvas.getBoundingClientRect();
      const root = document.querySelector('.node-row[data-capability-id="root"]').getBoundingClientRect();
      const cards = [...canvas.querySelectorAll(".tree-item")].map(item => ({
        x: parseFloat(item.style.left), y: parseFloat(item.style.top),
        width: parseFloat(item.style.width), height: parseFloat(item.style.height)
      }));
      return {clientWidth: canvas.clientWidth, scrollWidth: canvas.scrollWidth,
        clientHeight: canvas.clientHeight, scrollHeight: canvas.scrollHeight, top: canvas.scrollTop,
        rootVisible: root.left >= viewport.left && root.right <= viewport.left + canvas.clientWidth &&
          root.top >= viewport.top && root.bottom <= viewport.top + canvas.clientHeight,
        geometryWidth: parseFloat(canvas.querySelector(".tree-stage").style.width), cards};
    });
    assert(initial.rootVisible, "The explicitly expanded project root starts inside the visible frame");
    assert(await frameFits(page,false), "Hundreds of leaves must not require horizontal panning to read depth columns");
    assert(initial.geometryWidth < 8000, "Domains reserve columns while modules stack vertically within each domain");
    for (let index = 0; index < initial.cards.length; index++) {
      const a = initial.cards[index];
      for (const b of initial.cards.slice(index + 1)) {
        assert(a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y,
          "Broad-tree cards must not overlap");
      }
    }
    await page.locator("#capability-tree").evaluate(canvas => {
      const viewport=canvas.getBoundingClientRect(),leaf=canvas.querySelector('.node-row[data-capability-id="$function:flow87:id:step2"]').getBoundingClientRect();
      canvas.scrollTop+=leaf.bottom-viewport.top-canvas.clientHeight+20;
    });
    assert(await page.locator("#capability-tree").evaluate(canvas => {
      const viewport = canvas.getBoundingClientRect();
      const leaf = document.querySelector('.node-row[data-capability-id="$function:flow87:id:step2"]').getBoundingClientRect();
      return leaf.top >= viewport.top && leaf.bottom <= viewport.top + canvas.clientHeight;
    }), "Vertical scrolling should reach the final functional step");
    await page.locator("#fit-tree").click();
    assert(await frameFits(page), "Fit frame brings the entire current graph back into view");
    const scope = await page.locator("#kept-value").innerText();
    await page.locator("#tree-search").fill("Workflow 87 detailed step 2");
    assert(await nodeRow(page, "$function:flow87:id:step2").isVisible());
    assert.equal(await page.locator(".node-row").count(), 391, "Search retains all previously expanded branches");
    assert.equal(await page.locator("#kept-value").innerText(), scope);
    await page.locator("#tree-search").fill("");
    await page.locator("#function-focus").selectOption("group10");
    await settleCamera(page);
    assert.equal(await page.locator(".node-row").count(), 391, "Jumping to a group preserves neighbouring branches");
    assert.equal(await page.evaluate(() => NanolizeCapabilityView.navigation().focusId), "group10");
    assert.equal(await page.locator("#kept-value").innerText(), scope);
    await page.locator("#clear-function-focus").click();
    await settleCamera(page);
    await expandAll(page);
    assert.equal(await page.locator(".node-row").count(), 391);
    await page.locator("#function-depth").selectOption("modules");
    assert.equal(await page.locator(".node-row").count(), plan.capabilities.length);
    await page.locator("#function-depth").selectOption("detailed");
    assert.equal(await page.locator(".node-row").count(), 391);
    await page.locator("#tree-heading").evaluate(element => element.scrollIntoView({block: "start"}));
    await page.screenshot({path: path.join(output, "broad-desktop.png")});
    await page.setViewportSize({width: 390, height: 844});
    await page.locator("#fit-tree").click();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "No mobile page overflow");
    // A queued resize callback must not overwrite a newer explicit Fit action.
    await page.waitForTimeout(200);
    await settleCamera(page);
    assert(await frameFits(page), "Explicit Fit frame should fit the full tree even on a narrow screen");
    assert.deepEqual(errors, []);
    t.diagnostic("Broad-tree fixture and screenshot: " + output);
  } catch (error) {
    await page.screenshot({path: path.join(output, "failure.png"), fullPage: true});
    t.diagnostic("Broad-tree failure artifacts: " + output); throw error;
  } finally { await browser.close(); }
});
