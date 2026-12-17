// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// Optional offline browser QA. Uses the same NANOLIZE_PLAYWRIGHT_MODULE,
// NANOLIZE_CHROMIUM_PATH and NANOLIZE_BROWSER_PYTHON environment as browser_tree_smoke.cjs.
const assert = require("node:assert/strict");
const {test} = require("node:test");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {spawnSync} = require("node:child_process"), {pathToFileURL} = require("node:url");
const {layoutFixture, expandAll, settleCamera} = require("./browser_tree_smoke.cjs");
const planner = require("../src/nanolize/assets/planner.js");
const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

test("offline functional graph preserves selection, handles cycles, and exposes steps only as details", {
  skip: !enabled, timeout: 90000
}, async t => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "nanolize-understanding-ui-"));
  const base = layoutFixture();
  base.capabilities.find(node => node.id === "metrics").depends_on.push("report");
  base.capabilities.find(node => node.id === "decode").features = [{id: "step", label: "Unique decoding step",
    description: "A workflow step; never an independently removable capability."}];
  // The block of a manifest bound to a structure index, as the manifest holds it: a view written to a file
  // (write_capability_view) holds it whole, a public page and the page of a review the whitelist of
  // public_view._public_understanding. Three keys stand for what must never be published (a symbol name, a
  // file's digest, a diagnostic's text).
  base.understanding = {schema_version: 2, provider: "codegraph", review_status: "owner_reviewed", behavior_verified: false,
    graph_sha256: "7".repeat(64), tool: {version: "1.6.4", extraction_version: "29"}, ownership_sha256: "8".repeat(64),
    source: {git_head: "a".repeat(40), content_sha256: "b".repeat(64), files: {"private-source.py": "c".repeat(64)}},
    nodes: [{capability_id: "decode", kind: "capability", files: 3, indexed_files: 2, symbols: 9},
      {capability_id: "moe", kind: "capability", files: 1, indexed_files: 1, symbols: 4, symbol_names: ["PRIVATE_SYMBOL_NAME"]}],
    diagnostics: [{code: "not_indexed", message: "/private/diagnostic/not-for-public"}],
    coverage: {source_files: base.baseline.source_files, mapped_source_files: base.baseline.source_files - 1, unmapped_source_files: 1,
      unindexed_source_files: 1},
    relations: [{source: "moe", target: "multimodal", kind: "related", evidence: "extracted", counts: {imports: 2, calls: 3}, from_init: 1, modules: 1}]};
  base.manifest.understanding = base.understanding;
  // A bound manifest that declares no checks cannot start: the page holds Submit back.
  base.manifest = {...base.manifest, checks: []};
  base.manifest_sha256 = require("node:crypto").createHash("sha256").update(JSON.stringify(base.manifest)).digest("hex");
  const plan = {...base, ...planner.planCapabilities(base)};
  const verification = {status: "unverified", tests: {passed: 1, failed: 0, not_run: 1},
    capability_results: plan.selection.kept.map(id => ({id, status: "unverified"}))};
  const script = ["import json,sys", "from pathlib import Path", "from nanolize.viewer import write_capability_view",
    "from nanolize.public_view import render_public_preview", "d=json.load(sys.stdin); out=Path(sys.argv[1])",
    "write_capability_view(d['plan'],out/'graph.html',d['verification'],execution={'mode':'portal','portal_url':'https://example.invalid/execute','operation_contract_digest':'d'*64})",
    "(out/'public.html').write_bytes(render_public_preview(out/'graph.html','2030-01-02T03:04:05Z'))",
    // A page with the scope check of the selection it opens with, in classes and counts (public_view._public_scope_check).
    "write_capability_view({**d['plan'],'scope_check':d['scope']},out/'checked.html',d['verification'])",
    "(out/'checked-public.html').write_bytes(render_public_preview(out/'checked.html','2030-01-02T03:04:05Z'))",
    "d['plan'].pop('understanding'); d['plan']['manifest'].pop('understanding'); write_capability_view(d['plan'],out/'tree.html')"].join("\n");
  // What a report of scope_check.py holds beside its counts stands for what must never be published.
  const scope = {schema_version: 1, operation: "scope_check", mode: "block", index: "read", without_index: {missing: [], reduced: []},
    kept_uses_removed: [{source: "private-source.py", target: "private-target.py", sites: [{line: 73519, name: "PRIVATE_SCOPE_SYMBOL"}]}],
    counts: {kept_uses_removed: {pairs: 1, sites: 3}, init_imports_removed_module: {imports: 2}, init_reexports_removed: {pairs: 0},
      runs_at_import: {imports: 1, with_registrations: 1, calls: 8}, undeclared_dependencies: {pairs: 27}, interface_gaps: {capabilities: 0, symbols: 0},
      hints: {pairs: 2, pairs_without_fact: 1}, unreachable_resources: {files: 157, named: 46, named_by_name: 10}, readiness: {status: "not_run"},
      bind_missing: {holds: false}}};
  const rendered = spawnSync(process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv/bin/python"), ["-c", script,
    directory], {cwd: ROOT, env: {...process.env, PYTHONPATH: path.join(ROOT, "src")},
    input: JSON.stringify({plan, verification, scope}), encoding: "utf8"});
  assert.equal(rendered.status, 0, rendered.stderr);
  const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser = await chromium.launch({headless: true, executablePath: process.env.NANOLIZE_CHROMIUM_PATH, args: ["--no-sandbox"]});
  const page = await browser.newPage({viewport: {width: 1440, height: 1100}, acceptDownloads: true});
  const errors = [], requests = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => requests.push(request.url()));
  page.setDefaultTimeout(10000);
  try {
    await page.goto(pathToFileURL(path.join(directory, "graph.html")).href);
    assert.equal(await page.evaluate(() => NanolizeCapabilityView.viewMode()), "tree");
    assert((await page.locator(".node-row").count()) < plan.capabilities.length);
    assert.equal(await page.locator(".function-node").count(), 0);
    await page.locator('[data-view-mode="graph"]').click();
    await expandAll(page);
    assert.equal(await page.locator(".node-row").count(), plan.capabilities.length + 1);
    assert.equal(await page.locator(".function-node").count(), 1);
    assert.equal(await page.locator("#relationship-filter").inputValue(), "selected");
    const initialScope = await page.locator("#line-summary").innerText();
    const initialEvidence = await page.locator("#verification-note").innerText();
    const selectedRelations = await page.locator(".relationship-edge").count();
    for (const mode of ["required", "all", "selected"]) {
      await page.locator("#relationship-filter").selectOption(mode);
      assert.equal(await page.locator(".node-row").count(), plan.capabilities.length + 1);
      assert.equal(await page.locator("#line-summary").innerText(), initialScope);
      assert.equal(await page.locator("#verification-note").innerText(), initialEvidence);
    }
    const initialDownloadPromise = page.waitForEvent("download");
    await page.locator("#export-button").click();
    const initialDownload = await initialDownloadPromise;
    const initialExportPath = path.join(directory, "unchanged-selection.json");
    await initialDownload.saveAs(initialExportPath);
    assert.deepEqual(JSON.parse(fs.readFileSync(initialExportPath, "utf8")), {schema_version: 3,
      manifest_sha256: plan.manifest_sha256, retain_percent: plan.retain_percent, locked: [], excluded: []});
    await page.locator("#relationship-filter").selectOption("all");
    assert(await page.locator(".relationship-edge").count() > selectedRelations);
    assert(await page.locator(".edge-related").count());
    assert(await page.locator(".edge-depends_on").count());
    assert(await page.locator(".edge-hierarchy").count());
    const summaryText = await page.locator("#understanding-summary").textContent();
    assert(summaryText.includes("Structure index"));
    assert(summaryText.includes("Bound to the reviewed manifest"));
    assert(summaryText.includes("codegraph 1.6.4"));
    assert(summaryText.includes("1 source file without an index entry"));
    assert(!/graphify|communit|draft/i.test(summaryText));
    assert((await page.locator('.edge-related[data-source="moe"] title').textContent()).includes("2 imports · 3 calls · 1 written in an __init__.py · 1 whole-module import · Structure index"));
    await page.evaluate(() => NanolizeCapabilityView.inspect("moe"));
    const inspected = await page.locator("#detail-content").innerText();
    assert(inspected.includes("This capability references it: 2 imports · 3 calls"));
    assert(inspected.includes("1 of 1 file indexed · 4 symbols") && inspected.includes("src/moe.py"));
    assert(await page.locator("#submit-button").isDisabled());
    assert.equal(await page.locator("#submit-button").innerText(), "Checks needed");
    assert((await page.locator("#execution-panel").innerText()).includes("declares no verification checks"));
    assert.equal(await page.evaluate(() => globalThis.treeInjected), undefined);
    const geometry = await page.locator(".tree-item").evaluateAll(items => items.map(item => {
      const box = item.getBoundingClientRect(); return {x: box.x, y: box.y, width: box.width, height: box.height};
    }));
    for (let i = 0; i < geometry.length; i++) for (const b of geometry.slice(i + 1)) {
      const a = geometry[i]; assert(a.x + a.width <= b.x + 1 || b.x + b.width <= a.x + 1 ||
        a.y + a.height <= b.y + 1 || b.y + b.height <= a.y + 1, "Rendered cards overlap");
    }
    const initial = await page.locator("#line-summary").innerText();
    await page.locator('[data-view-mode="tree"]').click();
    assert(await page.locator("#relationship-controls").isHidden());
    assert.equal(await page.locator("#fit-tree").innerText(), "Fit frame");
    assert.equal(await page.locator(".function-node").count(), 1);
    assert.equal(await page.locator("#line-summary").innerText(), initial);
    assert(await page.locator("#capability-tree").evaluate(canvas => {
      const cards = new Map([...canvas.querySelectorAll(".tree-item")].map(item => [item.dataset.capabilityId, item.getBoundingClientRect()]));
      return [...canvas.querySelectorAll("path.tree-link")].every(link =>
        cards.get(link.dataset.target).left >= cards.get(link.dataset.source).right - 1 ||
        cards.get(link.dataset.target).top >= cards.get(link.dataset.source).bottom - 1);
    }), "The functional tree of a plan with a structure block must use the same branching hierarchy as ordinary plans");
    await page.locator('[data-view-mode="graph"]').click();
    assert(await page.locator("#relationship-controls").isVisible());
    assert.equal(await page.locator("#fit-tree").innerText(), "Fit frame");
    assert.equal(await page.locator("#line-summary").innerText(), initial);
    assert((await page.locator("#verification-note").innerText()).includes("1 passed"));
    await page.evaluate(() => NanolizeCapabilityView.inspect("json"));
    await page.getByRole("button", {name: "Pin to keep", exact: true}).click();
    assert.equal(await page.locator("#line-summary").innerText(), initial);
    assert((await page.locator("#verification-note").innerText()).includes("Selection changed"),
      "New choices invalidate attached evidence even when the retained source set is unchanged");
    await page.locator("#reset-button").click();
    await page.locator("#tree-search").fill("Unique decoding step");
    assert(await page.locator('.function-node[data-capability-id="$function:decode:id:step"]').isVisible());
    assert.equal(await page.locator("#line-summary").innerText(), initial,
      "Searching hidden workflow details must not change the selected scope");
    await page.locator("#tree-search").fill("");
    await page.evaluate(() => NanolizeCapabilityView.inspect("prefill"));
    assert((await page.locator("#detail-content").innerText()).includes("Unique lines"));
    await page.evaluate(() => NanolizeCapabilityView.inspect("decode"));
    assert((await page.locator("#detail-content").innerText()).includes("Group LOC"));
    await page.getByRole("button", {name: "Unique decoding step", exact: true}).click();
    assert((await page.locator("#detail-description").innerText()).includes("workflow step"));
    assert.equal(await page.locator(".function-node").count(), 1);
    assert.equal(await page.locator("#detail-actions input").count(), 0);
    assert.equal(await page.locator("#budget-slider, #budget-number").count(), 0);
    await page.evaluate(() => NanolizeCapabilityView.inspect("metrics"));
    assert(await page.getByRole("button", {name: "Exclude module", exact: true}).isDisabled());
    await page.evaluate(() => NanolizeCapabilityView.inspect("profiler"));
    await page.getByRole("button", {name: "Exclude module", exact: true}).click();
    assert(!(await page.locator('.node-row[data-capability-id="profiler"] .node-check').isChecked()));
    for (const id of ["metrics", "report", "json"]) {
      assert(await page.locator('.node-row[data-capability-id="' + id + '"] .node-check').isChecked());
    }
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#export-button").click();
    const download = await downloadPromise; const exportedPath = path.join(directory, "selection.json");
    await download.saveAs(exportedPath);
    assert.deepEqual(JSON.parse(fs.readFileSync(exportedPath, "utf8")), {schema_version: 3,
      manifest_sha256: plan.manifest_sha256, retain_percent: plan.retain_percent, locked: [], excluded: ["profiler"]});
    await page.locator("#reset-button").click();
    // What a removal breaks: leaving out a capability that kept code references is said at once, from the
    // relation's counts (this page is opened from a file: it has nobody to ask for the places, and lists none).
    assert(await page.locator("#scope-references").isHidden());
    await page.evaluate(() => NanolizeCapabilityView.inspect("multimodal"));
    await page.getByRole("button", {name: "Exclude module", exact: true}).click();
    assert((await page.locator("#toast").innerText()).includes("1 kept capability still references what was left out"));
    const broken = await page.locator("#scope-references").innerText();
    assert(broken.includes("Kept code references what this selection leaves out"));
    assert(broken.includes("Mixture of experts (kept) references Image and text inputs (left out): 2 imports · 3 calls: 4 in ordinary files, 1 written in an __init__.py · 1 whole-module import."));
    assert.equal(await page.locator("#scope-references .relation-sites").count(), 0);
    assert.equal(await page.locator('.relationship-edge.is-broken[data-source="moe"][data-target="multimodal"]').count(), 1);
    assert((await page.locator("#detail-content").innerText()).includes("That capability is kept and this one is left out."));
    await page.locator("#reset-button").click();
    assert(await page.locator("#scope-references").isHidden());
    assert.equal(await page.locator(".relationship-edge.is-broken").count(), 0);
    await page.evaluate(() => NanolizeCapabilityView.inspect("json"));
    const pin = page.getByRole("button", {name: "Pin to keep", exact: true});
    await pin.focus(); await pin.press("Enter");
    for (const id of ["metrics", "report", "text"]) assert(await page.locator('.node-row[data-capability-id="' + id + '"] .node-check').isChecked());
    assert(await page.locator("#submit-button").isDisabled(), "Planning changes cannot start a bound manifest without checks");
    await page.locator("#reset-button").click();
    await page.locator("#fit-tree").click();
    await page.screenshot({path: path.join(directory, "desktop.png"), fullPage: true});
    await page.locator("#capability-tree").focus();
    const oldZoom = await page.locator("#zoom-level").innerText();
    await page.locator("#capability-tree").press("+");
    await settleCamera(page);
    assert.notEqual(await page.locator("#zoom-level").innerText(), oldZoom);
    await page.locator("#capability-tree").press("0");
    await page.setViewportSize({width: 390, height: 844});
    await page.emulateMedia({reducedMotion: "reduce"});
    await page.locator("#fit-tree").click();
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.screenshot({path: path.join(directory, "mobile.png"), fullPage: true});
    await page.goto(pathToFileURL(path.join(directory, "public.html")).href);
    assert.equal(await page.evaluate(() => NanolizeCapabilityView.viewMode()), "tree");
    assert(await page.locator("#submit-button").isDisabled());
    const publicData = await page.locator("#nanolize-data").textContent();
    assert(!publicData.includes("PRIVATE_SYMBOL_NAME") && !publicData.includes("private-source.py") && !publicData.includes("/private/diagnostic"));
    assert(!publicData.includes("7".repeat(64)) && !publicData.includes("8".repeat(64)) && !publicData.includes("extraction_version"));
    assert((await page.locator(".node-row").count()) < plan.capabilities.length);
    await page.screenshot({path: path.join(directory, "public-mobile.png"), fullPage: true});
    // The scope check of the opening selection: its classes with their counts, the one that holds a submission
    // back marked, and the page's own list only once the selection is another one. Nothing a finding names.
    for (const name of ["checked.html", "checked-public.html"]) {
      await page.setViewportSize({width: 1440, height: 1100});
      await page.goto(pathToFileURL(path.join(directory, name)).href);
      const data = await page.locator("#nanolize-data").textContent();
      if (name === "checked-public.html") assert(!data.includes("PRIVATE_SCOPE_SYMBOL") && !data.includes("private-target.py") && !data.includes("73519"));
      assert.equal(await page.locator("#scope-references .scope-check h2").innerText(), "Scope check");
      assert.deepEqual(await page.locator("#scope-references .scope-classes > li").evaluateAll(rows => rows.map(row => row.dataset.class)),
        ["kept_uses_removed", "init_imports_removed_module", "runs_at_import", "undeclared_dependencies", "hints", "unreachable_resources"]);
      assert.equal(await page.locator("#scope-references .scope-blocks.is-blocking").innerText(), "Holds a submission back until a written reason is given.");
      assert.equal(await page.locator("#scope-references .scope-own").count(), 0);
      assert.equal(await page.locator("#scope-references .scope-findings").count(), 0, "a page from a file has nobody to ask for findings");
      await page.evaluate(() => NanolizeCapabilityView.inspect("multimodal"));
      await page.getByRole("button", {name: "Exclude module", exact: true}).click();
      assert((await page.locator("#scope-references .scope-check-stale").innerText()).startsWith("You changed the selection."));
      assert.equal(await page.locator("#scope-references .scope-own").count(), 1);
      await page.locator("#reset-button").click();
      assert.equal(await page.locator("#scope-references .scope-check-stale").count(), 0);
      await page.locator("#scope-references").screenshot({path: path.join(directory, name.replace(".html", "") + "-scope.png")});
      await page.setViewportSize({width: 390, height: 844});
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "the scope check fits a narrow page");
      await page.locator("#scope-references").screenshot({path: path.join(directory, name.replace(".html", "") + "-scope-mobile.png")});
    }
    await page.goto(pathToFileURL(path.join(directory, "tree.html")).href);
    assert.equal(await page.evaluate(() => NanolizeCapabilityView.viewMode()), "tree");
    assert.equal(await page.locator(".function-node").count(), 0);
    assert(await page.locator("#understanding-controls").isHidden());
    assert(await page.locator("#relationship-controls").isHidden());
    assert.deepEqual(errors, []);
    assert(requests.every(url => url.startsWith("file:")), "Offline viewer must not make network requests");
    t.diagnostic("Screenshots and real exported selection: " + directory);
  } catch (error) {
    await page.screenshot({path: path.join(directory, "failure.png"), fullPage: true});
    t.diagnostic("Failure artifacts: " + directory); throw error;
  } finally { await browser.close(); }
});
