// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* Optional real-browser check of the overview page of a live run dashboard: the path of a run its owner
 * attends, from the link to a submitted job (no model call).
 * NANOLIZE_PLAYWRIGHT_MODULE=/path/to/playwright NANOLIZE_CHROMIUM_PATH=/path/to/chromium \
 *   node --test tests/browser_overview_smoke.cjs
 * NANOLIZE_BROWSER_PYTHON selects an installed nanolize interpreter; otherwise .venv/bin/python.
 * The fixture repository, the dashboard and the review state live in a new temporary directory.
 * The Submit it presses starts a real job of that review, whose author is a stand-in script; the test
 * waits for the job to end (and cancels one that does not) before it stops the services.
 * The review's agent (its chat and its advice) is a stand-in too: a script named codex, first on the PATH of the
 * services, that answers a request for advice with two ways to choose and a message with a selection.
 */
const assert = require("node:assert/strict");
const path = require("node:path");
const readline = require("node:readline");
const {spawn} = require("node:child_process");
const {test} = require("node:test");

const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

// A live run dashboard whose scope stage waits for its owner: a local review over a repository of a required
// core, a group of two output formats (one needs the other) and one more optional capability.
const SERVER = String.raw`
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from nanolize import run_dashboard as rd
from nanolize.execution_server import start_execution_review, stop_execution_review

base = Path(tempfile.mkdtemp())
root = base / "repo"
root.mkdir()
(root / "core.py").write_text("def answer():\n    return 42\n")
(root / "json_out.py").write_text("import json\n\ndef dump(value):\n    return json.dumps(value)\n")
(root / "table.py").write_text("from json_out import dump\n\ndef table(rows):\n    return [dump(row) for row in rows]\n")
(root / "extra.py").write_text("def optional():\n    return True\n")
(root / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
(root / "test_json.py").write_text("from json_out import dump\nassert dump([1]) == '[1]'\n")
(root / "test_table.py").write_text("from table import table\nassert table([[1], [2]]) == ['[1]', '[2]']\n")
(root / "test_extra.py").write_text("from extra import optional\nassert optional() is True\n")
for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]):
    subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
manifest = base / "manifest.json"
manifest.write_text(json.dumps({"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
    {"id": "core", "label": "Core", "required": True, "paths": ["core.py"], "description": "Answers."},
    {"id": "formats", "label": "Output formats"},
    {"id": "json", "label": "JSON output", "parent": "formats", "paths": ["json_out.py"]},
    {"id": "table", "label": "Table output", "parent": "formats", "paths": ["table.py"], "depends_on": ["json"]},
    {"id": "extra", "label": "Extra", "paths": ["extra.py"]}],
    # A selection starts only where every kept leaf has a check of its own.
    "checks": [{"name": name, "argv": [sys.executable, "-B", "test_" + name + ".py"], "capabilities": [name],
                "inputs": ["test_" + name + ".py"], "compare": "output"} for name in ("core", "json", "table", "extra")]}))
state = base / "state"
# No model: the job's author is a script that writes each source file again as it was.
runner = base / "runner.py"
runner.write_text("import shutil, sys\nsys.stdin.read()\nfor name in ('core.py', 'json_out.py', 'table.py', 'extra.py'):\n"
                  "    shutil.copy(%r + '/' + name, sys.argv[1] + '/' + name)\n" % str(root))
# No model for the review's agent either: a stand-in in codex's place reads what it is asked and answers by it.
stub = base / "bin" / "codex"
stub.parent.mkdir()
stub.write_text("#!" + sys.executable + """
import json, pathlib, sys
argv = sys.argv[1:]
prompt = sys.stdin.read()
context = next(json.loads(line) for line in prompt.splitlines() if line.startswith('{"repository"'))
if "asked for advice" in prompt.split("\\n", 1)[0]:
    answer = {"options": [
        {"title": "Core only", "when": "You only need the answer.", "summary": "Keeps the core and leaves the rest out.",
         "selection": {"locked": [], "excluded": ["formats", "json", "table", "extra"], "carried": []}},
        {"title": "Everything, formats as they are", "when": "You need the output formats and cannot test them here.",
         "summary": "Keeps everything; the two output formats stay the original's code.",
         "selection": {"locked": [], "excluded": [], "carried": ["json", "table"]}}]}
else:
    chosen = context["selection"]
    answer = {"reply": "Extra stays kept now.", "view": "extra",
              "selection": {**chosen, "carried": sorted({*chosen["carried"], "extra"})}}
pathlib.Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(answer))
""")
stub.chmod(0o755)
os.environ["PATH"] = str(stub.parent) + os.pathsep + os.environ.get("PATH", "")  # the only codex in reach of this review
dashboard = rd.start_run_dashboard(root, state, title="Tiny project")
try:
    review = start_execution_review(root, manifest, state, runner_argv=[sys.executable, str(runner), "{worktree}"],
                                    allow_execution=True, strategy="fixed", public=False)
    try:
        rd.record_run_progress(state, dashboard["run_id"], "discover", "done", summary="Mapped the repository")
        rd.record_run_progress(state, dashboard["run_id"], "scope", "active", review_id=review["review_id"])
        print(dashboard["url"], flush=True)
        sys.stdin.read()  # until the test ends
    finally:
        stop_execution_review(state, review["review_id"])
finally:
    rd.stop_run_dashboard(state, dashboard["run_id"])
    shutil.rmtree(base, ignore_errors=True)
`;

const ENDED = ["succeeded", "completed_with_gaps", "delivered_with_failures", "failed", "cancelled"];

test("the overview page draws the plan, takes the owner's selection and Submit, and leads to the run page", {skip: !enabled}, async () => {
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const server = spawn(python, ["-c", SERVER], {cwd: ROOT, env: {...process.env, PYTHONPATH: path.join(ROOT, "src")},
    stdio: ["pipe", "pipe", "inherit"]});
  const exited = new Promise(resolve => server.once("exit", resolve));
  const browser = await require(process.env.NANOLIZE_PLAYWRIGHT_MODULE).chromium.launch({headless: true,
    executablePath: process.env.NANOLIZE_CHROMIUM_PATH});
  try {
    const {value: url} = await readline.createInterface({input: server.stdout})[Symbol.asyncIterator]().next();
    assert.match(String(url), /^http:\/\/127\.0\.0\.1:[0-9]+\/\?key=[A-Za-z0-9_-]+$/);  // the link, with the page's key
    const origin = new URL(url).origin;
    const context = await browser.newContext({viewport: {width: 1440, height: 900}});
    const page = await context.newPage();
    const errors = [], asked = [];
    const watch = (target, name) => {
      target.on("pageerror", error => errors.push(name + ": " + error.message));
      target.on("console", message => { if (message.type() === "error") errors.push(name + " console: " + message.text()); });
      target.on("request", request => asked.push(request.url()));
    };
    watch(page, "overview");
    // What the page's own service answers for a route, asked from the page (its cookie goes with it).
    const ask = route => page.evaluate(async route => (await fetch(route, {cache: "no-store", headers: {Accept: "application/json"}})).json(), route);
    // How much of the canvas is drawn: the pixels that are not of its most common color.
    const drawn = () => page.$eval("#sky", canvas => {
      const {width, height} = canvas;
      if (!width || !height) return {width, height, drawn: 0};
      const pixels = new Uint32Array(canvas.getContext("2d").getImageData(0, 0, width, height).data.buffer), counts = new Map();
      for (const value of pixels) counts.set(value, (counts.get(value) || 0) + 1);
      return {width, height, drawn: pixels.length - Math.max(...counts.values())};
    });
    const lit = async label => {
      let found = await drawn();
      for (let tries = 0; tries < 40 && found.drawn < 100; tries++) { await page.waitForTimeout(100); found = await drawn(); }
      assert.ok(found.width >= 600 && found.height >= 300, label + ": the canvas fills the stage, " + JSON.stringify(found));
      assert.ok(found.drawn >= 100, label + ": the sky is drawn, " + JSON.stringify(found));
    };
    // The scene the page says it is in (body[data-scene]), awaited through a locator: the page's policy allows no
    // eval, which waitForFunction needs. A scene that does not come is reported with what the page shows.
    const scene = async (...names) => {
      try { await page.locator(names.map(name => 'body[data-scene="' + name + '"]').join(", ")).waitFor(); } catch (error) {
        const shown = await page.evaluate(() => ({scene: document.body.dataset.scene || null, state: document.getElementById("state").textContent,
          notice: document.getElementById("notice").hidden ? null : document.getElementById("notice").textContent,
          line: document.getElementById("line").hidden ? null : document.getElementById("line").textContent}));
        throw new Error("expected the scene " + names.join(" or ") + ", the page shows " + JSON.stringify(shown) + "; errors: " + JSON.stringify(errors), {cause: error});
      }
    };

    assert.equal((await page.goto(url)).status(), 200);

    // The run waits for its owner's scope and the page can take it: the plan lies flat as a tree, a row with a
    // tick box and a name for every capability, the presets and Submit over it.
    await scene("select");
    await page.locator("#tree.on").waitFor();
    // The service answered for the cookie the link brought: the one-time key has left the address.
    assert.equal(new URL(page.url()).search, "", "the key is not kept in the address: " + page.url());
    assert.equal(await page.locator("#title").textContent(), "Tiny project");
    assert.equal(await page.locator("#select").isVisible(), true);
    assert.equal(await page.locator("#notice").isVisible(), false, "the selection is on this page: no notice sends its owner elsewhere");
    await lit("the selection");
    const plan = await ask("/api/plan");
    assert.deepEqual([plan.available, plan.phase, plan.submit_url, plan.truncated], [true, "review", "/api/jobs", false]);
    assert.deepEqual(plan.capabilities.map(item => item.id), ["core", "formats", "json", "table", "extra"]);
    const row = label => page.locator("#rows .ov-row", {has: page.locator(".ov-name", {hasText: new RegExp("^" + label + "$")})});
    const box = label => row(label).locator("input.ov-box");
    assert.equal(await page.locator("#rows .ov-row").count(), 5);
    for (const label of ["Core", "Output formats", "JSON output", "Table output", "Extra"]) assert.equal(await row(label).isVisible(), true, label);
    const kept = async () => {
      const found = /^Selected (\d+) of (\d+)\b/.exec(await page.locator(".ov-kept").textContent());
      assert.ok(found, "the count of what is kept: " + await page.locator(".ov-kept").textContent());
      return [Number(found[1]), Number(found[2])];
    };
    const settles = async expected => {
      for (let tries = 0; tries < 50 && (await kept())[0] !== expected; tries++) await page.waitForTimeout(100);
      assert.equal((await kept())[0], expected);
    };
    // The review opens with the core: the required capability is kept and cannot be left out.
    assert.deepEqual(await kept(), [1, 5]);
    assert.deepEqual([await box("Core").isChecked(), await box("Core").isDisabled()], [true, true]);
    assert.deepEqual([await box("Table output").isChecked(), await box("Table output").isDisabled()], [false, false]);
    assert.equal(await page.locator(".ov-chip", {hasText: "Core features"}).getAttribute("aria-pressed"), "true");

    // The rows stand where the sky's layout puts them: none on another, each whole on the stage, the group's
    // members under it and to its right.
    const boxes = {};
    for (const label of ["Core", "Output formats", "JSON output", "Table output", "Extra"]) boxes[label] = await row(label).boundingBox();
    const room = await page.locator("#stage").boundingBox(), labels = Object.keys(boxes);
    for (const [label, at] of Object.entries(boxes)) assert.ok(at && at.height >= 24 && at.x >= 0 && at.x + at.width <= 1440 && at.y >= room.y && at.y + at.height <= room.y + room.height, label + " " + JSON.stringify(at));
    for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
      const a = boxes[labels[i]], b = boxes[labels[j]];
      assert.ok(a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y, labels[i] + " over " + labels[j]);
    }
    assert.ok(boxes["JSON output"].y > boxes["Output formats"].y && boxes["JSON output"].x > boxes["Output formats"].x);
    // A group shuts and opens in place: with its fold mark, and from the keyboard with Enter and the arrows.
    const fold = row("Output formats").locator(".ov-fold");
    assert.equal(await fold.getAttribute("aria-expanded"), "true");
    await fold.click();
    await row("JSON output").waitFor({state: "hidden"});
    assert.deepEqual([await fold.getAttribute("aria-expanded"), await row("Table output").isVisible(), await page.locator("#rows .ov-row:visible").count()], ["false", false, 3]);
    assert.equal(await row("Output formats").locator(".ov-count").textContent(), "2");
    await box("Output formats").focus();
    await page.keyboard.press("ArrowRight");
    await row("JSON output").waitFor({state: "visible"});
    await page.keyboard.press("Enter");
    await row("JSON output").waitFor({state: "hidden"});
    await page.keyboard.press("Enter");
    await row("Table output").waitFor({state: "visible"});
    assert.equal(await page.locator("#rows .ov-row:visible").count(), 5);
    // The whole row is the target of the tick, and Space ticks the row that has the focus.
    await row("Extra").click({position: {x: Math.round(boxes.Extra.width) - 4, y: 4}});
    assert.equal(await box("Extra").isChecked(), true);
    await box("Extra").focus();
    await page.keyboard.press("Space");
    assert.equal(await box("Extra").isChecked(), false);
    // The card of a row stands in the column the tree keeps free at its side: over no row at all, under the
    // selection's controls, whole on the stage. With nothing in hand the column says what it is for.
    await row("JSON output").hover();
    await page.locator("#card.docked:not(.idle)").waitFor({state: "visible"});
    const card = await page.locator("#card").boundingBox(), controls = await page.locator("#select .ov-select-bar").boundingBox();
    assert.match(await page.locator("#card").textContent(), /^JSON output/);
    for (const label of labels) {
      const at = await row(label).boundingBox();
      assert.ok(card.x >= at.x + at.width || card.x + card.width <= at.x || card.y >= at.y + at.height || card.y + card.height <= at.y, "the card is clear of " + label + ": " + JSON.stringify([card, at]));
    }
    assert.ok(card.y >= controls.y + controls.height && card.x + card.width <= 1440 && card.y + card.height <= room.y + room.height, "the card is on the stage: " + JSON.stringify(card));
    await page.mouse.move(2, 2);
    await page.locator("#card.docked.idle").waitFor({state: "visible"});
    // A lock always shows: in a row made too narrow for its name the name is cut, and the lock is whole and inside the row.
    const narrow = await row("Core").evaluate(element => {
      const was = element.style.width;
      element.style.width = "64px";
      const lock = element.querySelector(".ov-lock").getBoundingClientRect(), own = element.getBoundingClientRect(), name = element.querySelector(".ov-name");
      const found = {lock: Math.round(lock.width), inside: lock.right <= own.right + .5 && lock.left >= own.left, cut: name.scrollWidth > name.clientWidth};
      element.style.width = was;
      return found;
    });
    assert.deepEqual(narrow, {lock: 9, inside: true, cut: true});
    // The folds the owner left are there after a reload (the browser keeps them for the plan).
    await fold.click();
    await row("JSON output").waitFor({state: "hidden"});
    await page.reload();
    await scene("select");
    await page.locator("#tree.on").waitFor();
    await row("Core").waitFor({state: "visible"});
    assert.deepEqual([await fold.getAttribute("aria-expanded"), await row("JSON output").isVisible(), await page.locator("#rows .ov-row:visible").count()], ["false", false, 3]);
    await fold.click();
    await row("Table output").waitFor({state: "visible"});
    assert.deepEqual(await kept(), [1, 5]);

    // A tick keeps a capability with what it needs (its group and the format it depends on); taken off and put
    // on again, the count changes and comes back.
    await box("Table output").click();
    await settles(4);
    assert.deepEqual([await box("Table output").isChecked(), await box("JSON output").isChecked()], [true, true]);
    assert.match(await page.locator(".ov-said").textContent(), /Table output/);
    await box("Table output").click();
    await settles(3);
    assert.equal(await box("Table output").isChecked(), false);
    await box("Table output").click();
    await settles(4);
    assert.equal(await box("Extra").isChecked(), false);
    assert.equal(await page.locator(".ov-chip", {hasText: "Core features"}).getAttribute("aria-pressed"), "false");

    // All features: everything is kept.
    await page.locator(".ov-chip", {hasText: "All features"}).click();
    await settles(5);
    assert.equal(await page.locator(".ov-chip", {hasText: "All features"}).getAttribute("aria-pressed"), "true");
    for (const label of ["Core", "Output formats", "JSON output", "Table output", "Extra"]) assert.equal(await box(label).isChecked(), true, label);
    await lit("everything kept");

    /* Kept: the mark at a row's end keeps what stands under it. The row turns to the color of
       kept code, the bar says how much of what is kept stays so, and the legend names the mark. */
    const mark = label => row(label).locator(".ov-keep");
    await row("Extra").hover();
    assert.equal(await mark("Extra").getAttribute("aria-pressed"), "false");
    await mark("Extra").click();
    await page.locator("#rows .ov-row.kept").first().waitFor();
    assert.deepEqual([await mark("Extra").getAttribute("aria-pressed"), await row("Extra").evaluate(element => element.classList.contains("kept")), await box("Extra").isChecked()],
      ["true", true, true]);
    assert.match(await page.locator(".ov-said").textContent(), /“Extra” is kept: its code stays as it is/);
    assert.match(await page.locator(".ov-meter b").textContent(), /^100% of the code selected · \d+% kept$/);
    assert.equal(await page.locator(".ov-key-keep").isVisible(), true);
    // K on a row does the same, and once more takes it back.
    await box("Extra").focus();
    await page.keyboard.press("k");
    assert.equal(await mark("Extra").getAttribute("aria-pressed"), "false");

    /* The agent: its panel opens from the bar. The switch asks the review's agent for ways to choose; each is a
       button that puts a whole selection in place, kept code and all. A message is answered in the panel, and the
       selection it returns is applied. */
    await page.locator(".ov-agent-chip").click();
    const panel = page.locator("#agent-panel");
    await panel.waitFor({state: "visible"});
    assert.equal(await panel.locator(".ov-way").count(), 0);
    const [advised] = await Promise.all([
      page.waitForResponse(response => new URL(response.url()).pathname === "/api/advice" && response.request().method() === "POST", {timeout: 60000}),
      panel.locator(".ov-switch").click()]);
    assert.equal(advised.status(), 200, await advised.text());
    await panel.locator(".ov-way").first().waitFor();
    assert.deepEqual(await panel.locator(".ov-way b").allTextContents(), ["Core only", "Everything, formats as they are"]);
    assert.match(await panel.locator(".ov-way small").first().textContent(), /^Selects 1 of 5 · \d+% of the code$/);
    assert.match(await panel.locator(".ov-way small").nth(1).textContent(), /^Selects 5 of 5 · 100% of the code · 2 kept$/);
    // The panel and the card under it stand in the column the tree keeps free: over no row.
    const aside = await panel.boundingBox();
    for (const label of labels) {
      const at = await row(label).boundingBox();
      assert.ok(aside.x >= at.x + at.width || aside.y >= at.y + at.height || aside.y + aside.height <= at.y, "the agent's panel is clear of " + label + ": " + JSON.stringify([aside, at]));
    }
    await panel.locator(".ov-way").first().click();
    await settles(1);
    assert.equal(await panel.locator(".ov-way").first().getAttribute("aria-pressed"), "true");
    await panel.locator(".ov-way").nth(1).click();
    await settles(5);
    assert.deepEqual([await mark("JSON output").getAttribute("aria-pressed"), await mark("Table output").getAttribute("aria-pressed"), await mark("Output formats").getAttribute("aria-pressed"),
      await mark("Extra").getAttribute("aria-pressed"), await panel.locator(".ov-way").nth(1).getAttribute("aria-pressed")], ["true", "true", "true", "false", "true"]);
    assert.match(await page.locator(".ov-said").textContent(), /“Everything, formats as they are” is selected/);
    // What the review's agent advised is the review's: asked again by a reader, it is given with no run.
    const kept2 = await ask("/api/advice");
    assert.deepEqual([kept2.status, kept2.options.length], ["done", 2]);
    // A message: the reply stands in the panel, and what it keeps as the original's is kept.
    await panel.locator(".ov-ask-line").fill("Keep Extra as it is too");
    const [chatted] = await Promise.all([
      page.waitForResponse(response => new URL(response.url()).pathname === "/api/chat", {timeout: 60000}),
      panel.locator(".ov-ask-line").press("Enter")]);
    assert.equal(chatted.status(), 200, await chatted.text());
    await panel.locator(".ov-agent-reply").waitFor();
    assert.equal(await panel.locator(".ov-agent-reply").textContent(), "Extra stays kept now.");
    assert.equal(await mark("Extra").getAttribute("aria-pressed"), "true");
    assert.equal(await panel.locator(".ov-ask-line").inputValue(), "");
    await lit("the agent's selection");

    // Submit: the page sends the selection it shows, over the plan and the contract the service gave, and the
    // service starts a job with it.
    const submit = page.locator("#submit-button");
    assert.deepEqual([await submit.textContent(), await submit.isEnabled()], ["Submit & start", true]);
    const [request] = await Promise.all([
      page.waitForRequest(request => request.method() === "POST" && new URL(request.url()).pathname === "/api/jobs"),
      submit.click()]);
    const sent = request.postDataJSON(), response = await request.response();
    assert.equal(response.status(), 202, await response.text());
    const accepted = await response.json();
    assert.match(accepted.job_id, /^[a-f0-9]{32}$/);
    assert.deepEqual(sent, {schema_version: 3, manifest_sha256: plan.manifest_sha256, retain_percent: plan.retain_percent,
      locked: sent.locked, excluded: [], carried: ["extra", "json", "table"], operation_contract_digest: plan.operation_contract_digest});
    assert.ok(Array.isArray(sent.locked));
    let job = await ask("/api/plan");
    for (let tries = 0; tries < 50 && job.phase !== "job"; tries++) { await page.waitForTimeout(100); job = await ask("/api/plan"); }
    assert.deepEqual([job.phase, job.submit_url, job.locked, job.excluded], ["job", null, sent.locked, sent.excluded], "the job holds the selection the page sent");
    // The job is one of the review made again on the manifest that carries what the page kept: its selection is of
    // that manifest, and its plan says of each kept capability that it is, whole, by its owner's choice.
    assert.notEqual(job.manifest_sha256, sent.manifest_sha256);
    assert.deepEqual(job.capabilities.filter(item => item.kept).map(item => [item.id, item.kept.state, item.kept.reason]),
      [["json", "whole", "owner_choice"], ["table", "whole", "owner_choice"], ["extra", "whole", "owner_choice"]]);
    // (the run's view is kept for a moment: the job shows in it a little after the plan says so)
    let view = await ask("/api/run");
    for (let tries = 0; tries < 50 && !view.job; tries++) { await page.waitForTimeout(100); view = await ask("/api/run"); }
    assert.equal((view.job || {}).job_id, accepted.job_id);

    // The page moves on: the selection is gone, the sky shows what the job keeps, the bar says where the run is.
    await scene("kept", "done");
    assert.equal(await page.locator("#select").isVisible(), false);
    assert.equal(await page.locator("#rows .ov-row").count(), 0);
    const stage = () => page.locator("#stage-line").textContent();
    for (let tries = 0; tries < 100 && !/^Stage [3-6] /.test(await stage()); tries++) await page.waitForTimeout(100);  // a job just queued is still at the scope
    assert.match(await stage(), /^Stage [3-6] \/ 6 · \S/);
    assert.match(await page.locator("#percent").textContent(), /^\d{1,3}%$/);
    await lit("after Submit");
    // The legend counts what is kept as the original's apart, and the rest by what an author writes.
    await page.locator("#counts .t-kept").waitFor();
    assert.equal(await page.locator("#counts .t-kept").textContent(), "Kept 3");
    // "3D | 2D" at the sky's corner lays the run's tree flat: a row for every capability with nothing to tick, each
    // in its state (the three kept as the original's among them), and the button again takes it back to space.
    const flat = page.locator("#flat");
    assert.deepEqual([await flat.getAttribute("aria-pressed"), await page.locator("#flat span.on").textContent()], ["false", "3D"]);
    await flat.click();
    await page.locator("#tree.on").waitFor();
    assert.deepEqual([await flat.getAttribute("aria-pressed"), await page.locator("#flat span.on").textContent()], ["true", "2D"]);
    assert.ok(await page.locator("#rows .ov-row.run").count() >= 4);
    assert.equal(await page.locator("#rows .ov-box").count(), 0);
    assert.ok(await page.locator('#rows .ov-row.run[data-state="kept"]').count() >= 3);      // (and a group of nothing but such)
    assert.equal(await page.locator("#static").isVisible(), false);
    await lit("laid flat");
    await flat.click();
    await page.locator("#rows .ov-row").first().waitFor({state: "detached"});
    assert.deepEqual([await flat.getAttribute("aria-pressed"), await page.locator("#rows .ov-row").count()], ["false", 0]);
    // The job ends by itself (its author is a script); one that does not is cancelled, so that nothing of it
    // is left at work when the services stop.
    const status = async () => ((await ask("/api/run")).job || {}).status;
    for (let tries = 0; tries < 180 && !ENDED.includes(await status()); tries++) await page.waitForTimeout(500);
    if (!ENDED.includes(await status())) {
      await page.evaluate(([route, digest]) => fetch(route, {method: "POST", headers: {"Content-Type": "application/json", Accept: "application/json"},
        body: JSON.stringify({operation_contract_digest: digest})}), ["/api/jobs/" + accepted.job_id + "/cancel", plan.operation_contract_digest]);
      for (let tries = 0; tries < 60 && !ENDED.includes(await status()); tries++) await page.waitForTimeout(500);
    }
    assert.ok(ENDED.includes(await status()), "the job ended: " + await status());
    await scene("done");
    assert.equal(await page.locator("#line").isVisible(), true, "a run that ended says how");

    // The way to the detailed page: the run page, served for the same cookie, shows the same run.
    assert.equal(await page.locator("#detail-link").getAttribute("href"), "/detail");
    const [answer] = await Promise.all([
      page.waitForResponse(response => new URL(response.url()).pathname === "/api/run"),
      page.locator("#detail-link").click()]);
    assert.equal(answer.status(), 200);
    assert.equal(new URL(page.url()).pathname, "/detail");
    await page.locator("#flow button.fstage").first().waitFor();
    assert.equal(await page.locator("#flow button.fstage").count(), 6);
    assert.notEqual((await page.locator("#now").textContent()).trim(), "");
    assert.match(await page.title(), /Tiny project/);

    assert.deepEqual(errors, []);
    // Nothing was asked of another host: the pages, their scripts, styles and fonts and every answer are this service's.
    const foreign = asked.filter(address => !address.startsWith(origin + "/") && !/^(data|about|blob):/.test(address));
    assert.deepEqual(foreign, []);
    assert.ok(asked.some(address => address === origin + "/run-sky.js") && asked.some(address => address === origin + "/run-dashboard.js"));
  } finally {
    await browser.close();
    server.stdin.end();
    await exited;
  }
});
