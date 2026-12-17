// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* Optional real-browser check of the selection page embedded in the run dashboard (no model call).
 * NANOLIZE_PLAYWRIGHT_MODULE=/path/to/playwright NANOLIZE_CHROMIUM_PATH=/path/to/chromium \
 *   node --test tests/browser_dashboard_embed_smoke.cjs
 * NANOLIZE_BROWSER_PYTHON selects an installed nanolize interpreter; otherwise .venv/bin/python.
 * The fixture repository, the dashboard and the review state live in a new temporary directory.
 */
const assert = require("node:assert/strict");
const path = require("node:path");
const readline = require("node:readline");
const {spawn} = require("node:child_process");
const {test} = require("node:test");

const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

// A live run dashboard whose scope stage links a local review (with its chat) over a two-capability repository.
const SERVER = String.raw`
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from nanolize import run_dashboard as rd
from nanolize.execution_server import start_execution_review, stop_execution_review

base = Path(tempfile.mkdtemp())
root = base / "repo"
root.mkdir()
(root / "core.py").write_text("def answer():\n    return 42\n")
(root / "extra.py").write_text("def optional():\n    return True\n")
(root / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]):
    subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
manifest = base / "manifest.json"
manifest.write_text(json.dumps({"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
    {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
    {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
    {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"], "inputs": ["test_core.py"], "compare": "output"}]}))
state = base / "state"
# No model: a stand-in named codex answers the chat by keeping everything.
stub = base / "bin" / "codex"
stub.parent.mkdir()
stub.write_text("#!" + sys.executable + """
import json, pathlib, sys
argv = sys.argv[1:]
sys.stdin.read()
pathlib.Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(
    {"reply": "I kept Extra as well.", "selection": {"locked": [], "excluded": [], "carried": []}, "view": None}))
""")
stub.chmod(0o755)
os.environ["PATH"] = str(stub.parent) + os.pathsep + os.environ.get("PATH", "")  # the only codex in reach of this review
dashboard = rd.start_run_dashboard(root, state)
try:
    review = start_execution_review(root, manifest, state, runner_argv=[str(stub), "exec"], allow_execution=True,
                                    strategy="fixed", public=False)
    try:
        rd.record_run_progress(state, dashboard["run_id"], "discover", "done", summary="Mapped the repository")  # a stage to look back at
        rd.record_run_progress(state, dashboard["run_id"], "scope", "active", review_id=review["review_id"])
        print(dashboard["url"], flush=True)
        sys.stdin.read()  # until the test ends
    finally:
        stop_execution_review(state, review["review_id"])
finally:
    rd.stop_run_dashboard(state, dashboard["run_id"])
    shutil.rmtree(base, ignore_errors=True)
`;

test("the embedded selection page keeps a steady height and a chat the window's height", {skip: !enabled}, async t => {
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const server = spawn(python, ["-c", SERVER], {cwd: ROOT, env: {...process.env, PYTHONPATH: path.join(ROOT, "src")},
    stdio: ["pipe", "pipe", "inherit"]});
  const exited = new Promise(resolve => server.once("exit", resolve));
  const browser = await require(process.env.NANOLIZE_PLAYWRIGHT_MODULE).chromium.launch({headless: true,
    executablePath: process.env.NANOLIZE_CHROMIUM_PATH});
  try {
    const {value: url} = await readline.createInterface({input: server.stdout})[Symbol.asyncIterator]().next();
    assert.match(String(url), /^http:\/\/127\.0\.0\.1:[0-9]+\/\?key=[A-Za-z0-9_-]+$/);  // the link, with the page's key
    const page = await browser.newPage({viewport: {width: 1440, height: 900}});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(url);  // the link opens the overview and brings the page's cookie
    await page.goto(new URL("/detail", url).href);  // the detailed run page, which holds the selection page in a frame
    const frame = page.frameLocator("#select-frame");
    // Inside the run page the selection page opens on the capability graph alone: the graph and the Submit
    // show, and what else the page holds (the summary, the checks, the chat) waits behind Show details.
    await frame.locator("#detail-toggle").waitFor();
    assert.match(await frame.locator("#detail-toggle").textContent(), /^Show details/);
    for (const shown of ["#capability-tree", "#submit-button", "#scope-all"]) assert.equal(await frame.locator(shown).isVisible(), true, shown);
    for (const folded of [".chat-panel", ".overview", ".checks-panel", ".workflow-choice"])
      assert.equal(await frame.locator(folded).isVisible(), false, folded);
    await frame.locator("#detail-toggle").click();
    await frame.locator(".editor-grid.has-chat > .chat-panel").waitFor();
    assert.equal(await frame.locator("#detail-toggle").textContent(), "Graph only");
    // The page took its key out of its address; the cookie the link brought serves a reload, the
    // frame and what the page asks for, and a browser that never opened the link is served nothing.
    assert.equal(new URL(page.url()).search, "");
    assert.equal((await page.reload()).status(), 200);
    await frame.locator("#detail-toggle").click();  // a reload opens on the graph again
    await frame.locator(".editor-grid.has-chat > .chat-panel").waitFor();
    const stranger = await browser.newPage();
    assert.equal((await stranger.goto(page.url())).status(), 403);
    assert.equal((await stranger.goto(new URL("/api/run", page.url()).href)).status(), 401);
    await stranger.close();
    const frameHeight = () => page.$eval("#select-frame", node => node.getBoundingClientRect().height);
    // The dashboard fits the frame to the page; before, a 100vh chat made each fit grow the page by the fit itself.
    const steady = async label => {
      await page.waitForTimeout(600);
      const first = await frameHeight();
      await page.waitForTimeout(1500);
      const second = await frameHeight();
      assert.equal(second, first, label + ": the frame stops growing");
      assert.ok(first < 6000, label + ": the frame fits the page, " + first);
      return first;
    };
    const chat = () => frame.locator(".chat-panel").evaluate(panel => {
      const box = panel.getBoundingClientRect(), log = panel.querySelector(".chat-log");
      return {height: Math.round(box.height), position: getComputedStyle(panel).position,
        logMax: getComputedStyle(log).maxHeight, sendBottom: panel.querySelector("#chat-send").getBoundingClientRect().bottom - box.top};
    });
    await steady("1440x900");
    let view = await chat();
    assert.equal(view.height, 900 - 36, "the chat is as tall as the dashboard window");
    assert.ok(view.sendBottom <= view.height, "Send stays inside the chat panel");
    // The dashboard relays the chat to the review, as it relays the page's submit (before: "Route not found").
    assert.equal(await frame.locator("#kept-value").textContent(), "1");
    await frame.locator("#chat-input").fill("Keep everything");
    await frame.locator("#chat-input").press("Enter");
    await frame.locator(".chat-assistant").waitFor();
    assert.equal(await frame.locator(".chat-assistant").textContent(), "I kept Extra as well.");
    assert.equal(await frame.locator(".chat-note").count(), 0);
    assert.equal(await frame.locator("#kept-value").textContent(), "2");
    await steady("1440x900 after a reply");
    await page.setViewportSize({width: 1280, height: 650});
    await steady("1280x650");
    assert.equal((await chat()).height, 650 - 36, "a resized window resizes the chat");
    await page.setViewportSize({width: 390, height: 844});
    await steady("390x844");
    view = await chat();
    assert.equal(view.position, "static");
    assert.equal(view.logMax, Math.round(844 * 0.6 * 100) / 100 + "px", "a narrow chat log is bounded by the window too");
    for (const width of [1440, 520]) await t.test("embedded chat points at " + width + "x900", async () => {
      await page.setViewportSize({width, height: 900});
      await steady("view " + width);
      let view = "extra";
      const requests = [];
      await page.route("**/api/chat", route => {
        requests.push(route.request().postDataJSON());
        return route.fulfill({contentType: "application/json",
          body: JSON.stringify({reply: "Showing " + view + ".", selection: null, view})});
      });
      const evaluate = (fn, arg) => frame.locator("body").evaluate(fn, arg);
      const send = async () => {
        await evaluate(() => {
          document.querySelector("#chat-input").value = "Explain Extra";
          document.querySelector("#chat-send").click();
        });
        await frame.locator("#chat-send:not(:disabled)").waitFor();
      };
      try {
        await evaluate(() => NanolizeCapabilityView.overview());
        const initial = await evaluate(() => NanolizeCapabilityView.camera());
        const kept = await frame.locator("#kept-value").textContent();
        await send();
        assert.equal(requests.at(-1).focused, null);
        const point = await evaluate(() => {
          const viewport = document.querySelector("#capability-tree"), frame = viewport.getBoundingClientRect();
          const box = viewport.querySelector('[data-capability-id="extra"]').getBoundingClientRect();
          return {dx: box.left + box.width / 2 - (frame.left + viewport.clientLeft + viewport.clientWidth / 2),
            dy: box.top + box.height / 2 - (frame.top + viewport.clientTop + viewport.clientHeight / 2),
            zoom: NanolizeCapabilityView.camera().zoom};
        });
        assert.ok(Math.abs(point.dx) < 2 && Math.abs(point.dy) < 2 && point.zoom >= .65, JSON.stringify(point));
        assert.equal(await frame.locator("#detail-heading").textContent(), "Extra");
        assert.equal(await frame.locator("#kept-value").textContent(), kept, "pointing changes no selection");
        const centered = await evaluate(() => NanolizeCapabilityView.camera());
        view = null;
        await send();
        assert.equal(requests.at(-1).focused, "extra");
        assert.deepEqual(await evaluate(() => NanolizeCapabilityView.camera()), centered);
        view = "overview";
        await send();
        assert.deepEqual(await evaluate(() => NanolizeCapabilityView.camera()), initial);
        await steady("after view " + width);
      } finally { await page.unroute("**/api/chat"); }
    });
    await t.test("an answer that points while another stage is shown leaves the graph as it was", async () => {
      // The dashboard hides the selection frame then: fitted to a frame of no size, the map shrank to
      // nothing and stayed so when the person came back.
      await page.setViewportSize({width: 1440, height: 900});
      await steady("before another stage");
      const evaluate = (fn, arg) => frame.locator("body").evaluate(fn, arg);
      const ask = () => evaluate(() => {
        document.querySelector("#chat-input").value = "Explain Extra";
        document.querySelector("#chat-send").click();
      });
      const answered = () => frame.locator("#chat-send:not(:disabled)").waitFor({state: "attached"});
      const embedHidden = async expected => {  // the dashboard shows a stage a moment after its click
        for (let tries = 0; tries < 50 && await page.$eval("#detail-embed", node => node.hidden) !== expected; tries++) await page.waitForTimeout(100);
        assert.equal(await page.$eval("#detail-embed", node => node.hidden), expected);
      };
      let release;
      const gate = new Promise(resolve => { release = resolve; });
      await page.route("**/api/chat", async route => {
        await gate;
        // (a failed assertion below ends the routing while this waits: that failure is the one to report)
        return route.fulfill({contentType: "application/json",
          body: JSON.stringify({reply: "Showing Extra.", selection: null, view: "extra"})}).catch(() => {});
      });
      try {
        await evaluate(() => NanolizeCapabilityView.overview());
        const before = await evaluate(() => NanolizeCapabilityView.camera());
        await ask();
        await page.locator("button.fstage").first().click();  // Discover
        await embedHidden(true);
        release();
        await answered();
        await page.locator("button.fstage").nth(1).click();  // back to the selection
        await embedHidden(false);
        await steady("back at the selection");
        const after = await evaluate(() => ({...NanolizeCapabilityView.camera(), focus: NanolizeCapabilityView.navigation().focusId}));
        assert.equal(after.zoom, before.zoom, "the map keeps its size");
        assert.equal(after.focus, "", "nothing was pointed at unseen");
        assert.equal(await frame.locator(".chat-assistant").last().textContent(), "Showing Extra.");
        assert.match(await frame.locator(".chat-note").last().textContent(), /^View unchanged: the graph was not on screen/);
        await ask();  // asked again with the graph on screen, it points
        await answered();
        const pointed = await evaluate(() => ({...NanolizeCapabilityView.camera(), focus: NanolizeCapabilityView.navigation().focusId}));
        assert.ok(pointed.zoom >= .65 && pointed.focus === "extra", JSON.stringify(pointed));
      } finally { release(); await page.unroute("**/api/chat"); }
    });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    server.stdin.end();
    await exited;
  }
});
