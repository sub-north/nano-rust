// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* Optional real-browser check of the trajectory page (no model call).
 * NANOLIZE_PLAYWRIGHT_MODULE=/path/to/playwright NANOLIZE_CHROMIUM_PATH=/path/to/chromium \
 *   node --test tests/browser_trajectory_smoke.cjs
 * NANOLIZE_BROWSER_PYTHON selects an installed nanolize interpreter; otherwise .venv/bin/python.
 * A job really runs in a new temporary directory (an offline author and a scripted controller, as
 * test_trajectory.RealJobTests drives it): its first candidate regresses, its second passes. Its trajectory is
 * recorded and made into a page, and the page is opened from its file, as an owner opens it.
 *
 * What only a browser shows: the run page's function graph panel runs on this page and draws the graph of the
 * moment chosen on the timeline (none before the plan, the assigned tests with the original's results, then the
 * results round by round), a capability opens with its checks, the moment plays and stops, and a page of no
 * trajectory opens a file chosen in the browser. The page asks nothing of any server.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawnSync} = require("node:child_process");
const {test} = require("node:test");

const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

// Drives the job, records it, and writes the trajectory, its page and a page of no trajectory into the directory named.
const BUILD = String.raw`
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_auto_repair as repair
import test_next_loop as loop
from nanolize import trajectory, trajectory_site

class Job(loop.Loop, unittest.TestCase):
    def runTest(self):
        pass

out, case = Path(sys.argv[2]), Job()
case.setUp()
try:
    result = case.drive(loop.follow, bodies=[repair.B4, loop.GOOD], max_attempts=3)
    assert result["status"] == "completed_with_gaps", result
    document = trajectory.record(job_dir=case.job_dir)
finally:
    case.tearDown()
    case.doCleanups()
(out / "run.json").write_text(json.dumps(document), encoding="utf-8")
trajectory_site.build([document], out / "run.html", language="en")
trajectory_site.build([], out / "viewer.html", language="en")
graph = document["graph"]
print(json.dumps({"planned": graph["planned_at"], "baselined": graph["baselined_at"], "rounds": [item["at"] for item in graph["rounds"]],
                  "ended": document["job"]["ended_at"]}))
`;

test("the trajectory page shows the run and its function graph at the moment chosen", {skip: !enabled, timeout: 180000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "nanolize-trajectory-"));
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const built = spawnSync(python, ["-c", BUILD, path.join(ROOT, "tests"), directory], {cwd: ROOT, encoding: "utf8", timeout: 120000});
  assert.equal(built.status, 0, built.stderr.slice(-2000));
  const times = JSON.parse(built.stdout.trim().split("\n").pop());
  const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser = await chromium.launch({executablePath: process.env.NANOLIZE_CHROMIUM_PATH});
  try {
    const context = await browser.newContext({viewport: {width: 1440, height: 900}});
    const errors = [], requests = [];
    const open = async (name) => {
      const page = await context.newPage();
      page.on("pageerror", error => errors.push(name + ": " + error.message));
      page.on("console", message => { if (message.type() === "error") errors.push(name + ": " + message.text()); });
      page.on("request", request => { if (!request.url().startsWith("file:")) requests.push(request.url()); });
      await page.goto("file://" + path.join(directory, name), {waitUntil: "load"});
      return page;
    };
    const page = await open("run.html");
    const graph = page.locator("#graph #detail-graph");
    const title = () => graph.locator("h3").innerText();
    const clock = () => page.locator(".moment-clock").innerText();
    const status = async () => (await page.locator("#moment-body dd").first().innerText()).trim();
    // The page opens at the end of the record: the results of the last round, in the section of the graph.
    await assert.doesNotReject(graph.waitFor({state: "visible"}));
    await page.waitForFunction(() => /test results by round/i.test(document.querySelector("#detail-graph h3").textContent));
    assert.match(await graph.innerText(), /Round 2/);
    assert.equal(await status(), "completed with gaps");
    assert.equal(await page.locator(".tl-cursor").count(), 1);

    // To the start: before the job has a plan there is no graph.
    await page.getByRole("button", {name: "To the start"}).click();
    await page.waitForFunction(() => /appears once the job has frozen its plan/.test(document.getElementById("detail-graph").textContent));
    const first = await clock();
    assert.match(await title(), /assigned tests/i);

    // Step by step to the end: the plan without results, the original's results, the first round's, the second's.
    const seen = [];
    for (let turn = 0; turn < 200; turn += 1) {
      const text = (await graph.innerText()).replace(/\s+/g, " ");
      const state = /appears once/.test(text) ? "no plan" : /test results by round/i.test(text) ? (/Round 2 ·[^·]*: /.test(text) ? "round 2" : "round 1") : "assigned";
      if (seen[seen.length - 1] !== state) seen.push(state);
      if (await page.locator(".moment-tools .chip").isVisible()) break;  // the end of the record
      await page.getByRole("button", {name: "To the next step"}).click();
      await page.waitForTimeout(80);
    }
    assert.deepEqual(seen, ["no plan", "assigned", "round 1", "round 2"]);
    assert.notEqual(await clock(), first);
    assert.equal(await status(), "completed with gaps");

    // A place on the time axis is a moment: the middle of the run is a running job, and its line stands there.
    const axis = page.locator(".tl-axis"), box = await axis.boundingBox();
    await axis.click({position: {x: box.width * 0.5, y: Math.min(12, box.height / 2)}});
    await page.waitForFunction(() => (document.querySelector("#moment-body dd") || {}).textContent.trim() === "running");
    const line = await page.locator(".tl-cursor").boundingBox();
    assert.ok(line.x > box.x && line.x < box.x + box.width, JSON.stringify([line.x, box.x, box.width]));

    // A capability opens with its checks; the regressed first round names the tests that failed.
    await page.getByRole("button", {name: "To the end"}).click();
    await page.waitForFunction(() => /Round 2/.test(document.getElementById("detail-graph").textContent));
    await graph.locator(".fg-node", {hasText: "core"}).first().click();
    await graph.locator(".fg-detail").waitFor({state: "visible"});
    assert.match(await graph.locator(".fg-detail").innerText(), /parts-contract/);

    // The moment plays and stops where it is stopped.
    await page.getByRole("button", {name: "To the start"}).click();
    await page.getByRole("button", {name: "Play", exact: true}).click();
    await page.waitForFunction(start => document.querySelector(".moment-clock").textContent !== start, first);
    await page.getByRole("button", {name: "Pause", exact: true}).click();
    const stopped = await clock();
    await page.waitForTimeout(500);
    assert.equal(await clock(), stopped);
    assert.equal(await page.getByRole("button", {name: "Play", exact: true}).count(), 1);

    // The job's records of its freeze, limits and counters are on the page.
    assert.match(await page.locator("#records").innerText(), /usable checks 2/);

    // A page of no trajectory opens the file chosen in the browser, and refuses a file that is none.
    const viewer = await open("viewer.html");
    assert.match(await viewer.locator("#app").innerText(), /holds no trajectory/);
    await viewer.locator('input[type="file"]').setInputFiles(path.join(directory, "run.json"));
    await viewer.waitForFunction(() => /test results by round/i.test((document.querySelector("#graph #detail-graph h3") || {}).textContent || ""));
    assert.equal((await viewer.locator("#moment-body dd").first().innerText()).trim(), "completed with gaps");
    await viewer.locator('input[type="file"]').setInputFiles(path.join(directory, "run.html"));
    await viewer.locator(".notice").first().waitFor({state: "visible"});
    assert.match(await viewer.locator(".notice").first().innerText(), /No nanolize trajectory: run\.html/);
    assert.equal((await viewer.locator("#moment-body dd").first().innerText()).trim(), "completed with gaps");  // what was open stays

    // A link may say in which language and on which run the page opens.
    const linked = await context.newPage();
    await linked.goto("file://" + path.join(directory, "run.html") + "?lang=zh-CN&run=1", {waitUntil: "load"});
    await linked.waitForFunction(() => document.documentElement.lang === "zh-CN" && /功能图/.test((document.querySelector("#graph h2") || {}).textContent || ""));
    await linked.close();

    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);  // nothing is asked of any server: the graph's request is answered in the page
    assert.ok(times.planned < times.baselined && times.baselined < times.rounds[0] && times.rounds[0] < times.rounds[1]);
  } finally {
    await browser.close();
    fs.rmSync(directory, {recursive: true, force: true});
  }
});
