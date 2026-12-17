// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* Optional real-browser check of the review page's chat, with a stubbed agent (no model call).
 * NANOLIZE_PLAYWRIGHT_MODULE=/path/to/playwright NANOLIZE_CHROMIUM_PATH=/path/to/chromium \
 *   node --test tests/browser_review_chat_smoke.cjs
 * NANOLIZE_BROWSER_PYTHON selects an installed nanolize interpreter; otherwise .venv/bin/python.
 * The fixture repository and review state live in a new temporary directory.
 */
const assert = require("node:assert/strict");
const path = require("node:path");
const readline = require("node:readline");
const {spawn} = require("node:child_process");
const {test} = require("node:test");

const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

// A live local review over a two-capability repository; the agent answers by keeping "extra", the second time at length.
const SERVER = String.raw`
import json, subprocess, sys, tempfile
from pathlib import Path
from unittest.mock import patch
from nanolize import effort_runner
from nanolize.execution import ExecutionController
from nanolize.execution_server import ReviewServer
from nanolize.public_view import _public_plan
from nanolize.viewer import write_capability_view

base = Path(tempfile.mkdtemp())
root = base / "repo"
root.mkdir()
(root / "core.py").write_text("def answer():\n    return 42\n")
(root / "extra.py").write_text("def optional():\n    return True\n")
(root / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
for argv in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]):
    subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
    {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
    {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
    {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"], "inputs": ["test_core.py"], "compare": "output"}]}
view_fixture = len(sys.argv) > 1 and sys.argv[1] == "view"
if view_fixture:
    manifest["capabilities"][1]["parent"] = "tools"
    manifest["capabilities"] += [
        {"id": "features", "label": "Features"},
        {"id": "tools", "label": "Optional tools", "parent": "features"},
        {"id": "neighbor", "label": "Neighbor", "parent": "tools"},
        {"id": "crowd", "label": "Crowd"},
        *[{"id": f"member-{i}", "label": f"Member {i}", "parent": "crowd"} for i in range(12)],
        *[{"id": f"module-{i}", "label": f"Module {i}"} for i in range(18)]]
controller = ExecutionController(root, manifest, base / "state" / "jobs", runner_argv=[sys.executable, "-c", "pass"],
                                 allow_execution=True, strategy="fixed")
page = base / "review.html"
write_capability_view(_public_plan(controller.plan), page, execution={"mode": "api", "submit_url": "/api/jobs",
    "operation_contract_digest": controller.operation_contract_digest})
answer = {"status": "completed", "result": {"reply": "I kept Extra as well.", "selection": {"locked": ["extra"], "excluded": []}, "view": None}}
long = {"status": "completed", "result": {"selection": {"locked": [], "excluded": []}, "reply": ("😀" * 99 + "\n") * 200, "view": None}}
rejected = {"status": "completed", "result": {**long["result"], "selection": {"locked": [], "excluded": ["core"]}}}
def view_answer(*args, **kwargs):
    context = json.loads(args[2].splitlines()[-1])
    result = json.loads(context["conversation"][-1]["text"])
    effort_runner._validate(result, args[3])
    return {"status": "completed", "result": result}
with patch.object(effort_runner, "run_agent", side_effect=view_answer if view_fixture else [answer, long, rejected, answer, answer, long]):
    server = ReviewServer(controller, api_only=False, auth_token="T" * 64, document=page.read_bytes())
    print(server.page_url, flush=True)  # the link a person opens: the address with the page's key
    server.serve_forever()
`;

test("the chat answers and its selection is applied on the local review page", {skip: !enabled}, async t => {
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const server = spawn(python, ["-c", SERVER], {cwd: ROOT, env: {...process.env, PYTHONPATH: path.join(ROOT, "src")},
    stdio: ["ignore", "pipe", "inherit"]});
  const browser = await require(process.env.NANOLIZE_PLAYWRIGHT_MODULE).chromium.launch({headless: true,
    executablePath: process.env.NANOLIZE_CHROMIUM_PATH});
  try {
    const [url] = await readline.createInterface({input: server.stdout})[Symbol.asyncIterator]().next().then(line => [line.value]);
    const page = await browser.newPage();
    const errors = [];
    const requests = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => { if (new URL(request.url()).pathname === "/api/chat") requests.push(request); });
    await page.goto(url);
    assert.equal(await page.textContent("#kept-value"), "1");  // the default keeps only the foundation
    // The page took its key out of its address; the cookie the link brought serves a reload, and a
    // browser that never opened the link is not served the page.
    assert.equal(new URL(page.url()).search, "");
    assert.equal((await page.reload()).status(), 200);
    assert.equal(await page.textContent("#kept-value"), "1");
    const stranger = await browser.newPage();
    assert.equal((await stranger.goto(page.url())).status(), 403);
    await stranger.close();
    // The chat is below the first screen: the preset row at the top points to it.
    assert.match(await page.textContent(".scope-presets p"), /Foundations always stay selected\. Or ask the agent to explain the code and choose with you\.$/);
    assert.ok(await page.evaluate(() => document.querySelector(".chat-panel").getBoundingClientRect().top > innerHeight));
    await page.click(".chat-jump");
    assert.equal(await page.evaluate(() => document.activeElement.id), "chat-input");
    await page.waitForFunction(() => document.querySelector(".chat-panel").getBoundingClientRect().top < innerHeight / 2);
    // Until the first message the log offers ways to begin: a click writes the question and sends nothing.
    assert.equal(await page.locator(".chat-starters button").count(), 3);
    await page.click(".chat-starters button");
    assert.equal(await page.inputValue("#chat-input"), "What does this repository do?");
    assert.equal(await page.evaluate(() => document.activeElement.id), "chat-input");
    assert.equal(requests.length, 0);
    await page.click(".chat-starters button:nth-of-type(2)");  // a draft is the person's: another starter does not replace it
    assert.equal(await page.inputValue("#chat-input"), "What does this repository do?");
    // The count beside "Thinking…" is for the eye: a live region would read each change out.
    assert.equal(await page.evaluate(() => document.querySelector(".chat-log").getAttribute("aria-live")), "polite");
    // Confirming an IME candidate must keep the draft, including Safari's non-composing Enter.
    const draft = "保留所有功能";
    await page.fill("#chat-input", draft);
    for (const ime of [{isComposing: true, keyCode: 13}, {isComposing: false, keyCode: 229}]) {
      await page.dispatchEvent("#chat-input", "keydown", {key: "Enter", ...ime});
      assert.equal(await page.inputValue("#chat-input"), draft);
      assert.equal(requests.length, 0);
    }
    await page.press("#chat-input", "Shift+Enter");
    assert.equal(await page.inputValue("#chat-input"), draft + "\n");
    assert.equal(requests.length, 0);
    await page.fill("#chat-input", "Keep everything");
    await page.press("#chat-input", "Enter");
    await page.waitForSelector(".chat-assistant");
    assert.equal(requests.length, 1);
    assert.equal(await page.inputValue("#chat-input"), "");
    assert.equal(await page.textContent(".chat-assistant"), "I kept Extra as well.");
    assert.equal(await page.textContent("#kept-value"), "2");
    assert.equal(await page.locator(".chat-starters").count(), 0);
    // What the page keeps after the change, by its own count, stays in the conversation under the answer.
    assert.equal(await page.textContent(".chat-assistant + .chat-applied"), "Selection updated · 2 / 2 capabilities selected");
    // A selection the person changes while the agent is thinking is not overwritten by the agent's answer.
    await page.route("**/api/chat", async route => { await page.click("#scope-core"); await route.continue(); });
    await page.fill("#chat-input", "Keep everything again");
    await page.click("#chat-send");
    await page.waitForSelector(".chat-note");
    assert.match(await page.textContent(".chat-note"), /^Not applied: the selection was changed on the page/);
    assert.equal(await page.textContent("#kept-value"), "1");
    assert.equal(await page.locator(".chat-applied").count(), 1);  // a change that was not applied is not announced as one
    const maximumReply = ("😀".repeat(99) + "\n").repeat(200);
    assert.equal(await page.locator(".chat-assistant").last().textContent(), maximumReply);
    // Refusal feedback precedes the long answer and is immediately inside the visible log.
    const checkVisibleRefusal = async () => {
      const view = await page.evaluate(() => {
        const log = document.querySelector(".chat-log").getBoundingClientRect();
        const answer = [...document.querySelectorAll(".chat-assistant")].pop();
        const note = answer.previousElementSibling;
        return {top: note.getBoundingClientRect().top - log.top, isNote: note.matches(".chat-note"),
          height: answer.getBoundingClientRect().height, log: log.height};
      });
      assert.ok(view.isNote && view.height > view.log && view.top >= 0 && view.top < 30, JSON.stringify(view));
    };
    await checkVisibleRefusal();
    await page.unroute("**/api/chat");
    // Both refusal paths keep bounded history, ordered turns and the person's current selection.
    const checkRefusal = (message, reason) => {
      assert.equal(message.role, "assistant");
      assert.equal([...message.text].length, 20000);
      const start = message.text.indexOf("\n[The page did not apply this selection: ");
      assert.ok(start > 0);
      assert.ok(maximumReply.startsWith(message.text.slice(0, start)));
      const annotation = message.text.slice(start);
      assert.ok([...annotation].length <= 1100);
      assert.ok(annotation.startsWith("\n[The page did not apply this selection: " + reason));
      assert.ok(annotation.endsWith("]"));
    };
    // Enlarge a real planner rejection to cover an arbitrarily long error message as well.
    await page.evaluate(() => {
      const buildStages = NanolizePlanner.buildStages;
      NanolizePlanner.buildStages = (...args) => {
        try { return buildStages(...args); }
        catch (error) {
          NanolizePlanner.buildStages = buildStages;
          throw new Error(error.message + " " + "😀".repeat(20000));
        }
      };
    });
    await page.fill("#chat-input", "Remove the core");
    await page.click("#chat-send");
    await page.waitForFunction(() => document.querySelectorAll(".chat-assistant").length === 3);
    const afterRace = requests.at(-1).postDataJSON();
    assert.deepEqual(afterRace.messages.slice(0, 3), requests[1].postDataJSON().messages);
    checkRefusal(afterRace.messages[3], "the selection was changed on the page");
    assert.deepEqual(afterRace.messages.slice(4), [{role: "user", text: "Remove the core"}]);
    assert.deepEqual(afterRace.selection, {locked: [], excluded: ["extra"], carried: []});
    assert.equal(await page.locator(".chat-assistant").last().textContent(), maximumReply);
    const rejection = "Exclusion conflicts with core or pinned capabilities: core ";
    assert.equal(await page.locator(".chat-note").last().textContent(), "Not applied: " + rejection + "😀".repeat(20000));
    assert.equal(await page.textContent("#kept-value"), "1");
    await checkVisibleRefusal();
    await page.fill("#chat-input", "Keep everything after the rejection");
    await page.click("#chat-send");
    await page.waitForFunction(() => document.querySelectorAll(".chat-assistant").length === 4);
    const afterRejection = requests.at(-1).postDataJSON();
    assert.deepEqual(afterRejection.messages.slice(0, 5), afterRace.messages);
    checkRefusal(afterRejection.messages[5], rejection);
    assert.deepEqual(afterRejection.messages.slice(6), [{role: "user", text: "Keep everything after the rejection"}]);
    assert.deepEqual(afterRejection.selection, afterRace.selection);
    assert.equal(await page.locator(".chat-assistant").last().textContent(), "I kept Extra as well.");
    assert.equal(await page.textContent("#kept-value"), "2");
    // Oversized drafts stay editable, with their selection intact; count code points, not UTF-16 units.
    for (const character of ["a", "😀"]) {
      const sentCount = requests.length;
      const oversized = " \n" + character.repeat(20001) + "\n ";
      await page.fill("#chat-input", oversized);
      const selection = await page.$eval("#chat-input", input => {
        input.setSelectionRange(3, 8, "backward");
        return {start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection};
      });
      if (character === "a") await page.click("#chat-send");
      else await page.press("#chat-input", "Enter");
      assert.equal(requests.length, sentCount);
      assert.equal(await page.locator(".chat-user").count(), sentCount);
      assert.equal(await page.inputValue("#chat-input"), oversized);
      assert.deepEqual(await page.$eval("#chat-input", input => ({
        start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection
      })), selection);
      assert.equal(await page.locator(".chat-note").last().textContent(),
        "Please shorten your message to 20,000 characters or fewer.");
      // Trimming permits surrounding whitespace, and supplementary characters count as one each.
      const message = character.repeat(20000);
      await page.fill("#chat-input", " \n" + message + "\n ");
      await page.click("#chat-send");
      await page.waitForFunction(count => document.querySelectorAll(".chat-assistant").length === count, sentCount + 1);
      assert.equal(requests.length, sentCount + 1);
      assert.equal(await page.locator(".chat-user").count(), sentCount + 1);
      assert.equal(await page.inputValue("#chat-input"), "");
      const messages = requests.at(-1).postDataJSON().messages;
      assert.equal(messages.length, sentCount * 2 + 1);  // rejected drafts never entered history
      assert.deepEqual(messages.at(-1), {role: "user", text: message});
    }
    // A successful long answer still opens at its first line without an old refusal taking focus.
    assert.equal(await page.locator(".chat-assistant").last().textContent(), maximumReply);
    const view = await page.evaluate(() => {
      const log = document.querySelector(".chat-log").getBoundingClientRect();
      const answer = [...document.querySelectorAll(".chat-assistant")].pop().getBoundingClientRect();
      return {top: answer.top - log.top, height: answer.height, log: log.height};
    });
    assert.ok(view.height > view.log && view.top >= 0 && view.top < 30, JSON.stringify(view));
    const sendMessage = async text => {
      await page.evaluate(value => {
        document.querySelector("#chat-input").value = value;
        document.querySelector("#chat-send").click();
      }, text);
      await page.waitForFunction(() => !document.querySelector("#chat-send").disabled);
    };
    const maxBody = 1024 * 1024;
    await t.test("unchanged selections neither apply nor announce a change", async () => {
      await page.reload();
      let selection = {locked: ["core", "extra"], excluded: []};
      let changeOnPage = false;
      await page.route("**/api/chat", async route => {
        if (changeOnPage) await page.click("#scope-all");
        await route.fulfill({contentType: "application/json", body: JSON.stringify({reply: "Already kept.", selection})});
      });
      try {
        await sendMessage("Keep both capabilities");
        assert.equal(await page.textContent("#kept-value"), "2");
        assert.equal(await page.textContent("#toast"), "The agent changed your selection. Confirm or adjust it in the chat.");
        // Reordering and repeating IDs do not change the set of selected capabilities.
        selection = {locked: ["extra", "core", "extra"], excluded: []};
        await page.$eval("#toast", toast => { toast.hidden = true; });
        await sendMessage("Keep both again");
        assert.equal(await page.isHidden("#toast"), true);
        assert.equal(await page.textContent("#kept-value"), "2");
        await page.click("#scope-core");
        selection = {locked: [], excluded: ["extra", "extra"]};
        await page.$eval("#toast", toast => { toast.hidden = true; });
        await sendMessage("Keep the core again");
        assert.equal(await page.isHidden("#toast"), true);
        assert.equal(await page.textContent("#kept-value"), "1");
        assert.deepEqual(requests.at(-1).postDataJSON().selection, {locked: [], excluded: ["extra"], carried: []});
        // An unchanged answer also leaves a newer manual selection alone, without a refusal.
        changeOnPage = true;
        await sendMessage("Explain the current selection");
        assert.equal(await page.textContent("#kept-value"), "2");
        assert.equal(await page.locator(".chat-note").count(), 0);
        assert.equal(await page.locator(".chat-assistant").last().textContent(), "Already kept.");
        assert.notEqual(await page.textContent("#toast"), "The agent changed your selection. Confirm or adjust it in the chat.");
      } finally { await page.unroute("**/api/chat"); }
    });
    for (const [name, character, length, turns] of [
      ["ASCII", "a", 20000, 56], ["CJK", "界", 20000, 21],
      ["escaped ASCII", "\u0000", 20000, 12], ["short", "a", 12, 103]
    ]) await t.test(name + " history keeps an ordered suffix within both request limits", async () => {
      await page.reload();
      await page.click("#scope-core");
      const selection = {locked: [], excluded: ["extra"], carried: []};
      const history = [], visible = [];
      let reply, failed = false, trimmed = false;
      await page.route("**/api/chat", route => route.fulfill({status: failed ? 503 : 200,
        contentType: "application/json", body: JSON.stringify(failed ? {error: "Try again"} : {reply, selection: null})}));
      try {
        for (let index = 0; index < turns + 2; index++) {
          // Retry after a failed request with history already beyond the limit.
          failed = index === turns;
          const text = name + " question " + index;
          const prefix = index + ":";
          reply = prefix + character.repeat(length - prefix.length);
          history.push({role: "user", text});
          visible.push(text);
          const sentCount = requests.length;
          await sendMessage(text);
          assert.equal(requests.length, sentCount + 1);
          const request = requests.at(-1), body = request.postDataJSON();
          assert.ok(Buffer.byteLength(request.postData(), "utf8") <= maxBody);
          assert.ok(body.messages.length > 0 && body.messages.length <= 200);
          assert.deepEqual(body.messages, history.slice(-body.messages.length));
          assert.deepEqual(body.messages.at(-1), {role: "user", text});
          assert.deepEqual(body.selection, selection);
          if (body.messages.length < history.length) {
            trimmed = true;
            // Keep every recent message that fits, including the complete JSON envelope and selection.
            assert.ok(body.messages.length === 200 || Buffer.byteLength(JSON.stringify({
              messages: history.slice(-body.messages.length - 1), selection, focused: null
            }), "utf8") > maxBody);
          }
          if (failed) history.pop();
          else {
            history.push({role: "assistant", text: reply});
            assert.equal(await page.locator(".chat-assistant").last().textContent(), reply);
          }
          assert.equal(await page.textContent("#kept-value"), "1");
          assert.equal(await page.inputValue("#chat-input"), failed ? text : "");
        }
        assert.ok(trimmed);
        assert.deepEqual(await page.locator(".chat-user").allTextContents(), visible);
        assert.deepEqual(await page.locator(".chat-assistant").allTextContents(),
          history.filter(message => message.role === "assistant").map(message => message.text));
      } finally { await page.unroute("**/api/chat"); }
    });
    await t.test("an oversized request keeps its draft and selection and permits a shorter retry", async () => {
      await page.reload();
      // Repeated valid IDs exercise a large selection without thousands of fixture capabilities.
      const selection = {locked: Array(130000).fill("extra"), excluded: [], carried: []};
      let first = true;
      await page.route("**/api/chat", async route => {
        await route.fulfill({contentType: "application/json", body: JSON.stringify({
          reply: "Selection kept.", selection: first ? selection : null
        })});
        first = false;
      });
      try {
        await sendMessage("Keep Extra");
        assert.equal(await page.textContent("#kept-value"), "2");
        const sentCount = requests.length, draft = "a".repeat(10000);
        await page.fill("#chat-input", draft);
        await page.$eval("#chat-input", input => input.setSelectionRange(3, 8, "backward"));
        await page.click("#chat-send");
        assert.equal(requests.length, sentCount);
        assert.equal(await page.inputValue("#chat-input"), draft);
        assert.deepEqual(await page.$eval("#chat-input", input => ({
          start: input.selectionStart, end: input.selectionEnd, direction: input.selectionDirection
        })), {start: 3, end: 8, direction: "backward"});
        assert.equal(await page.locator(".chat-note").last().textContent(),
          "The message and current selection are too large to send. Please shorten the message or reduce the selection.");
        assert.equal(await page.locator(".chat-user").count(), 1);
        assert.equal(await page.textContent("#kept-value"), "2");
        // Fit exactly at the byte limit: the selection and JSON framing must be included.
        const empty = {messages: [{role: "user", text: ""}], selection, focused: null};
        const text = "b".repeat(maxBody - Buffer.byteLength(JSON.stringify(empty), "utf8"));
        await sendMessage(text);
        assert.equal(requests.length, sentCount + 1);
        const request = requests.at(-1);
        assert.equal(Buffer.byteLength(request.postData(), "utf8"), maxBody);
        assert.deepEqual(request.postDataJSON(), {messages: [{role: "user", text}], selection, focused: null});
        assert.equal(await page.inputValue("#chat-input"), "");
        assert.equal(await page.locator(".chat-assistant").count(), 2);
        assert.equal(await page.textContent("#kept-value"), "2");
      } finally { await page.unroute("**/api/chat"); }
    });
    for (const failure of ["timeout", "network", "invalid JSON"]) {
      await t.test(`a ${failure} failure restores the draft for retry`, async () => {
        await page.reload();
        const text = "保留核心功能\n请解释依赖关系。", sentCount = requests.length;
        let attempts = 0;
        await page.route("**/api/chat", route => {
          if (attempts++ > 0) return route.fulfill({contentType: "application/json",
            body: JSON.stringify({reply: "No change.", selection: null})});
          if (failure === "network") return route.abort("failed");
          return route.fulfill({status: failure === "timeout" ? 503 : 200, contentType: "application/json",
            body: failure === "timeout" ? JSON.stringify({error: "The agent did not answer (timeout). Please try again."}) : "{"});
        });
        try {
          await sendMessage(text);
          assert.equal(await page.inputValue("#chat-input"), text);
          assert.equal(await page.locator(".chat-note").count(), 1);
          assert.equal(await page.locator(".chat-assistant").count(), 0);
          assert.equal(await page.textContent("#kept-value"), "1");
          // Retry directly from the restored draft; failed turns never duplicate API history.
          await page.click("#chat-send");
          await page.waitForFunction(() => !document.querySelector("#chat-send").disabled);
          assert.equal(requests.length, sentCount + 2);
          assert.deepEqual(requests.at(-1).postDataJSON().messages, [{role: "user", text}]);
          assert.deepEqual(requests.at(-1).postDataJSON().selection, requests.at(-2).postDataJSON().selection);
          assert.equal(await page.inputValue("#chat-input"), "");
          assert.equal(await page.locator(".chat-assistant").last().textContent(), "No change.");
        } finally { await page.unroute("**/api/chat"); }
      });
    }
    for (const failed of [false, true]) for (const moveFocus of [false, true]) {
      await t.test(`keyboard Send preserves focus after ${failed ? "failure" : "success"}${moveFocus ? " when the person moves it" : ""}`, async () => {
        await page.reload();
        let release, started;
        const held = new Promise(resolve => { release = resolve; });
        const requested = new Promise(resolve => { started = resolve; });
        await page.route("**/api/chat", async route => {
          started();
          await held;
          await route.fulfill({status: failed ? 503 : 200, contentType: "application/json",
            body: JSON.stringify(failed ? {error: "Try again"} : {reply: "No change.", selection: null})});
        });
        try {
          await page.fill("#chat-input", "Explain Extra");
          await page.press("#chat-input", "Tab");
          assert.equal(await page.$eval("#chat-send", button => button === document.activeElement), true);
          await page.keyboard.press(failed ? "Space" : "Enter");
          await requested;
          assert.equal(await page.isDisabled("#chat-send"), true);
          assert.equal(await page.$eval("#chat-input", input => input === document.activeElement), true);
          // The next draft and any later deliberate focus change survive completion.
          await page.keyboard.type("Next question");
          if (moveFocus) await page.focus("#scope-core");
          release();
          await page.waitForFunction(() => !document.querySelector("#chat-send").disabled);
          const focused = moveFocus ? "#scope-core" : "#chat-input";
          assert.equal(await page.$eval(focused, node => node === document.activeElement), true);
          assert.equal(await page.inputValue("#chat-input"), "Next question");
          assert.equal(await page.locator(failed ? ".chat-note" : ".chat-assistant").last().textContent(),
            failed ? "Try again" : "No change.");
        } finally { release(); await page.unroute("**/api/chat"); }
      });
    }
    for (const width of [1440, 1000, 780, 520]) {
      await t.test(`answers start in the visible log when scrolled to the footer at ${width}x600`, async () => {
        await page.setViewportSize({width, height: 600});
        for (const refused of [false, true]) {
          await page.reload();
          await page.route("**/api/chat", route => route.fulfill({contentType: "application/json", body: JSON.stringify({
            reply: "First line\n" + "Another line\n".repeat(80),
            selection: refused ? {locked: [], excluded: ["core"]} : null
          })}));
          try {
            await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
            await page.fill("#chat-input", "Explain the selection");
            const before = await page.evaluate(() => ({y: scrollY, log: document.querySelector(".chat-log").getBoundingClientRect().toJSON()}));
            assert.ok(before.log.top < 0 && before.log.bottom > 40, JSON.stringify(before));
            await page.press("#chat-input", "Enter");
            await page.waitForFunction(() => !document.querySelector("#chat-send").disabled);
            const shown = await page.evaluate(refused => {
              const first = document.querySelector(refused ? ".chat-note" : ".chat-assistant");
              const line = document.createRange();
              line.setStart(first.firstChild, 0); line.setEnd(first.firstChild, 1);
              return {top: line.getBoundingClientRect().top, y: scrollY,
                logBottom: document.querySelector(".chat-log").getBoundingClientRect().bottom,
                input: document.querySelector("#chat-input").getBoundingClientRect().toJSON(),
                send: document.querySelector("#chat-send").getBoundingClientRect().toJSON()};
            }, refused);
            assert.ok(shown.top >= 0 && shown.top < 30 && shown.top + 30 < shown.logBottom, JSON.stringify(shown));
            assert.equal(shown.y, before.y);  // showing the reply never moves the page away from the person's position
            assert.ok(shown.input.top >= 0 && shown.send.bottom <= 600, JSON.stringify(shown));
            if (refused) assert.match(await page.textContent(".chat-note"), /^Not applied:/);
          } finally { await page.unroute("**/api/chat"); }
        }
      });
    }
    for (const [width, height] of [[1366, 768], [1440, 900], [1440, 1800], [390, 844]]) {
      await t.test(`filled chat uses its own column below inspection at ${width}x${height}`, async t => {
        await page.setViewportSize({width, height});
        await page.reload();
        await page.route("**/api/chat", route => route.fulfill({contentType: "application/json",
          body: JSON.stringify({reply: "First line\n" + "Another line\n".repeat(30), selection: null})}));
        try {
          for (let index = 0; index < 4; index++) await sendMessage("Question " + index);
          await page.click('button[aria-label="Inspect Core"]');
          await page.evaluate(() => {
            document.querySelector(".side-column").scrollIntoView({block: "start"});
          });
          const view = await page.evaluate(() => {
            const side = document.querySelector(".side-column"), grid = document.querySelector(".editor-grid");
            const chat = document.querySelector(".chat-panel"), log = document.querySelector(".chat-log");
            const detail = document.querySelector(".detail-panel"), scope = side.querySelector(".checks-panel");
            const rect = node => node.getBoundingClientRect().toJSON();
            return {log: rect(log), chat: rect(chat), detail: rect(detail), scope: rect(scope),
              side: rect(side), grid: rect(grid), scrolls: log.scrollHeight > log.clientHeight,
              order: side.nextElementSibling === grid && side.firstElementChild === detail && grid.lastElementChild === chat,
              detailOverflow: getComputedStyle(detail).overflowY, position: getComputedStyle(chat).position,
              logFlex: getComputedStyle(log).flexGrow, pageWidth: document.documentElement.scrollWidth};
          });
          assert.equal(await page.textContent("#detail-heading"), "Core");
          assert.ok(view.order && view.scrolls, JSON.stringify(view));
          assert.ok(view.pageWidth <= width, JSON.stringify(view));
          assert.ok(view.side.bottom <= view.grid.top && view.detail.height <= 340 && view.scope.height <= 340, JSON.stringify(view));
          assert.equal(view.detailOverflow, "auto");
          assert.equal(view.logFlex, "1");
          if (width > 780) {
            assert.equal(view.position, "sticky");
            assert.equal(view.chat.width, width <= 1050 ? 300 : 380);
            assert.ok(Math.abs(view.chat.height - (height - 36)) < 1, JSON.stringify(view));
            assert.ok(Math.abs(view.detail.top - view.scope.top) < 1 && view.detail.right < view.scope.left, JSON.stringify(view));
            assert.ok(view.log.height > 240 && view.log.bottom < view.chat.bottom, JSON.stringify(view));
          } else {
            assert.equal(view.position, "static");
            assert.ok(view.scope.top >= view.detail.bottom && view.chat.width === view.grid.width, JSON.stringify(view));
            assert.ok(view.log.height <= height * 0.6, JSON.stringify(view));
          }
          t.diagnostic(JSON.stringify(view));
        } finally { await page.unroute("**/api/chat"); }
      });
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    server.kill();
  }
});

test("chat view targets navigate the graph without changing scope", {skip: !enabled}, async t => {
  const python = process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT, ".venv", "bin", "python");
  const server = spawn(python, ["-c", SERVER, "view"], {cwd: ROOT, env: {...process.env, PYTHONPATH: path.join(ROOT, "src")},
    stdio: ["ignore", "pipe", "inherit"]});
  const browser = await require(process.env.NANOLIZE_PLAYWRIGHT_MODULE).chromium.launch({headless: true,
    executablePath: process.env.NANOLIZE_CHROMIUM_PATH});
  try {
    const {value: url} = await readline.createInterface({input: server.stdout})[Symbol.asyncIterator]().next();
    for (const width of [1440, 520]) await t.test("focus, centering and overview at " + width + "x900", async () => {
      const page = await browser.newPage({viewport: {width, height: 900}});
      const errors = [], requests = [];
      page.on("pageerror", error => errors.push(error.message));
      page.on("request", request => { if (new URL(request.url()).pathname === "/api/chat") requests.push(request.postDataJSON()); });
      await page.goto(url);
      await page.waitForTimeout(150); // allow the existing resize observer to settle
      const camera = () => page.evaluate(() => NanolizeCapabilityView.camera());
      const navigation = () => page.evaluate(() => NanolizeCapabilityView.navigation());
      const fresh = await camera();
      const overflow = () => page.locator("#capability-tree").evaluate(viewport => {
        const frame = viewport.getBoundingClientRect();
        return [...viewport.querySelectorAll(".tree-item")].flatMap(node => {
          const box = node.getBoundingClientRect();
          return box.left < frame.left || box.right > frame.right || box.top < frame.top || box.bottom > frame.bottom
            ? [{id: node.dataset.capabilityId, left: box.left - frame.left, right: box.right - frame.left, width: viewport.clientWidth}] : [];
        });
      });
      // Twenty-one modules in a row cannot be read when they are all in view (12% here, 6% at 520): the map
      // opens on the project root at a zoom its cards can be read at, in the middle of the graph's actual
      // width (the chat mounts after the first render and narrows it).
      const opened = await page.locator("#capability-tree").evaluate(viewport => {
        const frame = viewport.getBoundingClientRect(), box = viewport.querySelector(".tree-item").getBoundingClientRect();
        return {dx: box.left + box.width / 2 - (frame.left + viewport.clientLeft + viewport.clientWidth / 2),
          inside: box.top >= frame.top && box.bottom <= frame.top + viewport.clientHeight,
          label: viewport.querySelector(".node-label").getBoundingClientRect().height,
          overview: viewport.classList.contains("is-map-overview")};
      });
      assert.ok(fresh.zoom === .65 && !opened.overview && Math.abs(opened.dx) < 2 && opened.inside && opened.label >= 12,
        "the first render opens on the root in the actual graph width after chat mounts: " + JSON.stringify({...fresh, ...opened}));
      await page.evaluate(() => NanolizeCapabilityView.overview());
      assert.deepEqual(await camera(), fresh, "tests must not repair a clipped first render by calling overview");
      // Fit frame is the person's own: it still shows the whole graph in that width, and the overview opens again.
      await page.locator("#fit-tree").click();
      assert.deepEqual(await overflow(), [], "Fit frame fits the actual graph width after chat mounts");
      assert.ok((await camera()).zoom < .2);
      await page.evaluate(() => NanolizeCapabilityView.overview());
      assert.deepEqual(await camera(), fresh);
      const send = async (view, selection = null, reply = view == null ? "No move." : "Showing " + view + ".") => {
        // (A selection the agent returns names what is kept as the original's too: none here.)
        const text = JSON.stringify({reply, selection: selection && {carried: [], ...selection}, view});
        await page.evaluate(text => {
          document.querySelector("#chat-input").value = text;
          document.querySelector("#chat-send").click();  // the panel's first button is a way to begin, until a message
        }, text);
        await page.waitForFunction(() => !document.querySelector("#chat-send").disabled);
        assert.equal(await page.locator(".chat-assistant").last().textContent(), JSON.parse(text).reply);
      };
      const centered = async (id, label) => {
        const result = await page.evaluate(id => {
          const viewport = document.querySelector("#capability-tree"), frame = viewport.getBoundingClientRect();
          const node = [...viewport.querySelectorAll("[data-capability-id]")].find(node => node.dataset.capabilityId === id);
          const box = node.getBoundingClientRect();
          return {dx: box.left + box.width / 2 - (frame.left + viewport.clientLeft + viewport.clientWidth / 2),
            dy: box.top + box.height / 2 - (frame.top + viewport.clientTop + viewport.clientHeight / 2),
            width: box.width, height: box.height, frameWidth: viewport.clientWidth, frameHeight: viewport.clientHeight,
            zoom: NanolizeCapabilityView.camera().zoom};
        }, id);
        assert.ok(Math.abs(result.dx) < 2 && Math.abs(result.dy) < 2, JSON.stringify(result));
        assert.ok(result.width <= result.frameWidth - 30 && result.height <= result.frameHeight - 30, JSON.stringify(result));
        assert.ok(result.zoom >= .65 && result.zoom <= 1, JSON.stringify(result));
        assert.equal(await page.textContent("#detail-heading"), label);
        t.diagnostic(JSON.stringify({viewportWidth: width, id, ...result}));
      };
      const shot = async name => {
        if (!process.env.NANOLIZE_CHAT_SCREENSHOTS) return;
        await page.screenshot({path: path.join(process.env.NANOLIZE_CHAT_SCREENSHOTS, width + "-" + name + ".png"), fullPage: true});
      };
      const groupFramed = async (id, label) => {
        const result = await page.evaluate(id => {
          const capabilities = JSON.parse(document.querySelector("#nanolize-data").textContent).plan.capabilities;
          const ids = [id, ...capabilities.filter(node => node.parent === id).map(node => node.id)];
          const viewport = document.querySelector("#capability-tree"), frame = viewport.getBoundingClientRect();
          const boxes = ids.map(id => {
            const node = [...viewport.querySelectorAll(".tree-item")].find(node => node.dataset.capabilityId === id);
            if (!node) return {id, missing: true};
            const box = node.getBoundingClientRect();
            return {id, left: box.left - frame.left - viewport.clientLeft, right: box.right - frame.left - viewport.clientLeft,
              top: box.top - frame.top - viewport.clientTop, bottom: box.bottom - frame.top - viewport.clientTop};
          });
          return {boxes, width: viewport.clientWidth, height: viewport.clientHeight, zoom: NanolizeCapabilityView.camera().zoom};
        }, id);
        assert.ok(result.boxes.length > 1, "the group fixture has direct children");
        for (const box of result.boxes) assert.ok(!box.missing && box.left >= 0 && box.right <= result.width &&
          box.top >= 0 && box.bottom <= result.height, JSON.stringify({id, ...result}));
        const dx = (Math.min(...result.boxes.map(box => box.left)) + Math.max(...result.boxes.map(box => box.right)) - result.width) / 2;
        const dy = (Math.min(...result.boxes.map(box => box.top)) + Math.max(...result.boxes.map(box => box.bottom)) - result.height) / 2;
        assert.ok(Math.abs(dx) < 2 && Math.abs(dy) < 2, JSON.stringify({dx, dy, ...result}));
        assert.ok(result.zoom > 0 && result.zoom <= 1, JSON.stringify(result));
        assert.equal(await page.textContent("#detail-heading"), label);
        assert.ok((await navigation()).expandedIds.includes(id));
        t.diagnostic(JSON.stringify({viewportWidth: width, id, dx, dy, ...result}));
      };
      const initial = await camera();
      assert.equal(initial.zoom, .65, "the fixture starts as far out as can be read, with the deep target hidden");
      assert.ok(!(await navigation()).visibleIds.includes("extra"));
      await send(null);
      assert.equal(requests.at(-1).focused, null);
      assert.deepEqual(await camera(), initial);
      const originalSelection = requests.at(-1).selection;
      // A real node click supplies the next request's focused capability.
      await page.click('button[aria-label="Inspect Core"]');
      assert.equal(await page.textContent("#detail-heading"), "Core");
      let before = await camera();
      await page.focus("#chat-input");
      const pageY = await page.evaluate(() => scrollY);
      await send(null);
      assert.equal(requests.at(-1).focused, "core");
      assert.deepEqual(await camera(), before);
      assert.equal(await page.evaluate(() => scrollY), pageY);
      await send("<missing>");
      assert.deepEqual(await camera(), before);
      assert.equal(await page.textContent("#detail-heading"), "Core");
      assert.equal(await page.locator(".chat-note").last().textContent(), "Could not show <missing> on the graph.");
      assert.equal(await page.locator(".chat-note missing").count(), 0);
      for (const selection of [null, {locked: [], excluded: ["core"]}]) {
        await send("<missing>", selection, "A long answer.\n".repeat(300));
        const warnings = await page.locator(".chat-assistant").last().evaluate(answer => {
          const bounds = answer.parentElement.getBoundingClientRect(), notes = [];
          for (let node = answer.previousElementSibling; node?.matches(".chat-note"); node = node.previousElementSibling) {
            const box = node.getBoundingClientRect();
            notes.unshift({text: node.textContent, top: box.top - bounds.top, bottom: box.bottom - bounds.top});
          }
          return {notes, height: bounds.height};
        });
        assert.equal(warnings.notes.length, selection ? 2 : 1, "view warnings precede even a long answer");
        assert.ok(warnings.notes[0].top >= 0 && warnings.notes[0].top < 30, JSON.stringify(warnings));
        assert.ok(warnings.notes.at(-1).bottom <= warnings.height, JSON.stringify(warnings));
        assert.equal(warnings.notes.at(-1).text, "Could not show <missing> on the graph.");
        if (selection) assert.match(warnings.notes[0].text, /^Not applied:/);
        assert.deepEqual(await camera(), before);
        assert.equal(await page.evaluate(() => document.activeElement.id), "chat-input");
      }
      // A search hiding the target is cleared; both collapsed ancestors open.
      await page.fill("#tree-search", "Core");
      await send("extra");
      await centered("extra", "Extra");
      const nav = await navigation();
      assert.ok(["features", "tools"].every(id => nav.expandedIds.includes(id)), JSON.stringify(nav));
      assert.ok(nav.visibleIds.includes("neighbor"));
      assert.equal(await page.inputValue("#tree-search"), "");
      assert.equal(await page.textContent("#kept-value"), "1");
      assert.match(await page.textContent("#detail-badges"), /Dropped/);
      await shot("point");
      before = await camera();
      await send(null);
      assert.equal(requests.at(-1).focused, "extra");
      assert.deepEqual(requests.at(-1).selection, originalSelection);
      assert.deepEqual(await camera(), before);
      await send("features");
      await groupFramed("features", "Features");
      // Opening a collapsed nested group fits all its direct children, including siblings.
      await send("overview");
      assert.ok(!(await navigation()).visibleIds.includes("extra"));
      await send("tools");
      await groupFramed("tools", "Optional tools");
      assert.ok((await navigation()).expandedIds.includes("features"));
      before = await camera();
      await send(null);
      assert.equal(requests.at(-1).focused, "tools");
      assert.deepEqual(requests.at(-1).selection, originalSelection);
      assert.deepEqual(await camera(), before);
      await send("extra");
      await centered("extra", "Extra");
      await send("overview");
      assert.deepEqual(await camera(), initial);
      assert.deepEqual((await navigation()).expandedIds, []);
      assert.equal((await navigation()).focusId, "");
      assert.equal(await page.isDisabled("#scope-overview"), true);
      await shot("overview");
      await send(null);
      assert.equal(requests.at(-1).focused, null);
      assert.deepEqual(await camera(), initial);
      // Pointing at a top-level leaf leaves the initial branches open, but is not the overview camera.
      await send("core");
      await centered("core", "Core");
      assert.equal(await page.isDisabled("#scope-overview"), false, "Overview must let the person return after a chat jump");
      await page.click("#scope-overview");
      assert.deepEqual(await camera(), initial);
      assert.equal(await page.isDisabled("#scope-overview"), true);
      // A single reply can apply the new selection and point to its changed leaf.
      await send("extra", {locked: ["extra"], excluded: []});
      await centered("extra", "Extra");
      const total = await page.evaluate(() => JSON.parse(document.querySelector("#nanolize-data").textContent).plan.capabilities.length);
      assert.equal(await page.textContent("#kept-value"), String(total));
      assert.match(await page.textContent("#detail-badges"), /Selected/);
      await shot("selection-and-point");
      await send(null);
      assert.deepEqual(requests.at(-1).selection, {locked: ["extra"], excluded: [], carried: []});
      // Refusing a forbidden selection still leaves the independent pointing action usable.
      await send("core", {locked: [], excluded: ["core"]});
      await centered("core", "Core");
      assert.match(await page.locator(".chat-note").last().textContent(), /^Not applied:/);
      assert.equal(await page.textContent("#kept-value"), String(total));
      // A reply must not replace the drag's camera while the pointer is still down.
      for (const {view, selection, refused} of [
        {view: "core", selection: {locked: [], excluded: ["extra"]}},
        {view: "overview", selection: null},
        {view: "core", selection: {locked: [], excluded: ["core"]}, refused: true}
      ]) {
        await send("extra");
        await page.locator("#capability-tree").scrollIntoViewIfNeeded();
        let release;
        const gate = new Promise(resolve => { release = resolve; });
        await page.route("**/api/chat", async route => { await gate; await route.continue(); });
        const arrived = page.waitForRequest("**/api/chat");
        // The stub reads its answer from the question, so leave room for that JSON envelope.
        const answer = send(view, selection, refused ? "😀".repeat(19900) : undefined);
        await arrived;
        try {
          const box = await page.locator("#capability-tree").boundingBox(), x = box.x + 30, y = box.y + 30;
          await page.mouse.move(x, y); await page.mouse.down(); await page.mouse.move(x + 60, y + 30);
          const duringDrag = await camera();
          release(); await answer;
          assert.deepEqual(await camera(), duringDrag, "the active drag wins over the agent's pointing action");
          assert.equal(await page.textContent("#detail-heading"), "Extra");
          assert.equal(await page.textContent("#kept-value"), String(total - 1), "the independent selection still applies");
          assert.match(await page.locator(".chat-note").last().textContent(), /^View unchanged:/);
          await page.mouse.move(x + 61, y + 31);
          const continued = await camera();
          assert.ok(Math.abs(continued.x - duringDrag.x - 1) < 2 && Math.abs(continued.y - duringDrag.y - 1) < 2,
            JSON.stringify({duringDrag, continued}));
        } finally {
          release(); await answer; await page.mouse.up(); await page.unroute("**/api/chat");
        }
        await send(view);
        assert.match(requests.at(-1).messages.at(-2).text, /The page did not move the graph/,
          "the next agent sees that its earlier navigation was not applied");
        if (refused) {
          const history = requests.at(-1).messages.at(-2).text;
          assert.equal([...history].length, 20000);
          assert.match(history, /\[The page did not apply this selection: [^\]]+\]/);
          assert.ok(history.endsWith("[The page did not move the graph because the person was navigating it.]"));
        }
        if (view === "core") await centered("core", "Core");
        else assert.deepEqual(await camera(), initial);
      }
      // A wheel zoom in progress also wins; a null view adds no warning and lets it finish.
      for (const view of ["core", null]) {
        await send("extra");
        await page.route("**/api/chat", async route => {
          const response = await route.fetch();
          await page.dispatchEvent("#capability-tree", "wheel", {deltaY: -400, deltaMode: 0, clientX: 200, clientY: 200});
          await route.fulfill({response});
        });
        try {
          const notes = await page.locator(".chat-note").count();
          await send(view);
          assert.equal(await page.textContent("#detail-heading"), "Extra");
          assert.equal(await page.locator(".chat-note").count(), notes + Number(view != null));
          await page.waitForTimeout(900);
          assert.ok((await camera()).zoom > 1, "the person's zoom was allowed to finish");
        } finally { await page.unroute("**/api/chat"); }
      }
      // A two-finger scroll pans the graph: an answer that arrives meanwhile does not take the view either.
      await send("extra");
      await page.route("**/api/chat", async route => {
        const response = await route.fetch();
        await page.dispatchEvent("#capability-tree", "wheel", {deltaX: 90, deltaY: 0, deltaMode: 0, clientX: 200, clientY: 200});
        await route.fulfill({response});
      });
      try {
        await send("core");
        assert.equal(await page.textContent("#detail-heading"), "Extra");
        assert.match(await page.locator(".chat-note").last().textContent(), /^View unchanged: you are navigating/);
      } finally { await page.unroute("**/api/chat"); }
      await page.waitForTimeout(500);  // the pan is over
      // A press that leaves the graph before it becomes a drag is over as well: it is released where
      // the graph cannot hear it, and must not hold the view from then on.
      {
        const box = await page.locator("#capability-tree").boundingBox(), notes = await page.locator(".chat-note").count();
        await page.mouse.move(box.x + 3, box.y + 30); await page.mouse.down();
        await page.mouse.move(box.x - 20, box.y + 30); await page.mouse.up();
        await send("core");
        await centered("core", "Core");
        assert.equal(await page.locator(".chat-note").count(), notes, "an abandoned press is not navigating");
        // An empty view is a model's way of naming no place: nothing moves and nothing is reported missing.
        before = await camera();
        await send("");
        assert.deepEqual(await camera(), before);
        assert.equal(await page.locator(".chat-note").count(), notes);
      }
      // A group whose children do not all fit at a zoom that can be read is shown alone, readable, in the middle.
      await send("crowd");
      {
        const result = await page.evaluate(() => {
          const viewport = document.querySelector("#capability-tree"), frame = viewport.getBoundingClientRect();
          const box = [...viewport.querySelectorAll(".tree-item")].find(node => node.dataset.capabilityId === "crowd").getBoundingClientRect();
          return {dx: box.left + box.width / 2 - (frame.left + viewport.clientLeft + viewport.clientWidth / 2),
            dy: box.top + box.height / 2 - (frame.top + viewport.clientTop + viewport.clientHeight / 2),
            zoom: NanolizeCapabilityView.camera().zoom, overview: viewport.classList.contains("is-map-overview")};
        });
        assert.ok(result.zoom >= .65 && result.zoom <= 1 && !result.overview, JSON.stringify(result));
        assert.ok(Math.abs(result.dx) < 2 && Math.abs(result.dy) < 2, JSON.stringify(result));
        assert.equal(await page.textContent("#detail-heading"), "Crowd");
        assert.ok((await navigation()).visibleIds.includes("member-0"));
        t.diagnostic(JSON.stringify({viewportWidth: width, id: "crowd", ...result}));
      }
      // Mounting chat must still preserve an explicitly linked capability and its branch.
      await page.goto(url.split("/?key=")[0] + "/#node=extra");  // the page is open: its cookie serves this address
      await page.waitForTimeout(150);
      const linkedCamera = await camera();
      await send(null);
      assert.equal(requests.at(-1).focused, "extra");
      assert.equal(await page.textContent("#detail-heading"), "Extra");
      const linked = await navigation();
      assert.ok(["features", "tools"].every(id => linked.expandedIds.includes(id)));
      assert.deepEqual(await camera(), linkedCamera);
      assert.deepEqual(errors, []);
      await page.close();
    });
  } finally {
    await browser.close();
    server.kill();
  }
});
