// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import test from "node:test";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const packageJsonPath = resolve(repoRoot, "package.json");
const extensionPath = resolve(repoRoot, ".pi/extensions/nanolize.ts");
const codexMcpPath = resolve(repoRoot, ".codex-plugin/mcp.json");

// The extension is a TypeScript file. A Node that reads TypeScript by itself (22.18 or later; an
// earlier one says nothing in process.features.typescript) loads it as it stands; on any other Node
// the tests that load it are skipped and say so, and the one that reads package.json still runs.
const skip = process.features.typescript
  ? false
  : `this Node (${process.version}) does not load TypeScript files by itself`;

async function loadExtension() {
  const registered = new Map();
  const handlers = new Map();
  const pi = {
    registerMcpServer(name, config) {
      registered.set(name, config);
    },
    on(event, handler) {
      if (!handlers.has(event)) handlers.set(event, []);
      handlers.get(event).push(handler);
    },
  };
  const mod = await import(pathToFileURL(extensionPath).href + `?cachebust=${Date.now()}-${Math.random()}`);
  mod.default(pi);
  return { registered, handlers };
}

function textOf(message) {
  if (typeof message.content === "string") return message.content;
  return message.content
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join("\n");
}

test("package.json declares a pi-package with skills and extension", async () => {
  const pkg = JSON.parse(await readFile(packageJsonPath, "utf8"));
  assert.equal(pkg.name, "nanolize");
  assert.ok(pkg.keywords.includes("pi-package"));
  assert.deepEqual(pkg.pi.skills, ["./skills"]);
  assert.deepEqual(pkg.pi.extensions, ["./.pi/extensions/nanolize.ts"]);
  // A "type" here would hold for every .js file of the repository: with "module", Node refuses the
  // page scripts in src/nanolize/assets that the other tests of this directory load with require().
  assert.equal("type" in pkg, false);
});

test("extension registers the version-checked nanolize MCP server and refuses Pi without MCP API", { skip }, async () => {
  const source = JSON.parse(await readFile(codexMcpPath, "utf8")).mcpServers.nanolize;
  const { registered, handlers } = await loadExtension();

  const server = registered.get("nanolize");
  assert.equal(server.command, source.command);
  assert.deepEqual(server.args, source.args);
  assert.equal(server.exposure, "direct");
  assert.equal(server.timeout, source.startup_timeout_sec);
  assert.equal("env_vars" in server, false);
  assert.equal("startup_timeout_sec" in server, false);
  assert.equal((handlers.get("resources_discover") ?? []).length, 0);
  for (const event of ["session_start", "session_compact", "context"]) {
    assert.equal((handlers.get(event) ?? []).length, 1, `missing ${event} handler`);
  }

  const mod = await import(pathToFileURL(extensionPath).href + `?nomcp=${Date.now()}`);
  assert.throws(() => mod.default({}), /native MCP registration/);
});

test("context hook stays silent for unrelated sessions and injects Pi mapping once nanolize is used", { skip }, async () => {
  const { handlers } = await loadExtension();
  const sessionStart = handlers.get("session_start")[0];
  const context = handlers.get("context")[0];

  await sessionStart({ type: "session_start" }, {});

  const unrelated = [{ role: "user", content: [{ type: "text", text: "Fix the typo in README" }], timestamp: 1 }];
  assert.equal(await context({ type: "context", messages: unrelated }, {}), undefined);

  const nanolizeMsg = [{ role: "user", content: [{ type: "text", text: "/skill:nanolize my-repo scope=core" }], timestamp: 2 }];
  const injected = await context({ type: "context", messages: nanolizeMsg }, {});
  assert.equal(injected.messages.length, 2);
  assert.match(textOf(injected.messages[0]), /nanolize:pi-harness-mapping/);
  assert.match(textOf(injected.messages[0]), /agent=pi/);
  assert.equal(injected.messages[1], nanolizeMsg[0]);

  // Idempotent when already present
  assert.equal(await context({ type: "context", messages: injected.messages }, {}), undefined);

  // Subsequent provider turns in the same active session continue receiving the mapping
  const followUp = [...nanolizeMsg, { role: "assistant", content: [{ type: "text", text: "Starting stage 01" }], timestamp: 3 }];
  const second = await context({ type: "context", messages: followUp }, {});
  assert.equal(second.messages.length, 3);
  assert.match(textOf(second.messages[0]), /nanolize:pi-harness-mapping/);
});

test("session_compact inserts Pi mapping after compaction summaries", { skip }, async () => {
  const { handlers } = await loadExtension();
  const compact = handlers.get("session_compact")[0];
  const context = handlers.get("context")[0];

  await compact({ type: "session_compact" }, {});
  const summary = { role: "compactionSummary", content: "Prior nanolize run summary" };
  const user = { role: "user", content: [{ type: "text", text: "Continue" }], timestamp: 4 };
  const result = await context({ type: "context", messages: [summary, user] }, {});
  assert.equal(result.messages.length, 3);
  assert.equal(result.messages[0], summary);
  assert.match(textOf(result.messages[1]), /nanolize:pi-harness-mapping/);
  assert.equal(result.messages[2], user);
});
