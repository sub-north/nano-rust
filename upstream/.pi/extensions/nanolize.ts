// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Pi extension for nanolize: registers the version-checked nanolize stdio MCP
// server and injects a lightweight Pi tool/runner mapping when nanolize is used.
import { readFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const BOOTSTRAP_MARKER = "nanolize:pi-harness-mapping";
const NANOLIZE_MENTION = /\b(?:nanolize|simplify-code)\b|\/skill:nanolize(?:-run)?\b|\$nanolize\b/i;

function loadMcpConfig(): Record<string, unknown> {
  const raw = readFileSync(new URL("../../.codex-plugin/mcp.json", import.meta.url), "utf8");
  const parsed = JSON.parse(raw) as { mcpServers?: { nanolize?: Record<string, unknown> } };
  const server = parsed?.mcpServers?.nanolize;
  if (!server || typeof server !== "object" || typeof server.command !== "string") {
    throw new Error("nanolize Pi extension: missing mcpServers.nanolize in .codex-plugin/mcp.json");
  }
  const config: Record<string, unknown> = {
    command: server.command,
    args: Array.isArray(server.args) ? server.args : [],
    exposure: "direct",
  };
  if (server.env && typeof server.env === "object" && !Array.isArray(server.env)) {
    config.env = server.env;
  }
  if (typeof server.cwd === "string" && server.cwd) {
    config.cwd = server.cwd;
  }
  const timeout = typeof server.timeout === "number" ? server.timeout : server.startup_timeout_sec;
  if (typeof timeout === "number" && Number.isFinite(timeout) && timeout > 0) {
    config.timeout = timeout;
  }
  return config;
}

function piHarnessGuidance(): string {
  return `<NANOLIZE_PI_HARNESS>
${BOOTSTRAP_MARKER}
You are running nanolize inside the Pi coding-agent harness.
- The nanolize MCP server is already registered natively under the "nanolize" namespace; load its tools directly instead of running the CLI in a sandboxed shell.
- Pi loads nanolize skills from package.json ("/skill:nanolize", "/skill:nanolize-run", "/skill:simplify-code", or by reading their SKILL.md with "read").
- Pi's built-in coding tools are lowercase: "read", "write", "edit", "bash" (plus "grep", "find", "ls").
- When running the nanolize skill from Pi without an explicit "agent=" override, default to "agent=pi" using the Pi runner adapters in "nanolize.runners" (pi_author, pi_controller, pi_role) as documented under "With agent=pi" in skills/nanolize/SKILL.md.
</NANOLIZE_PI_HARNESS>`;
}

function textOf(message: unknown): string {
  if (!message || typeof message !== "object") return "";
  const content = (message as { content?: unknown }).content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part): part is { type?: unknown; text?: unknown } => Boolean(part) && typeof part === "object")
    .filter((part) => part.type === "text" && typeof part.text === "string")
    .map((part) => part.text as string)
    .join("\n");
}

function firstNonCompactionSummaryIndex(messages: unknown[]): number {
  let index = 0;
  while ((messages[index] as { role?: unknown } | undefined)?.role === "compactionSummary") {
    index += 1;
  }
  return index;
}

export default function nanolize(pi: ExtensionAPI) {
  if (typeof pi.registerMcpServer !== "function") {
    throw new Error("nanolize requires Pi with native MCP registration (tested with Pi 1.6.0).");
  }
  pi.registerMcpServer("nanolize", loadMcpConfig());

  if (typeof pi.on !== "function") {
    return;
  }

  let active = false;

  pi.on("session_start", async () => {
    active = false;
  });

  pi.on("session_compact", async () => {
    // Re-evaluate from the compacted context on the next provider request.
    active = false;
  });

  pi.on("context", async (event: { messages: unknown[] }) => {
    const messages = Array.isArray(event?.messages) ? event.messages : [];
    if (messages.some((message) => textOf(message).includes(BOOTSTRAP_MARKER))) {
      active = true;
      return;
    }
    if (!active && !messages.some((message) => NANOLIZE_MENTION.test(textOf(message)))) {
      return;
    }
    active = true;

    const guidanceMessage = {
      role: "user" as const,
      content: [{ type: "text" as const, text: piHarnessGuidance() }],
      timestamp: Date.now(),
    };
    const insertAt = firstNonCompactionSummaryIndex(messages);
    return {
      messages: [
        ...messages.slice(0, insertAt),
        guidanceMessage,
        ...messages.slice(insertAt),
      ],
    };
  });
}
