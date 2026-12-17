// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
/* The run page's usage of a controller job: each round's tokens and, apart, the cached part of their
   input (strategies.controller records both on each decision line), and the job's totals beside the
   controller's rounds in the verify stage. A round that used no metered agent shows no usage. */
const assert = require("node:assert/strict"), {test} = require("node:test");
const dashboard = require("../src/nanolize/assets/run-dashboard.js");

const STAGES = ["discover", "scope", "freeze", "rewrite", "verify", "deliver"]
  .map(id => ({id, title: id, role: "verifier"}));
const view = strategy => {
  const value = {project: "demo", stages: {}, events: [], review: null,
    job: {job_id: "a".repeat(32), status: "running", phase: "verifying", branch: "b", events: []},
    progress: {freeze: {}, limits: {}, attempts: [], counters: {}, strategy}};
  value.model = {stages: STAGES, current: 4, terminal: false, event_stages: [], calls: [], loops: {repair: 0, optimize: 0},
    states: STAGES.map((_, i) => i < 4 ? "done" : i === 4 ? "active" : "pending")};
  return value;
};
const controllerLine = strategy => dashboard.stageFlow(view(strategy), dashboard.model(view(strategy)), 4).items
  .find(entry => entry.label === "Controller").value;
function inChinese(run) {
  dashboard.setLocale("zh-CN");
  try { return run(); } finally { dashboard.setLocale("en"); }
}
const rounds = [{round: 1, outcome: "applied", calls: [{tool: "run_agent", status: "ok"}], tokens: 72806, cached_input_tokens: 33920},
  {round: 2, outcome: "unavailable", calls: [], tokens: 1200, cached_input_tokens: null},
  {round: 3, outcome: "budget_exhausted", calls: [], tokens: null, cached_input_tokens: null}];

test("each controller round shows its tokens and the cached part of their input apart", () => {
  assert.deepEqual(dashboard.controllerRows(rounds).map(row => row.usage),
    ["72,806 tokens · 33,920 cached input", "1,200 tokens", null]);
  inChinese(() => assert.deepEqual(dashboard.controllerRows(rounds.slice(0, 2)).map(row => row.usage),
    ["72,806 token · 其中缓存输入 33,920", "1,200 token"]));
});

test("the verify stage adds the controller's tokens and cached input to its rounds once it was asked", () => {
  const strategy = {name: "controller", max_rounds: 100, rounds: 2, calls: 3, fixed_steps: 0, tokens: 74006,
    cached_input_tokens: 33920, decisions: [{round: 1, outcome: "applied", tools: ["run_agent"]}]};
  assert.equal(controllerLine(strategy), "Round 1: run_agent · 2/100 rounds · 3 calls · 0 mainline steps · 74,006 tokens · 33,920 cached input");
  inChinese(() => assert.equal(controllerLine(strategy),
    "第 1 轮：run_agent · 2/100 轮 · 3 次调用 · 主线 0 步 · 74,006 token · 其中缓存输入 33,920"));
  // Not asked yet, or no usage recorded: no token count.
  assert.match(controllerLine({...strategy, rounds: 0, decisions: []}), /mainline steps$/);
  assert.match(controllerLine({...strategy, tokens: null}), /mainline steps$/);
});
