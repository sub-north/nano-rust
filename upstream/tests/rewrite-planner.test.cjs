// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict"), {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");
const execution = require("../src/nanolize/assets/execution.js");
function fixture() {
  return {mode: "rewrite", scope_policy: "explicit", retain_percent: 50, locked: [], excluded: [],
    baseline: {source_lines: 100}, protected_files: ["unmapped"],
    inventory: {core: {lines: 30}, extra: {lines: 65}, unmapped: {lines: 5}},
    capabilities: [
      {id: "core", label: "Core", required: true, parent: null, depends_on: [], files: ["core"], depth: 0},
      {id: "extra", label: "Complete extension", parent: "core", depends_on: [], files: ["extra"], depth: 1}
    ], manifest: {checks: [{name: "complete", capabilities: ["core", "extra"]}]}};
}
const selection = () => ({schema_version: 3,
  manifest_sha256: "a".repeat(64), retain_percent: 25, locked: [], excluded: []});

test("rewrite preserves every selected capability at a small budget", () => {
  const plan = fixture(), before = JSON.stringify(plan);
  const result = planner.planCapabilities(plan, {retainPercent: 1});
  assert.equal(result.mode, "rewrite");
  assert.equal(result.status, "rewrite_planned");
  assert.deepEqual(result.selection.kept, ["core", "extra"]);
  assert.deepEqual(result.selection.removed, []);
  assert.equal(result.selection.source_lines, 100);
  assert.deepEqual(result.source_budget, {kind: "rewrite_target", target_percent: 1,
    target_lines: 1, actual_lines: null});
  assert.deepEqual(result.checks.retired, []);
  assert.deepEqual(result.checks.needs_adaptation, []);
  assert.equal(result.checks.retained.length, 1);
  assert.equal(JSON.stringify(plan), before);
});

test("a pinned check covers no capability, as in the backend's plan", () => {
  // The published plan marks a check the test design kept without knockout evidence: its leaf stays unverified.
  const plan = fixture();
  plan.manifest.checks = [{name: "core", capabilities: ["core"], role: "original"},
    {name: "kept", capabilities: ["extra"], role: "contract", pinned: true}];
  assert.deepEqual(planner.planCapabilities(plan, {}).unverified_capabilities, ["extra"]);
  plan.manifest.checks[1] = {name: "kept", capabilities: ["extra"], role: "contract"};
  assert.deepEqual(planner.planCapabilities(plan, {}).unverified_capabilities, []);
});

test("a count check is in no group of checks and covers no capability, as in the backend's plan", () => {
  // The owner's result page plans from the job's own plan, whose manifest holds the count files' checks.
  const plan = fixture();
  plan.manifest.checks = [{name: "core", capabilities: ["core"], role: "original"},
    {name: "performance-extra-1", capabilities: ["extra"], role: "contract", count: true}];
  const planned = planner.planCapabilities(plan, {});
  assert.deepEqual([planned.checks.retained, planned.checks.retired, planned.checks.needs_adaptation]
    .map(group => group.map(check => check.name)), [["core"], [], []]);
  assert.deepEqual(planned.unverified_capabilities, ["extra"]);
  plan.manifest.checks[1] = {name: "extra", capabilities: ["extra"], role: "contract"};
  assert.deepEqual(planner.planCapabilities(plan, {}).unverified_capabilities, []);
});

test("a check of recovered tests is retired where the selection leaves one of its capabilities out, as in the backend's plan", () => {
  // The published plan marks a check a conversion added for the tests it recovered. Nobody wrote it, so
  // nobody could adapt it: it leaves with the capability, and the owner's own mixed check still asks.
  const plan = fixture();
  plan.capabilities.push({id: "more", label: "Another extension", parent: "core", depends_on: [], files: ["more"], depth: 1});
  plan.inventory.more = {lines: 0};
  plan.manifest.checks = [{name: "owners", capabilities: ["extra", "more"], role: "original"},
    {name: "recovered-a", capabilities: ["extra", "more"], role: "contract", recovered: true}];
  const chosen = planner.planCapabilities(plan, {excluded: ["more"]}).checks;
  assert.deepEqual([chosen.retained, chosen.retired, chosen.needs_adaptation].map(group => group.map(check => check.name)),
    [[], ["recovered-a"], ["owners"]]);
  const whole = planner.planCapabilities(plan, {}).checks;
  assert.deepEqual(whole.retained.map(check => check.name), ["owners", "recovered-a"]);
});

test("legacy policies are refused and zero is never an implementation budget", () => {
  assert.throws(() => planner.planCapabilities(fixture(), {mode: "prune"}), /Mode/);
  assert.throws(() => planner.planCapabilities(fixture(), {scopePolicy: null}), /Mode/);
  assert.throws(() => planner.planCapabilities(fixture(), {retainPercent: 0}), /greater than 0/);
  assert.throws(() => planner.buildStages(fixture(), [], ["extra"], "prune", null), /Mode/);
});

test("schema3 accepts explicit exclusions and rejects ambiguous legacy submissions", () => {
  assert.deepEqual(execution.selectionPayload(selection()), selection());
  const reduced = {...selection(), excluded: ["extra"]};
  assert.deepEqual(execution.selectionPayload(reduced), reduced);
  for (const invalid of [
    {...selection(), schema_version: 1}, {...selection(), schema_version: 2, mode: "rewrite"},
    {...selection(), mode: "rewrite"}, {...selection(), mode: "unknown"},
    {...selection(), retain_percent: 0}, {...selection(), runner: ["evil"]}
  ]) assert.throws(() => execution.selectionPayload(invalid));
});

test("explicit scope stays fixed while target changes and may omit optional capabilities", () => {
  const plan = {...fixture(), mode: "rewrite", scope_policy: "explicit"};
  for (const retainPercent of [0.1, 20, 50, 100]) {
    const full = planner.planCapabilities(plan, {retainPercent});
    assert.deepEqual(full.selection.kept, ["core", "extra"]);
    assert.deepEqual(full.selection.removed, []);
    const chosen = planner.planCapabilities(plan, {retainPercent, excluded: ["extra"]});
    assert.equal(chosen.scope_policy, "explicit");
    assert.equal(chosen.status, "rewrite_planned");
    assert.deepEqual(chosen.selection.kept, ["core"]);
    assert.deepEqual(chosen.selection.removed, ["extra"]);
    assert.equal(chosen.steps.length, 1);
    assert.equal(chosen.source_budget.target_lines, retainPercent);
    assert.equal(chosen.selection.source_lines, 35);
    assert.equal(chosen.checks.needs_adaptation.length, 1);
  }
  assert.throws(() => planner.planCapabilities(plan, {excluded: ["core"]}), /conflicts/);
  assert.throws(() => planner.planCapabilities(plan, {excluded: ["extra"], locked: ["extra"]}), /conflicts/);
  assert.throws(() => planner.planCapabilities(plan, {retainPercent: 0}), /greater than 0/);
  assert.throws(() => planner.planCapabilities(plan, {mode: "prune"}), /Mode/);
});

test("portal handoff retains the explicit scope and code target", () => {
  const url = new URL(execution.portalURL({mode: "portal", portal_url: "https://owner.example/run",
    operation_contract_digest: "c".repeat(64)}, selection(), "rewrite-1"));
  assert.deepEqual(JSON.parse(url.searchParams.get("nanolize-selection")), selection());
});

test("live submission and saved-state reload round-trip schema3 decisions", async () => {
  const saved = new Map(), calls = [];
  const storage = {getItem: k => saved.get(k) || null, setItem: (k, v) => saved.set(k, v)};
  const fetch = async (url, init) => {
    calls.push({url, init});
    const value = init.method === "POST" ? {job_id: "rewrite-job", status_url: "/api/jobs/rewrite-job"}
      : {job_id: "rewrite-job", status: "succeeded", phase: "verification", result: {}};
    return {status: init.method === "POST" ? 202 : 200, ok: true, json: async () => value};
  };
  const options = {config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: "c".repeat(64)},
    manifestHash: "a".repeat(64), fetch, storage, crypto: require("node:crypto").webcrypto,
    schedule: () => 1, cancel() {}};
  const client = execution.createClient(options);
  assert.equal(await client.submit(selection()), true);
  await new Promise(resolve => setImmediate(resolve));
  const request = JSON.parse(calls.find(c => c.init.method === "POST").init.body);
  assert.deepEqual(request, {...selection(), operation_contract_digest: "c".repeat(64)});
  client.destroy();
  const reloaded = execution.createClient(options);
  assert.deepEqual(reloaded.getState().record.selection, selection());
  await reloaded.resume();
  assert.equal(calls.filter(c => c.init.method === "POST").length, 1);
  assert.equal(reloaded.getState().job.status, "succeeded");
  reloaded.destroy();
});

test("the review says what became of the tests of a check that was not kept as written, and promises gaps only where some stay", () => {
  // One check, three tests: two recovered and one internal. The page said "3 test functions as written, 2 of
  // them using only the public interface ... delivered with gaps"; the job's record has nothing unverified.
  const check = (number, capabilities, functions) => ({check: "original-check-" + number, capabilities, left_out: "split",
    tests: functions.length, functions});
  const recovered = {original_checks: [check(1, ["core"], [0, 1, 2])], original_tests: ["criterion", "criterion", "set_aside"]};
  const left = planner.leftOut(recovered, ["core"]);
  assert.deepEqual({groups: left.groups, tests: left.tests, criterion: left.criterion, set_aside: left.set_aside, open: left.open},
    {groups: 1, tests: 3, criterion: 2, set_aside: 1, open: 0});
  const text = planner.leftOutText(left);
  assert.match(text, /^1 original check group did not stay in acceptance as written when the manifest was converted: 3 test functions as written\./);
  assert.match(text, /Acceptance criteria again in the whole conversion \(the file stays a check, or the test was recovered into a new test file\): 2\./);
  assert.match(text, /Set aside \(private structure alone, or no statement\): 1\./);
  assert.match(text, /None of them stays unverified, so they add no gap to a job\.$/);
  assert.doesNotMatch(text, /delivered with gaps/);
  // Tests to migrate and tests that left with their check are what stays unverified, and what the promise counts.
  const mixed = {original_checks: [check(1, ["core"], [0, 1, 2, 3]), check(2, ["extra"], [2, 3, 4])],
    original_tests: ["criterion", "migrate", "left_public", "left_coupled", "migrate"]};
  const both = planner.leftOut(mixed, ["core", "extra"]);
  // A test that two checks name is one test: five functions, not seven.
  assert.deepEqual({groups: both.groups, tests: both.tests, criterion: both.criterion, migrate: both.migrate,
    left_public: both.left_public, left_coupled: both.left_coupled, open: both.open, capabilities: both.capabilities},
    {groups: 2, tests: 5, criterion: 1, migrate: 2, left_public: 1, left_coupled: 1, open: 4, capabilities: ["core", "extra"]});
  const said = planner.leftOutText(both);
  assert.match(said, /For the job's test design to rewrite through the public interface, unverified until it has: 2\./);
  assert.match(said, /Left acceptance with their check, judged by nothing in a job: 2, 1 of them using only the public interface\./);
  assert.match(said, /delivered with gaps while any of these 4 remain unverified, and reports how many\.$/);
  // Only the checks of the modules in scope count; a check that names no module belongs to every scope.
  const one = planner.leftOut(mixed, ["extra"]);
  assert.deepEqual({groups: one.groups, tests: one.tests, open: one.open}, {groups: 1, tests: 3, open: 3});
  assert.equal(planner.leftOut({original_checks: [check(1, [], [0])], original_tests: ["left_public"]}, ["extra"]).groups, 1);
  assert.equal(planner.leftOut({}, ["core"]).groups, 0);
  // A private plan (a local page) holds the manifest's record itself: the page reads the same view from it.
  const test = (id, coupled, disposition) => ({id, coupled, ...(disposition ? {disposition} : {})});
  const local = {manifest: {original_checks: [
    {name: "tests-a", check: {name: "tests-a", capabilities: ["core", "cli"]}, left_out: "private_structure",
      tests: [test("tests/a.py::test_one", false), test("tests/a.py::test_two", true)]},
    {name: "tests-b", check: {name: "tests-b", capabilities: ["cli"]}, left_out: "split",
      tests: [test("tests/b.py::test_kept", false, "recovered"), test("tests/b.py::test_moved", true, "migrate"),
        test("tests/b.py::test_inner", true, "internal"), test("tests/b.py::test_empty", false, "not_behavior"),
        test("tests/a.py::test_one", false)]}]}};
  const read = planner.leftOut(local, ["cli"]);
  assert.deepEqual({groups: read.groups, tests: read.tests, criterion: read.criterion, migrate: read.migrate, set_aside: read.set_aside,
    left_public: read.left_public, left_coupled: read.left_coupled, open: read.open},
    {groups: 2, tests: 6, criterion: 1, migrate: 1, set_aside: 2, left_public: 1, left_coupled: 1, open: 3});
  // A criterion is one while the check that runs it is in the selection. With cli deselected the page said
  // four criteria, the job's record three: a recovered check leaves with a capability it declares, and its
  // tests with it (outside the scope, no gap); a check that is not recovered needs adaptation, and its tests
  // are unverified until it has (a gap).
  const scoped = {original_checks: [check(1, ["core"], [0, 1, 2, 3, 4])],
    original_tests: ["criterion", "criterion", "criterion", "criterion", "migrate"],
    original_runs: [0, 0, 1, 2, null],
    original_runners: [{capabilities: ["core"], recovered: true}, {capabilities: ["core", "cli"], recovered: true},
      {capabilities: ["core", "cli"], recovered: false}]};
  const all = planner.leftOut(scoped, ["core"], ["core", "cli"]);
  assert.deepEqual({criterion: all.criterion, outside: all.outside, adapt: all.adapt, open: all.open},
    {criterion: 4, outside: 0, adapt: 0, open: 1});
  const narrow = planner.leftOut(scoped, ["core"], ["core"]);
  assert.deepEqual({tests: narrow.tests, criterion: narrow.criterion, outside: narrow.outside, adapt: narrow.adapt, open: narrow.open},
    {tests: 5, criterion: 2, outside: 1, adapt: 1, open: 2});
  const scopedText = planner.leftOutText(narrow);
  assert.match(scopedText, /Acceptance criteria again \(the file stays a check, or the test was recovered into a new test file\): 2\./);
  assert.match(scopedText, /Outside the selected scope with the check that runs them: 1\./);
  assert.match(scopedText, /Run by a check that reaches outside the selected scope and needs adaptation, unverified until it has: 1\./);
  assert.match(scopedText, /while any of these 2 remain unverified/);
  assert.match(planner.leftOutText(all), /delivered with gaps while this one remains unverified\.$/);
  // A page that is not told which check runs a criterion says that its number is of the whole conversion.
  assert.match(planner.leftOutText(planner.leftOut(recovered, ["core"])), /Acceptance criteria again in the whole conversion \(/);
  // The local page reads the checks of a private plan by the same rule.
  const privately = {manifest: {checks: [{name: "recovered-b", capabilities: ["cli", "core"], role: "contract",
      test_nodes: ["tests/test_nanolize_recovered_b.py::test_kept"]}],
    original_checks: [{name: "tests-b", check: {name: "tests-b", capabilities: ["core"]}, left_out: "split",
      tests: [{id: "tests/b.py::test_kept", coupled: false, disposition: "recovered", check: "recovered-b"}]}]}};
  assert.deepEqual([planner.leftOut(privately, ["core"], ["core", "cli"]).criterion, planner.leftOut(privately, ["core"], ["core"]).outside], [1, 1]);
  // A plan from before the conversion decided by test function has counts only: no promise is made of them.
  const old = planner.leftOut({original_checks: [{check: "original-check-1", capabilities: ["core"], left_out: "private_structure",
    tests: 3, public: 2}]}, ["core"]);
  assert.deepEqual({groups: old.groups, tests: old.tests, decided: old.decided}, {groups: 1, tests: 3, decided: false});
  assert.match(planner.leftOutText(old), /3 test functions as written\. Regenerate the review to see what became of each\.$/);
});

test("capabilities their owner keeps as the original's on the page: the plan as the review made again would hold it", () => {
  /* Before: a page could say what the manifest carries and what else could be kept, with the text to type when
     the run starts. Now a selection names capabilities to keep (carried), and the page shows what that does
     before Submit (keeping): the files under carry as the owner's choice, out of the sizes on both sides. */
  const plan = {mode: "rewrite", scope_policy: "explicit", retain_percent: 50, locked: [], excluded: [],
    capabilities: [{id: "core", required: true, parent: null, files: ["core.py"]}, {id: "extra", parent: null, files: ["extra.py", "shared.py"]},
      {id: "more", parent: null, files: ["shared.py", "more.py"]}, {id: "group", parent: null, files: []}],
    inventory: {"core.py": {lines: 10}, "extra.py": {lines: 30}, "shared.py": {lines: 5}, "more.py": {lines: 8}},
    size_measurement: {metric: "tokens", configuration_tokens: 7, inventory: {"core.py": {tokens: 100}, "extra.py": {tokens: 300}, "shared.py": {tokens: 50}, "more.py": {tokens: 80}}},
    baseline: {total_tokens: 537, source_tokens: 530, source_lines: 53, tokenizer: "x"}, manifest: {checks: []}, protected_files: []};
  const before = JSON.stringify(plan);
  assert.deepEqual([...planner.canKeep(plan).keys()], ["core", "extra", "more"], "a group that maps no file is offered through what is under it");
  assert.equal(planner.keeping(plan, []), plan);
  assert.equal(planner.keeping(plan, ["group"]), plan, "nothing is added: the plan itself");
  const kept = planner.keeping(plan, ["extra"]);
  assert.equal(JSON.stringify(plan), before, "the plan is not changed");
  assert.deepEqual(kept.manifest.carry, ["extra.py", "shared.py"]);
  assert.deepEqual(kept.manifest.carry_reasons, {"extra.py": "owner_choice", "shared.py": "owner_choice"});
  // A capability with nothing left to write is declared; one that shares a kept file is kept in part and is not.
  assert.deepEqual(kept.manifest.carried_capabilities, [{capability: "extra", reason: "owner_choice"}]);
  assert.deepEqual([...planner.canKeep(kept).keys()], ["core", "more"]);
  // The kept files count on neither side: the selection's tokens and the baseline lose them alike.
  const full = planner.planCapabilities(plan, {excluded: []}).selection, held = planner.planCapabilities(kept, {excluded: []}).selection;
  assert.deepEqual([full.total_tokens, held.total_tokens, kept.baseline.total_tokens, kept.baseline.source_lines], [537, 187, 187, 18]);
  // What the page says of kept code counts them under the owner's choice, with their tokens.
  const view = planner.keptView(kept, held.kept, {}, held, 50);
  assert.deepEqual(view.rows.map(row => [row.group, row.files, row.tokens, row.capabilities]), [["chosen", 2, 350, ["extra"]]]);
  assert.deepEqual([view.capabilities.get("extra").kept, view.capabilities.get("more").kept, view.capabilities.get("more").files], [2, 1, 2]);
  // Kept again, it is the same plan; a capability the manifest listed as not in this edition is listed no more.
  assert.equal(planner.keeping(kept, ["extra"]), kept);
  const listed = {...plan, manifest: {checks: [], dropped_capabilities: [{capability: "extra", reason: "needs_gpu"}, {capability: "core", reason: "needs_gpu"}]}};
  assert.deepEqual(planner.keeping(listed, ["extra"]).manifest.dropped_capabilities.map(entry => entry.capability), ["core"]);
});
