// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict"), {test} = require("node:test");
const crypto = require("node:crypto").webcrypto;
const execution = require("../src/nanolize/assets/execution.js");
const CONTRACT = "c".repeat(64);
const selection = () => ({schema_version: 3, manifest_sha256: "a".repeat(64), retain_percent: 50, locked: [], excluded: []});
const response = (status, value) => ({status, ok: status >= 200 && status < 300, json: async () => value});
const storage = () => {const values = new Map(); return {getItem: key => values.get(key) || null, setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};};
const tick = () => new Promise(resolve => setImmediate(resolve));

const texts = job => execution.progressLines(job).map(line => line.text || line.link || (line.list || []).join(" | "));

test("every status and repair reason the service records has its own message", () => {
  // The selection page shows the service's own record; before, its copy of the filter turned these into "unknown".
  const source = require("node:fs").readFileSync(require("node:path").join(__dirname, "../src/nanolize/execution.py"), "utf8");
  const decision = source.slice(source.indexOf('reason = ("frozen_evidence_changed"'), source.indexOf("def ", source.indexOf('reason = ("frozen_evidence_changed"')));
  const reasons = new Set([...decision.matchAll(/"([a-z]+(?:_[a-z]+)+)"/g)].map(match => match[1]).filter(word => Object.hasOwn(execution.repairReasons, word) || /^(retrying|restoring)_|_(reached|failure|failures|changed|stalled|exhausted)$/.test(word)));
  for (const reason of ["repair_stalled", "restoring_accepted_candidate", "time_exhausted", "inconclusive_checks", "repair_limit_reached"]) reasons.add(reason);
  for (const reason of reasons) {
    assert.ok(Object.hasOwn(execution.repairReasons, reason), reason);
    const lines = texts({status: "failed", result: {repair: {reason, completed_repairs: 3, failed_checks: ["check-1"], unverified_checks: 2}}});
    assert.ok(lines.includes(execution.repairReasons[reason]), reason);
    assert.ok(lines.includes("Automatic repair: 3 rounds · 1 remaining failed check groups · 2 unverified check groups"));
  }
  // And the page keeps words for no reason the service names nowhere (the retry after a rejected output is named in job_tools/decide.py).
  const named = source + require("node:fs").readFileSync(require("node:path").join(__dirname, "../src/nanolize/job_tools/decide.py"), "utf8");
  for (const reason of Object.keys(execution.repairReasons)) assert.ok(named.includes('"' + reason + '"'), reason);
  for (const status of ["queued", "running", "cancel_requested", "cancelling", "cleanup_pending", "succeeded", "completed_with_gaps",
    "delivered_with_failures", "failed", "cancelled"]) assert.ok(Object.hasOwn(execution.statusLabels, status), status);
  const stalled = texts({status: "delivered_with_failures", phase: "completed", result: {summary: "Repair stopped after 3 rounds without progress.",
    repair: {reason: "repair_stalled", completed_repairs: 4, failed_checks: [], unverified_checks: 0}, installation: {status: "failed", checks_passed: 1, checks_total: 3}}});
  assert.equal(stalled[0], "Status: Delivered with unresolved test failures · Phase: completed");
  assert.ok(stalled.includes("Repair stopped after 3 rounds without progress."));
  assert.ok(stalled.includes("Fresh installation: failed · 1/3 checks passed"));
  assert.ok(stalled.includes("Review the verification report for coverage and limitations."));
});

function options(fetch, extra = {}) {
  return {config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT}, manifestHash: "a".repeat(64), fetch, crypto,
    schedule: () => 1, cancel() {}, ...extra};
}

test("portal handoff preserves five export fields and carries source-page contract separately", () => {
  const url = new URL(execution.portalURL({mode: "portal", portal_url: "https://owner.example/run", operation_contract_digest: CONTRACT}, selection(), "request-1"));
  assert.equal(url.origin + url.pathname, "https://owner.example/run");
  assert.equal(url.hash, "");
  assert.deepEqual([...url.searchParams.keys()], ["nanolize-selection", "nanolize-request", "nanolize-contract"]);
  assert.deepEqual(JSON.parse(url.searchParams.get("nanolize-selection")), selection());
  assert.equal(url.searchParams.get("nanolize-request"), "request-1");
  assert.equal(url.searchParams.get("nanolize-contract"), CONTRACT);
  assert.equal(Object.keys(execution.selectionPayload(selection())).length, 5);
  assert.throws(() => execution.portalURL({mode: "portal", portal_url: "https://owner.example/run"}, selection(), "request-1"), /unknown operation contract/);
  assert.throws(() => execution.selectionPayload({...selection(), operation_contract_digest: CONTRACT}));
  assert.throws(() => execution.selectionPayload({...selection(), argv: ["runner"]}));
  assert.throws(() => execution.selectionPayload({...selection(), task_effort_enabled: false}), /Invalid capability selection/);
});

test("static and live selection payloads preserve the core retention boundaries", () => {
  for (const retain_percent of [0.5, 50, 100]) {
    assert.equal(execution.selectionPayload({...selection(), retain_percent}).retain_percent, retain_percent);
  }
  for (const retain_percent of [0, -0.01, 100.01, NaN, Infinity, -Infinity, true, "50", null]) {
    assert.throws(() => execution.selectionPayload({...selection(), retain_percent}));
  }
});

test("double submission sends one six-field live request and retains verification gaps as a terminal state", async () => {
  const calls = []; let accept;
  const client = execution.createClient(options(async (url, init) => {
    calls.push({url, init});
    if (init.method === "POST") return new Promise(resolve => {accept = resolve;});
    return response(200, {job_id: "job-1", status: "completed_with_gaps", phase: "verification", events: [], result: {summary: "Missing coverage remains."}});
  }));
  const first = client.submit(selection());
  assert.equal(await client.submit(selection()), false);
  accept(response(202, {job_id: "job-1", status_url: "/api/jobs/job-1"}));
  assert.equal(await first, true); await tick();
  assert.equal(calls.filter(call => call.init.method === "POST").length, 1);
  assert.deepEqual(JSON.parse(calls[0].init.body), {...selection(), operation_contract_digest: CONTRACT});
  assert(calls[0].init.headers["Idempotency-Key"]);
  assert.equal(client.getState().job.status, "completed_with_gaps");
  assert.equal(client.getState().busy, false);
  client.destroy();
});

test("reload resumes the known job through GET and never submits another job", async () => {
  const saved = storage(), methods = [];
  const fetch = async (url, init) => {
    methods.push(init.method);
    return init.method === "POST" ? response(202, {job_id: "job-2", status_url: "/api/jobs/job-2"}) :
      response(200, {job_id: "job-2", status: "running", phase: "refactor", events: []});
  };
  const first = execution.createClient(options(fetch, {storage: saved}));
  await first.submit(selection()); await tick(); first.destroy();
  const reloaded = execution.createClient(options(fetch, {storage: saved}));
  assert.equal(reloaded.getState().record.job_id, "job-2");
  await reloaded.resume();
  assert.equal(methods.filter(method => method === "POST").length, 1);
  assert.equal(methods.at(-1), "GET");
  reloaded.destroy();
});

test("an uncertain failed submission retries its original key and selection despite new choices", async () => {
  const saved = storage(), calls = [];
  const fetch = async (url, init) => {calls.push(init); return response(503, {});};
  const first = execution.createClient(options(fetch, {storage: saved}));
  assert.equal(await first.submit(selection()), false);
  assert.match(first.getState().error, /HTTP 503/);
  assert.equal(first.getState().job, null); first.destroy();
  const reloaded = execution.createClient(options(fetch, {storage: saved}));
  assert.equal(calls.length, 1);
  await reloaded.submit({...selection(), retain_percent: 25, locked: ["extra"]});
  assert.equal(calls[0].headers["Idempotency-Key"], calls[1].headers["Idempotency-Key"]);
  assert.equal(calls[0].body, calls[1].body);
  reloaded.destroy();
});

test("untrusted status routes are rejected and status text never becomes executable HTML", async () => {
  const calls = [];
  const client = execution.createClient(options(async (url, init) => {
    calls.push(url); return response(202, {job_id: "job-3", status_url: "https://other.example/status"});
  }));
  assert.equal(await client.submit(selection()), false);
  assert.equal(calls.length, 1);
  assert.equal(client.getState().job, null);
  assert(client.getState().error);
  const lines = execution.progressLines({job_id: "job-4", status: "failed", phase: "<img onerror=evil()>",
    result: {url: "javascript:evil()", summary: "<script>evil()</script>"}});
  assert.ok(!lines.some(line => line.href), "a javascript: result link is not rendered");
  assert.ok(lines.some(line => line.text === "<script>evil()</script>"), "status text is shown as text");
  client.destroy();
});

test("missing or stale saved contracts never borrow a new page identity to submit", async () => {
  let calls = 0;
  const missing = execution.createClient(options(async () => { calls++; }, {config: {mode: "api", submit_url: "/api/jobs"}}));
  assert.equal(await missing.submit(selection()), false);
  assert.equal(calls, 0);
  assert.match(missing.getState().error, /unknown or stale/);
  missing.destroy();
  for (const digest of [undefined, "d".repeat(64)]) {
    const saved = storage();
    saved.setItem("nanolize:execution::/api/jobs:" + "a".repeat(64), JSON.stringify({request_key: "saved-request", selection: selection(), operation_contract_digest: digest}));
    const client = execution.createClient(options(async () => { calls++; }, {storage: saved}));
    assert.equal(await client.submit(selection()), false);
    assert.equal(calls, 0);
    client.destroy();
  }
});

test("a 409 contract conflict keeps the original digest and never upgrades or auto-retries", async () => {
  const calls = [];
  const client = execution.createClient(options(async (url, init) => {
    calls.push({url, init}); return response(409, {code: "operation_contract_mismatch", operation_contract_digest: "e".repeat(64)});
  }));
  assert.equal(await client.submit(selection()), false);
  assert.equal(calls.length, 1);
  assert.match(client.getState().error, /reload the current review/);
  assert.equal(client.getState().record, null);
  await client.submit(selection());
  assert.equal(JSON.parse(calls[1].init.body).operation_contract_digest, CONTRACT);
  client.destroy();
});

test("a refused submission is forgotten: the next press sends the current selection with a fresh key", async () => {
  // Before: a 400 readiness refusal was replayed with its saved selection and key forever, even after reload.
  const saved = storage(), calls = [];
  const fetch = async (url, init) => {calls.push(init); return response(400, {error: "This selection cannot start: selected_leaf_checks_missing (extra)."});};
  const client = execution.createClient(options(fetch, {storage: saved}));
  assert.equal(await client.submit({...selection(), locked: ["extra"]}), false);
  assert.match(client.getState().error, /HTTP 400\. This selection cannot start/);
  assert.equal(client.getState().record, null);
  await client.submit(selection());
  assert.notEqual(calls[0].headers["Idempotency-Key"], calls[1].headers["Idempotency-Key"]);
  assert.deepEqual(JSON.parse(calls[1].body).locked, []);
  client.destroy();
  assert.equal(execution.createClient(options(fetch, {storage: saved})).getState().record, null);
});

test("a saved record belongs to one review and never reaches another run's page", () => {
  const saved = storage();
  const first = {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT, review_id: "1".repeat(32)};
  saved.setItem("nanolize:execution:" + "1".repeat(32) + ":/api/jobs:" + "a".repeat(64), JSON.stringify({
    request_key: "first-run", selection: selection(), operation_contract_digest: CONTRACT, job_id: "old-job", status_url: "/api/jobs/old-job"}));
  const same = execution.createClient(options(async () => response(200, {}), {config: first, storage: saved}));
  assert.equal(same.getState().record.job_id, "old-job");
  same.destroy();
  const other = execution.createClient(options(async () => response(200, {}), {config: {...first, review_id: "2".repeat(32)}, storage: saved}));
  assert.equal(other.getState().record, null, "another review starts clean");
  other.destroy();
});

function savedJob() {
  const saved = storage();
  saved.setItem("nanolize:execution::/api/jobs:" + "a".repeat(64), JSON.stringify({
    request_key: "original-request", selection: selection(), operation_contract_digest: CONTRACT,
    job_id: "existing-job", status_url: "/api/jobs/existing-job"
  }));
  return saved;
}

test("cancel, cleanup retries and checkpoint resume address one existing job without resubmission", async () => {
  const calls = []; let cleanupAttempts = 0;
  const client = execution.createClient(options(async (url, init) => {
    calls.push({url, init});
    const common = {job_id: "existing-job", phase: "refactoring", events: [], attempt: 1, max_attempts: 3};
    // Each record lists the controls the service offers for it (ExecutionController.status).
    if (init.method === "GET") return response(200, {...common, status: "running", actions: ["cancel"], executor: {kind: "slurm", state: "RUNNING"}});
    assert.deepEqual(JSON.parse(init.body), {operation_contract_digest: CONTRACT});
    assert.equal(init.headers["Idempotency-Key"], undefined);
    if (url.endsWith("/cancel")) return response(202, {...common, status: "cancelling", cleanup_pending: true, actions: ["cleanup"]});
    if (url.endsWith("/cleanup")) return ++cleanupAttempts === 1 ? response(503, {message: "Shutdown not confirmed"}) :
      response(202, {...common, status: "cancelled", cleanup_pending: false, resume_available: true, actions: ["resume"]});
    if (url.endsWith("/resume")) return response(202, {...common, status: "queued", resume_available: false, actions: ["cancel"]});
    assert.fail("Unexpected request route");
  }, {storage: savedJob()}));
  await client.resume();
  assert.equal(client.getState().job.executor.kind, "slurm");
  assert.equal(await client.control("resume"), false);
  assert.equal(await client.control("cancel"), true);
  assert.equal(client.getState().job.status, "cancelling");
  assert.equal(await client.control("cancel"), false);
  assert.equal(await client.control("resume"), false);
  assert.equal(await client.control("cleanup"), false);
  assert.match(client.getState().error, /Shutdown not confirmed/);
  assert.equal(await client.control("cleanup"), true);
  assert.equal(await client.control("resume"), true);
  assert.equal(client.getState().job.status, "queued");
  assert.equal(calls.filter(call => call.url === "/api/jobs").length, 0);
  assert.equal(client.getState().record.job_id, "existing-job");
  client.destroy();
});

test("double resume is suppressed and unknown or false resume availability does not enable controls", async () => {
  for (const availability of [undefined, false, "true"]) {
    assert.equal(execution.canControl({job_id: "job", status: "failed", resume_available: availability}, "resume"), false);
  }
  let finish; const calls = [];
  const client = execution.createClient(options(async (url, init) => {
    calls.push(url);
    if (init.method === "GET") return response(200, {job_id: "existing-job", status: "failed", resume_available: true, actions: ["resume"]});
    return new Promise(resolve => { finish = resolve; });
  }, {storage: savedJob()}));
  await client.resume();
  const first = client.control("resume");
  assert.equal(await client.control("resume"), false);
  finish(response(202, {job_id: "existing-job", status: "queued", resume_available: false}));
  assert.equal(await first, true);
  assert.equal(calls.filter(url => url.endsWith("/resume")).length, 1);
  assert.equal(calls.includes("/api/jobs"), false);
  client.destroy();
});

test("report and branch links open only over https and stay separate",()=>{
  const receipt={status:"published",url:"https://reports.example/reports/abc/",repository:"owner/reports",commit:"a".repeat(40)};
  const links=job=>execution.progressLines(job).filter(line=>line.href).map(line=>[line.link,line.href]);
  assert.deepEqual(links({job_id:"report-1",status:"completed_with_gaps",result:{url:"https://github.com/owner/code/tree/result",
    report_site:{status:"generated",report_id:"abc",publication_status:"published",publication:receipt}}}),
    [["Open result branch","https://github.com/owner/code/tree/result"],["Open graph report",receipt.url]]);
  for(const url of ["javascript:evil()","http://reports.example/","file:///private/site"]){
    assert.deepEqual(links({job_id:"report-1",status:"succeeded",result:{report_site:{status:"generated",publication_status:"published",publication:{...receipt,url}}}}),[]);
  }
  const pending=links({job_id:"report-1",status:"succeeded",result:{report_site:{status:"generated",publication_status:"pending",publication:{...receipt,status:"pending",url:undefined,expected_url:receipt.url}}}});
  assert.deepEqual(pending,[["Expected graph report URL (deployment pending)",receipt.url]]);
  assert.deepEqual(links({job_id:"report-1",status:"failed",result:{}}),[]);
});

test("terminal jobs poll only report deployment to completion without changing run controls",async()=>{
  const scheduled=[],calls=[];let polls=0;
  const client=execution.createClient(options(async(url,init)=>{
    calls.push(init.method);
    if(init.method==="POST")return response(202,{job_id:"report-2",status_url:"/api/jobs/report-2"});
    polls++;
    const status=polls===1?"pending":"published";
    return response(200,{job_id:"report-2",status:"completed_with_gaps",phase:"completed",resume_available:false,events:[],result:{report_site:{status:"generated",publication_status:status,publication:{status,...(status==="published"?{url:"https://reports.example/report/"}:{expected_url:"https://reports.example/report/"})}}}});
  },{schedule:fn=>{scheduled.push(fn);return scheduled.length;}}));
  assert(await client.submit(selection()));await tick();
  assert.equal(client.getState().job.status,"completed_with_gaps");
  assert.equal(client.getState().job.result.report_site.publication_status,"pending");
  assert.equal(execution.canControl(client.getState().job,"cancel"),false);
  assert.equal(execution.canControl(client.getState().job,"resume"),false);
  assert.equal(scheduled.length,1);
  await scheduled.shift()();
  assert.equal(client.getState().job.result.report_site.publication_status,"published");
  assert.equal(scheduled.length,0);
  assert.deepEqual(calls,["POST","GET","GET"]);
  client.destroy();
});

test("the phases and decisions of performance acceptance have their words, and a restore is worded for the job it happened in", () => {
  // Only a job whose owner turned performance acceptance on is ever in these phases or has these reasons.
  for (const phase of ["performance", "performance_repair"]) {
    assert.ok(Object.hasOwn(execution.phaseLabels, phase), phase);
    assert.equal(texts({status: "running", phase})[0], "Status: Running · Phase: " + execution.phaseLabels[phase]);
  }
  const repaired = (reason, result = {}) => texts({status: "completed_with_gaps", result: {...result,
    repair: {reason, completed_repairs: 0, failed_checks: [], unverified_checks: 0}}});
  assert.ok(repaired("retrying_performance").some(line => /ran slower than the owner allows; performance is repaired/.test(line)));
  assert.ok(repaired("performance_repair_limit_reached").some(line => /delivered with the gap performance_not_preserved, never as a failure/.test(line)));
  // With performance acceptance on a restore also undoes an optimization that slowed the candidate and a
  // performance repair that broke behavior; the result of such a job has its performance.
  const measured = {performance: {status: "failed"}, rewrite_progress: {behavior_acceptance: "passed", size_acceptance: "unmet",
    optimization_attempts: 1, restorations: 1, performance_acceptance: "not_preserved", performance_repair_attempts: 2, max_performance_repairs: 2}};
  const on = repaired("restoring_accepted_candidate", measured);
  assert.ok(on.includes("The last change broke what had passed; the saved behavior-accepted candidate is restored."));
  assert.ok(on.includes("Functionality first · Behavior acceptance: passed · Performance acceptance: not preserved · Token target: unmet"));
  assert.ok(on.includes("2 of 2 performance repairs · 1 optimization rounds · 1 restorations. Repair may increase code size."));
});

test("a delivery of a project that declares no performance says that, and counts no performance repair", () => {
  // The job has the option on and measures what the project itself declares, which is nothing: no acceptance is
  // named (it would read as one that was not reached), and no repair is counted against a limit nothing could use.
  const progress = {behavior_acceptance: "passed", size_acceptance: "met", optimization_attempts: 1, restorations: 0,
    performance_acceptance: "not_declared", performance_repair_attempts: 0, max_performance_repairs: 2};
  const lines = texts({status: "succeeded", result: {performance: {status: "not_declared"}, rewrite_progress: progress}});
  assert.ok(lines.includes("Functionality first · Behavior acceptance: passed · Performance: none declared · Token target: met"));
  assert.ok(lines.includes("1 optimization rounds · 0 restorations. Repair may increase code size."));
  assert.doesNotMatch(lines.join("\n"), /Performance acceptance|not declared|performance repairs|preserved|\bgap\b/);
  // A restore of such a job is the one every job without the option has: nothing of it is measured, so no
  // optimization was undone for a benchmark and no performance repair broke behavior.
  const restored = texts({status: "completed_with_gaps", result: {performance: {status: "not_declared"}, rewrite_progress: progress,
    repair: {reason: "restoring_accepted_candidate", completed_repairs: 0, failed_checks: [], unverified_checks: 0}}});
  assert.ok(restored.includes("The simplification did not help; the saved behavior-accepted candidate is restored."));
  assert.ok(!restored.includes("The last change broke what had passed; the saved behavior-accepted candidate is restored."));
  // Every other outcome reads as it did, with its repairs.
  for (const [outcome, words] of [["passed", "passed"], ["not_preserved", "not preserved"], ["not_established", "not established"]]) {
    const other = texts({status: "completed_with_gaps", result: {rewrite_progress: {...progress, performance_acceptance: outcome}}});
    assert.ok(other.includes("Functionality first · Behavior acceptance: passed · Performance acceptance: " + words + " · Token target: met"), outcome);
    assert.ok(other.includes("0 of 2 performance repairs · 1 optimization rounds · 0 restorations. Repair may increase code size."), outcome);
  }
});

test("the optimization phase has its words, and they speak of the candidate", () => {
  assert.equal(texts({status: "running", phase: "task_optimization"})[0],
    "Status: Running · Phase: Optimizing the candidate and rerunning behavior checks");
});

test("a job without performance acceptance reads the progress it always read", () => {
  const lines = texts({status: "completed_with_gaps", result: {repair: {reason: "restoring_accepted_candidate", completed_repairs: 0,
    failed_checks: [], unverified_checks: 0}, rewrite_progress: {behavior_acceptance: "passed", size_acceptance: "unmet",
    optimization_attempts: 1, restorations: 1}}});
  assert.ok(lines.includes("The simplification did not help; the saved behavior-accepted candidate is restored."));
  assert.ok(lines.includes("Functionality first · Behavior acceptance: passed · Token target: unmet"));
  assert.ok(lines.includes("1 optimization rounds · 1 restorations. Repair may increase code size."));
  assert.doesNotMatch(lines.join("\n"), /[Pp]erformance/);
});

/* The scope check at Submit. Before: the service took every selection, also one whose kept code uses a
   removed capability. A review that blocks now refuses such a selection with a code of its own, and takes
   it with a written reason beside it. */
const BLOCKED = {code: "scope_check_blocked", error: "The scope check refuses this selection: 1 kept file uses a file that only removed capabilities own (kept_uses_removed).",
  scope_check: {classes: {kept_uses_removed: {pairs: 1, sites: 2}}, blocking: ["kept_uses_removed"]}};

test("a selection the scope check refuses is kept as refused, and goes again with the written reason beside it", async () => {
  const calls = [];
  const fetch = async (url, init) => { calls.push(init);
    return JSON.parse(init.body).scope_reason ? response(202, {job_id: "job-1", status_url: "/api/jobs/job-1"}) : response(422, BLOCKED); };
  const client = execution.createClient(options(fetch, {storage: storage()}));
  assert.equal(await client.submit(selection()), false);
  const refused = client.getState();
  assert.equal(refused.error, "", "a refusal that asks for a reason is no failed submission");
  assert.equal(refused.record, null, "no job was started and nothing is replayed");
  assert.equal(refused.scope.message, BLOCKED.error);
  assert.deepEqual(refused.scope.check, BLOCKED.scope_check, "the classes and counts of the refusal are kept for the page to say");
  assert.equal(refused.scope.selection, execution.fingerprint(selection()));
  assert.equal("scope_reason" in JSON.parse(calls[0].body), false, "no reason is sent that nobody wrote");
  assert.equal(await client.submit(selection(), "  The optional part is not needed.  "), true);
  const sent = JSON.parse(calls[1].body);
  assert.equal(sent.scope_reason, "The optional part is not needed.");
  assert.deepEqual(Object.keys(sent).sort(), ["excluded", "locked", "manifest_sha256", "operation_contract_digest", "retain_percent", "schema_version", "scope_reason"]);
  assert.notEqual(calls[0].headers["Idempotency-Key"], calls[1].headers["Idempotency-Key"]);
  assert.equal(client.getState().scope, null);
  assert.equal(client.getState().record.job_id, "job-1");
  assert.equal(Object.keys(execution.selectionPayload(selection())).length, 5, "the reason is no part of a selection");
  client.destroy();
  // Any other 422 is a refusal like before.
  const other = execution.createClient(options(async () => response(422, {error: "This selection cannot start: selected_leaf_checks_missing (extra)."}), {storage: storage()}));
  assert.equal(await other.submit(selection()), false);
  assert.match(other.getState().error, /HTTP 422\. This selection cannot start/);
  assert.equal(other.getState().scope, null);
  other.destroy();
});

test("the selection page asks for the reason, sends it with the same choices, and forgets the refusal when the choices change", async () => {
  const listeners = [];
  const element = () => ({hidden: false, disabled: false, textContent: "", children: [], className: "", value: "", events: {},
    append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; },
    addEventListener(name, run) { this.events[name] = run; }});
  const doc = {createElement: element};
  const button = {...element(), ownerDocument: doc, addEventListener(name, run) { listeners.push(run); }}, panel = element();
  let chosen = selection();
  const calls = [];
  const described = [];
  const page = execution.mount({config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT}, button, panel,
    location: {protocol: "http:"}, storage: storage(), crypto, getSelection: () => chosen, pollInterval: 1,
    // The page says what holds the submission back in its own words, from the refusal's classes and counts.
    describeRefusal: check => { described.push(check); return ["1 kept file uses a file that only left-out capabilities own, in 2 places."]; },
    fetch: async (url, init) => { if (init.method === "GET") return response(200, {job_id: "job-1", status: "succeeded", events: [], result: {}});
      calls.push(JSON.parse(init.body));
      return calls.at(-1).scope_reason ? response(202, {job_id: "job-1", status_url: "/api/jobs/job-1"}) : response(422, BLOCKED); }});
  try {
    assert.equal(button.textContent, "Submit & start");
    assert.equal(panel.children.some(node => node.className === "execution-reason"), false, "nothing asks for a reason before a refusal");
    listeners[0](); await tick(); await tick();
    assert.equal(button.textContent, "Submit with this reason");
    assert.equal(button.disabled, true, "a reason that says nothing starts nothing: the button waits for one");
    const shown = panel.children.map(node => node.textContent);
    assert.equal(shown[0], "The scope check holds this selection back");
    assert.equal(shown[1], "No job was started. This selection is held back for:");
    assert.deepEqual(panel.children[2].children.map(node => node.textContent), ["1 kept file uses a file that only left-out capabilities own, in 2 places."]);
    assert.deepEqual(described[0], BLOCKED.scope_check);
    assert.equal(shown.includes(BLOCKED.error), false, "the service's sentence, with its code words, is not repeated beside the page's own");
    assert.ok(shown.includes("Changing the choices and submitting again makes the check again, for the selection that is then sent. " +
      "What no choice changes needs a corrected manifest and a new review. To start this selection as it is, say why: " +
      "the reason is kept with the job, and the job's record says that one was given."), shown.join("\n"));
    const label = panel.children.find(node => node.className === "execution-reason-label");
    const field = panel.children.find(node => node.className === "execution-reason");
    assert.deepEqual([label.textContent, label.htmlFor, field.id, field.maxLength], ["Why this selection should start as it is", "execution-reason", "execution-reason", 2000]);
    assert.ok(shown.some(text => /^At most 2,000 characters\./.test(text)));
    // Blank is no reason; a word is.
    field.value = "   "; field.events.input();
    assert.equal(button.disabled, true);
    field.value = "x"; field.events.input();
    assert.equal(button.disabled, false);
    field.value = ""; field.events.input();
    // Other choices: the refusal was said of another selection, so nothing asks for a reason any more.
    chosen = {...selection(), locked: ["extra"]};
    page.selectionChanged();
    assert.equal(button.textContent, "Submit & start");
    assert.equal(panel.hidden, true);
    // Back to the refused choices: what was typed is still there, and Submit sends it.
    chosen = selection();
    page.selectionChanged();
    const again = panel.children.find(node => node.className === "execution-reason");
    again.value = "The optional part is not needed."; again.events.input();
    page.selectionChanged();
    assert.equal(panel.children.find(node => node.className === "execution-reason").value, "The optional part is not needed.");
    assert.equal(button.disabled, false);
    listeners[0](); await tick(); await tick();
    assert.equal(calls.length, 2);
    assert.equal(calls[1].scope_reason, "The optional part is not needed.");
    assert.deepEqual([calls[1].locked, calls[1].excluded], [[], []]);
    assert.notEqual(button.textContent, "Submit with this reason");
  } finally { page.destroy(); }
});

test("a reason is written for one selection: another selection that is refused starts with an empty field", async () => {
  const listeners = [];
  const element = () => ({hidden: false, disabled: false, textContent: "", children: [], className: "", value: "", events: {},
    append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; },
    addEventListener(name, run) { this.events[name] = run; }});
  const button = {...element(), ownerDocument: {createElement: element}, addEventListener(name, run) { listeners.push(run); }}, panel = element();
  let chosen = selection();
  const page = execution.mount({config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT}, button, panel,
    location: {protocol: "http:"}, storage: storage(), crypto, getSelection: () => chosen, pollInterval: 1,
    fetch: async () => response(422, BLOCKED)});
  const field = () => panel.children.find(node => node.className === "execution-reason");
  try {
    listeners[0](); await tick(); await tick();
    field().value = "Said of the first selection."; field().events.input();
    assert.equal(button.disabled, false);
    // Other choices, refused as well: the words written for the first selection are not offered for this one.
    chosen = {...selection(), locked: ["extra"]};
    page.selectionChanged();
    listeners[0](); await tick(); await tick();
    assert.deepEqual([button.textContent, button.disabled, field().value], ["Submit with this reason", true, ""]);
  } finally { page.destroy(); }
});

test("the written reason goes with its request and is kept nowhere in the browser", async () => {
  // The service keeps the reason with the job. What the page keeps to find a job again is the job's record alone.
  const kept = new Map();
  const browser = {getItem: key => kept.get(key) || null, setItem: (key, value) => kept.set(key, value), removeItem: key => kept.delete(key)};
  const reason = "The optional part is not needed.";
  const fetch = async (url, init) => JSON.parse(init.body).scope_reason ? response(202, {job_id: "job-1", status_url: "/api/jobs/job-1"}) : response(422, BLOCKED);
  const client = execution.createClient(options(fetch, {storage: browser}));
  assert.equal(await client.submit(selection()), false);
  assert.equal(kept.size, 0, "a refusal starts no job, so nothing is kept of it");
  assert.equal(await client.submit(selection(), reason), true);
  assert.equal(kept.size, 1, "the job that started is kept, to be found again");
  assert.equal([...kept.keys(), ...kept.values()].join("\n").includes(reason), false);
  assert.equal(JSON.stringify(client.getState()).includes(reason), false, "nor does the page's state hold it once it is sent");
  client.destroy();
});

test("a page that cannot put the refusal in its own words shows the service's sentence, and a review that only reports asks for nothing", async () => {
  const element = () => ({hidden: false, disabled: false, textContent: "", children: [], className: "", value: "", events: {},
    append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; },
    addEventListener(name, run) { this.events[name] = run; }});
  const mounted = fetch => {
    const listeners = [], panel = element();
    const button = {...element(), ownerDocument: {createElement: element}, addEventListener(name, run) { listeners.push(run); }};
    const page = execution.mount({config: {mode: "api", submit_url: "/api/jobs", operation_contract_digest: CONTRACT}, button, panel,
      location: {protocol: "http:"}, storage: storage(), crypto, getSelection: selection, pollInterval: 1, fetch});
    return {page, button, panel, press: listeners[0]};
  };
  // No describeRefusal (a page without the scope check's words), or a refusal without its counts.
  for (const refusal of [BLOCKED, {code: BLOCKED.code, error: BLOCKED.error}]) {
    const {page, button, panel, press} = mounted(async () => response(422, refusal));
    try {
      press(); await tick(); await tick();
      const shown = panel.children.map(node => node.textContent);
      assert.deepEqual([button.textContent, button.disabled, shown[0]], ["Submit with this reason", true, "The scope check holds this selection back"]);
      assert.ok(shown.includes(BLOCKED.error), shown.join("\n"));
      assert.equal(panel.children.filter(node => node.className === "execution-reason").length, 1);
    } finally { page.destroy(); }
  }
  // Report-only: the service starts the job whatever the check holds, so the page never asks for a reason.
  const sent = [];
  const {page, button, panel, press} = mounted(async (url, init) => { if (init.method === "GET") return response(200, {job_id: "job-1", status: "running", events: [], result: {}});
    sent.push(JSON.parse(init.body)); return response(202, {job_id: "job-1", status_url: "/api/jobs/job-1"}); });
  try {
    press(); await tick(); await tick();
    assert.equal(sent.length, 1);
    assert.equal("scope_reason" in sent[0], false);
    assert.notEqual(button.textContent, "Submit with this reason");
    assert.equal(panel.children.some(node => ["execution-reason", "execution-reason-label", "execution-holds"].includes(node.className)), false);
    assert.equal(panel.children[0].textContent, "Execution progress");
  } finally { page.destroy(); }
});

test("a selection may name the capabilities its owner keeps as the original's, and one that names none is sent as it always was", () => {
  const plain = execution.selectionPayload(selection());
  assert.deepEqual(Object.keys(plain), ["schema_version", "manifest_sha256", "retain_percent", "locked", "excluded"]);
  assert.deepEqual(execution.selectionPayload({...selection(), carried: []}), plain, "none kept: no field");
  assert.deepEqual(execution.selectionPayload({...selection(), carried: ["b", "a"]}).carried, ["b", "a"]);
  // One selection has one fingerprint whatever the order of the names, and another when it keeps something else.
  assert.equal(execution.fingerprint({...selection(), carried: ["b", "a"]}), execution.fingerprint({...selection(), carried: ["a", "b"]}));
  assert.notEqual(execution.fingerprint({...selection(), carried: ["a"]}), execution.fingerprint(selection()));
  for (const wrong of ["a", ["a", "a"], [1], ["../x"], Array.from({length: 501}, (_, at) => "c" + at)])
    assert.throws(() => execution.selectionPayload({...selection(), carried: wrong}), /Invalid capability references/);
  assert.throws(() => execution.selectionPayload({...selection(), kept: ["a"]}), /Invalid capability selection/);
});

test("the review's agent as a page asks it: a message with its conversation, the advice, and what it advised last", async () => {
  const sent = [];
  let answers = [];
  const fetch = async (url, init) => { sent.push({url, method: init.method, body: init.body ? JSON.parse(init.body) : null}); return answers.shift(); };
  const agent = execution.createAgent({fetch}), chosen = {locked: [], excluded: ["extra"]};
  // A message: the selection as three lists, the capability in hand, and the conversation so far.
  answers = [response(200, {reply: "Kept the core.", selection: {locked: [], excluded: ["extra"], carried: ["core"]}, view: "core"}), response(200, {reply: "Nothing to change.", selection: null, view: ""})];
  assert.deepEqual(await agent.ask(" Keep the core as it is ", chosen, "core"), {reply: "Kept the core.", selection: {locked: [], excluded: ["extra"], carried: ["core"]}, view: "core", unkept: []});
  assert.deepEqual(sent[0], {url: "/api/chat", method: "POST", body: {messages: [{role: "user", text: "Keep the core as it is"}], selection: {locked: [], excluded: ["extra"], carried: []}, focused: "core"}});
  assert.deepEqual(await agent.ask("And now?", {...chosen, carried: ["core"]}), {reply: "Nothing to change.", selection: null, view: null, unkept: []});
  assert.deepEqual(sent[1].body.messages.map(item => item.role), ["user", "assistant", "user"]);
  assert.equal(agent.history().length, 4);
  // A message that got no answer is kept by nobody, and the service's words are the error's.
  answers = [response(429, {error: "The agent is still answering other messages; send this one again in a moment"})];
  await assert.rejects(agent.ask("Again", chosen), /still answering other messages/);
  assert.equal(agent.history().length, 4);
  await assert.rejects(agent.ask("  ", chosen), /Write a message first/);
  await assert.rejects(agent.ask("x".repeat(20001), chosen), /shorten your message/);
  // What the service took out of what the answer keeps as the original's (its files name code the selection drops) is
  // passed on for the page to say: the capability and what it names, and nothing that is no such entry.
  answers = [response(200, {reply: "Kept the build script.", selection: {locked: [], excluded: ["extra"], carried: []}, view: null,
    unkept: [{capability: "packaging", names: ["extra", 7]}, null, {names: ["extra"]}]})];
  assert.deepEqual((await agent.ask("Keep the build script", chosen)).unkept, [{capability: "packaging", names: ["extra"]}]);
  // The advice: asked with the selection and the language; what cannot be read as an option is left out.
  answers = [response(200, {status: "done", language: "zh-CN", options: [{title: "Core", when: "w", summary: "s", selection: {locked: [], excluded: ["extra"]}, kept: 1, of: 2}, {title: "broken"}]}),
    response(200, {status: "failed", error: "The agent did not answer (timed_out). Please try again."})];
  const advised = await agent.advice(chosen, "zh-CN");
  assert.deepEqual([advised.status, advised.options.length, advised.options[0].selection], ["done", 1, {locked: [], excluded: ["extra"], carried: []}]);
  assert.deepEqual(sent.at(-1), {url: "/api/advice", method: "POST", body: {selection: {locked: [], excluded: ["extra"], carried: []}, language: "zh-CN", again: false}});
  assert.deepEqual(await agent.advice(chosen, "en", true), {status: "failed", error: "The agent did not answer (timed_out). Please try again."});
  assert.equal(sent.at(-1).body.again, true);
  // What it advised last is read with no run; a service that cannot be asked has none.
  answers = [response(200, {status: "running"}), response(404, {error: "Route not found"})];
  assert.deepEqual(await agent.known(), {status: "running"});
  assert.deepEqual(await agent.known(), {status: "none"});
  assert.deepEqual([sent.at(-1).method, sent.at(-1).url], ["GET", "/api/advice"]);
  // Two selections are the same where their lists hold the same, in any order; kept code counts.
  assert.equal(execution.sameSelection({locked: [], excluded: ["a", "b"]}, {locked: [], excluded: ["b", "a"], carried: []}), true);
  assert.equal(execution.sameSelection({locked: [], excluded: ["a"], carried: ["c"]}, {locked: [], excluded: ["a"]}), false);
});
