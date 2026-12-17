// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * nanolize execution portal. Deploy ONLY behind the Sites owner-private boundary.
 * Authentication belongs to that boundary, not to this Worker or its browser UI.
 * Required server bindings: NANOLIZE_RUNNER_URL (HTTPS base), NANOLIZE_RUNNER_SECRET.
 */
const MAX_BODY = 64 * 1024;
const JOB_ID = /^[A-Za-z0-9_-]{1,128}$/;
const REQUEST_KEY = /^[A-Za-z0-9._:-]{16,128}$/;
const STATES = new Set([
  'queued', 'preparing', 'baseline', 'agent', 'verification',
  'completed', 'completed_with_gaps', 'failed', 'running', 'succeeded', 'cancelled', 'paused',
  'cancel_requested', 'cancelling', 'cleanup_pending',
]);
const BASE_HEADERS = {
  'cache-control': 'no-store',
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
};

function json(value, status = 200, extra = {}) {
  return new Response(JSON.stringify(value), {
    status, headers: {...BASE_HEADERS, 'content-type': 'application/json; charset=utf-8', ...extra},
  });
}

function error(code, message, status) {
  return json({error: code, message}, status);
}

function configuration(env) {
  try {
    const base = new URL(env.NANOLIZE_RUNNER_URL);
    const secret = env.NANOLIZE_RUNNER_SECRET;
    if (base.protocol !== 'https:' || base.username || base.password || base.search || base.hash ||
        typeof secret !== 'string' || !secret.trim() || secret.length > 4096 || /[\r\n]/.test(secret)) return null;
    base.pathname = base.pathname.replace(/\/+$/, '');
    return {base, secret};
  } catch { return null; }
}

async function readText(stream, limit) {
  if (!stream) return '';
  const reader = stream.getReader();
  const chunks = [];
  let size = 0;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        await reader.cancel();
        throw new RangeError('body_limit');
      }
      chunks.push(value);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return new TextDecoder('utf-8', {fatal: true}).decode(bytes);
}

export function validateSelection(value) {
  const keys = ['schema_version', 'manifest_sha256', 'retain_percent', 'locked', 'excluded'];
  if (value?.schema_version !== 3) throw new TypeError('Legacy selection: reopen the current graph review.');
  if (!value || typeof value !== 'object' || Array.isArray(value) ||
      Object.keys(value).some(key => !keys.includes(key)) ||
      keys.some(key => !Object.hasOwn(value, key))) {
    throw new TypeError('Selection must contain only the fields for its planner schema.');
  }
  if (value.schema_version !== 3 ||
      typeof value.manifest_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(value.manifest_sha256) ||
      typeof value.retain_percent !== 'number' || !Number.isFinite(value.retain_percent) ||
      value.retain_percent <= 0 || value.retain_percent > 100) {
    throw new TypeError('Selection version, manifest digest, or retention target is invalid.');
  }
  for (const name of ['locked', 'excluded']) {
    const ids = value[name];
    if (!Array.isArray(ids) || ids.length > 500 || new Set(ids).size !== ids.length ||
        ids.some(id => typeof id !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(id))) {
      throw new TypeError('Capability selections must be bounded lists of unique identifiers.');
    }
  }
  if (value.locked.some(id => value.excluded.includes(id))) {
    throw new TypeError('A capability cannot be both pinned and excluded.');
  }
  return {
    schema_version: value.schema_version,
    manifest_sha256: value.manifest_sha256,
    retain_percent: value.retain_percent,
    locked: [...value.locked].sort(), excluded: [...value.excluded].sort(),
  };
}

function contractDigest(value) {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) {
    throw new TypeError('operation_contract_mismatch');
  }
  return value;
}

function publicValue(value, config, depth = 0) {
  if (depth > 5) return null;
  if (typeof value === 'string') {
    let result = value.slice(0, 5000);
    for (const privateValue of [config.secret, config.base.href, config.base.origin]) {
      result = result.split(privateValue).join('[redacted]');
    }
    return result;
  }
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (value === null || typeof value === 'boolean') return value;
  if (Array.isArray(value)) return value.slice(0, 100).map(item => publicValue(item, config, depth + 1));
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).slice(0, 80)
      .filter(([key]) => !/(secret|authorization|access_token|runner_url|backend_url)/i.test(key))
      .map(([key, item]) => [publicValue(key, config, depth + 1), publicValue(item, config, depth + 1)]));
  }
  return null;
}

function jobResponse(value, config, expectedId) {
  const status = value?.status ?? value?.state;
  if (!value || typeof value.job_id !== 'string' || !JOB_ID.test(value.job_id) || (expectedId && value.job_id !== expectedId) || !STATES.has(status)) {
    throw new TypeError('invalid_runner_response');
  }
  const job = {
    job_id: value.job_id, status, state: status,
    phase: publicValue(typeof value.phase === 'string' ? value.phase : status, config),
    status_url: '/api/jobs/' + value.job_id,
  };
  if (Array.isArray(value.events)) {
    job.events = value.events.slice(-100).map(event => ({
      time: publicValue(event?.time ?? '', config),
      phase: publicValue(typeof event?.phase === 'string' ? event.phase : '', config),
      message: publicValue(typeof event?.message === 'string' ? event.message : '', config),
    }));
  }
  if (value.result && typeof value.result === 'object') job.result = publicValue(value.result, config);
  for (const field of ['branch', 'verification_summary', 'budget_status', 'result_url']) {
    if (Object.hasOwn(value, field)) job[field] = publicValue(value[field], config);
    else if (value.result && Object.hasOwn(value.result, field)) job[field] = publicValue(value.result[field], config);
  }
  for (const field of ['attempt', 'max_attempts']) {
    if (Number.isInteger(value[field]) && value[field] >= 0) job[field] = value[field];
  }
  for (const field of ['cleanup_pending', 'resume_available']) {
    if (typeof value[field] === 'boolean') job[field] = value[field];
  }
  if (value.executor && typeof value.executor === 'object') {
    job.executor = Object.fromEntries(['kind', 'state'].filter(key => typeof value.executor[key] === 'string')
      .map(key => [key, publicValue(value.executor[key], config)]));
  }
  if (typeof value.error === 'string') job.error = publicValue(value.error, config);
  return job;
}

async function upstream(config, path, method, body, idempotency, fetcher) {
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(), 15000);
  try {
    const url = new URL(config.base.href);
    url.pathname = config.base.pathname.replace(/\/+$/, '') + path;
    const headers = {'accept': 'application/json', 'authorization': 'Bearer ' + config.secret};
    if (body !== undefined) headers['content-type'] = 'application/json';
    if (idempotency) headers['idempotency-key'] = idempotency;
    const response = await fetcher(url.href, {
      method, headers, body, signal: controller.signal, redirect: 'manual',
    });
    const text = await readText(response.body, 512 * 1024);
    let value;
    try { value = JSON.parse(text); } catch { value = null; }
    return {status: response.status, value};
  } finally { clearTimeout(deadline); }
}

export async function handleRequest(request, env = {}, fetcher = fetch) {
  const url = new URL(request.url);
  const method = request.method;
  const path = url.pathname;
  if (path === '/') {
    if (method !== 'GET') return error('method_not_allowed', 'Use GET for this page.', 405);
    return new Response(PORTAL_HTML, {headers: {
      ...BASE_HEADERS, 'content-type': 'text/html; charset=utf-8',
      'content-security-policy': "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'",
    }});
  }
  if (url.search) return error('unsupported_query', 'This route does not accept query parameters.', 400);
  const match = /^\/api\/jobs\/([A-Za-z0-9_-]{1,128})$/.exec(path);
  const control = /^\/api\/jobs\/([A-Za-z0-9_-]{1,128})\/(cancel|resume|cleanup)$/.exec(path);
  const health = path === '/api/health';
  const create = path === '/api/jobs';
  if (!health && !create && !match && !control) return error('not_found', 'Route not found.', 404);
  if (((create || control) && method !== 'POST') || (!create && !control && method !== 'GET')) {
    return error('method_not_allowed', 'This API route does not support that method.', 405);
  }
  let body;
  let idempotency;
  if (create || control) {
    if (request.headers.get('origin') !== url.origin) {
      return error('origin_rejected', 'Submit from this private workspace.', 403);
    }
    if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json') {
      return error('json_required', 'Submit a JSON selection.', 415);
    }
    idempotency = request.headers.get('idempotency-key') || '';
    if (create && !REQUEST_KEY.test(idempotency)) return error('invalid_request_key', 'A valid idempotency key is required.', 400);
    if (Number(request.headers.get('content-length')) > MAX_BODY) {
      return error('body_too_large', 'Selections must be at most 64 KiB.', 413);
    }
    try {
      const value = JSON.parse(await readText(request.body, MAX_BODY));
      if (!value || typeof value !== 'object' || Array.isArray(value)) throw new TypeError('invalid_selection');
      const {operation_contract_digest: digest, ...selection} = value;
      if (control && Object.keys(selection).length) throw new TypeError('invalid_control');
      const clean = create ? validateSelection(selection) : {};
      body = JSON.stringify({...clean, operation_contract_digest: contractDigest(digest)});
    } catch (failure) {
      if (failure instanceof RangeError) return error('body_too_large', 'Selections must be at most 64 KiB.', 413);
      if (failure.message === 'operation_contract_mismatch') return error('operation_contract_mismatch', 'This review has no compatible operation identity. Reload it from the current service before submitting.', 409);
      return error('invalid_selection', 'The selection is invalid; return to the capability review and submit again.', 400);
    }
  }
  const config = configuration(env);
  if (!config) return health ? json({ready: false}, 503) : error('runner_unavailable', 'The execution backend is not configured. No submission was confirmed.', 503);
  try {
    const result = await upstream(config, path, method, body, idempotency, fetcher);
    if (health) return json({ready: result.status === 200 && result.value?.ready === true,
      ...(/^[a-f0-9]{64}$/.test(result.value?.operation_contract_digest) ? {operation_contract_digest: result.value.operation_contract_digest} : {})}, result.status === 200 && result.value?.ready === true ? 200 : 503);
    if (result.status === 404 && (match || control)) return error('job_not_found', 'This job could not be found.', 404);
    if ((create || control) && result.status === 409 && result.value?.code === 'operation_contract_mismatch') return error('operation_contract_mismatch', 'This page and the execution service use different contracts. Reload the current review; no operation was accepted.', 409);
    if ((create || control) && [400, 409, 422].includes(result.status)) {
      return error('selection_rejected', 'The runner rejected this selection or request key. No new submission was confirmed.', result.status);
    }
    if (((create || control) && ![200, 202].includes(result.status)) || (!create && !control && result.status !== 200)) throw new Error('runner_unavailable');
    return json(jobResponse(result.value, config, match?.[1] || control?.[1]), create || control ? result.status : 200);
  } catch {
    if (health) return json({ready: false}, 503);
    return error('runner_unavailable', create
      ? 'The execution backend is offline or unavailable. Job submission was not confirmed.'
      : 'The execution backend is offline or unavailable. Current job status could not be retrieved.', 503);
  }
}

export default {fetch(request, env) { return handleRequest(request, env); }};

export const PORTAL_HTML = String.raw`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>nanolize · Execution workspace</title>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#252136;background:#f8f7fc;font-synthesis:none;--purple:#7850d9;--border:#e9e5f2;--muted:#777085}*{box-sizing:border-box}body{margin:0}button,a{font:inherit}button{cursor:pointer}.shell{max-width:1160px;margin:auto;padding:28px 36px 48px}.topbar{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:44px}.brand{display:flex;gap:12px;align-items:center}.mark{display:grid;place-items:center;width:42px;height:42px;flex-shrink:0;border-radius:13px;background:#7850d9;color:white;font-size:15px;font-weight:750;box-shadow:0 5px 15px #7850d926}.brand strong{display:block;font-size:18px;letter-spacing:-.4px}.brand span,.private{font-size:12px;color:var(--muted)}.private{border:1px solid var(--border);border-radius:999px;padding:7px 11px;background:white}.eyebrow{font-size:11px;letter-spacing:1.7px;text-transform:uppercase;color:var(--purple);font-weight:700}h1{font-size:36px;line-height:1.15;letter-spacing:-1.2px;margin:10px 0 12px}h2{font-size:16px;letter-spacing:-.25px;margin:0}p{line-height:1.65}.intro{max-width:680px;color:var(--muted);font-size:14px;margin-bottom:27px}.grid{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:22px;align-items:start}.card{background:white;border:1px solid var(--border);border-radius:18px;padding:24px;box-shadow:0 5px 22px #20113d03}.card+.card{margin-top:20px}.card-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px}.pill{border-radius:999px;font-size:11px;font-weight:650;background:#f0ebfc;color:#6842b7;padding:6px 10px;white-space:nowrap}.pill[data-tone=amber]{background:#fff4dc;color:#926015}.pill[data-tone=red]{background:#fdf0f0;color:#b34343}.pill[data-tone=green]{background:#ecf7ef;color:#36804c}.status-title{font-size:25px;letter-spacing:-.7px;margin:12px 0 5px}.status-copy{font-size:13px;color:var(--muted);margin:0 0 22px}.phases{display:flex;gap:6px;margin:26px 0}.phase{flex:1;height:5px;border-radius:99px;background:#efedf4}.phase.observed{background:#c7b6ed}.phase.active{background:var(--purple)}.legend{display:flex;flex-wrap:wrap;gap:8px 17px;font-size:11px;color:var(--muted);margin-top:-13px}.facts{display:grid;gap:18px}.fact-label{font-size:11px;color:var(--muted);margin-bottom:5px}.fact-value{font-size:13px;font-weight:550;overflow-wrap:anywhere}.target{font-size:32px;letter-spacing:-1px;color:var(--purple)}.rule{border:0;border-top:1px solid var(--border);margin:21px 0}.timeline{list-style:none;margin:0;padding:0}.timeline li{position:relative;padding:0 0 22px 23px;border-left:1px solid #ece8f4;margin-left:4px}.timeline li:last-child{padding-bottom:0;border-left-color:transparent}.timeline li:before{content:"";position:absolute;left:-4px;top:4px;width:7px;height:7px;border-radius:50%;background:#b39adf}.event-heading{font-size:11px;color:var(--muted);margin-bottom:5px;overflow-wrap:anywhere}.event-message{font-size:13px;line-height:1.65;white-space:pre-wrap;overflow-wrap:anywhere}.empty{font-size:13px;color:var(--muted);margin:0}.notice{padding:13px 15px;border:1px solid #eddbad;background:#fffaf0;color:#886026;border-radius:11px;font-size:12px;line-height:1.6;margin-top:18px}.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px}.button{border:1px solid var(--border);background:white;border-radius:9px;padding:9px 12px;color:#5d477e;font-size:12px;font-weight:600;text-decoration:none;display:inline-flex;align-items:center;gap:6px}.button.primary{background:var(--purple);border-color:var(--purple);color:white}.button:disabled{opacity:.6;cursor:default}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11px/1.7 ui-monospace,SFMono-Regular,monospace;background:#f8f7fc;border-radius:10px;padding:13px;margin:12px 0 0}summary{font-size:12px;color:#736580;cursor:pointer}.small{font-size:11px;color:var(--muted);line-height:1.6}.footer{margin-top:24px;color:#9b94a6;font-size:11px}a:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid #c6b3ef;outline-offset:3px}[hidden]{display:none!important}@media(max-width:760px){.shell{padding:22px 18px 35px}.topbar{margin-bottom:31px;flex-wrap:wrap}.grid{grid-template-columns:minmax(0,1fr)}h1{font-size:30px}.card{padding:20px}.private{font-size:10px}.side{display:grid;grid-template-columns:minmax(0,1fr)}.legend{font-size:10px}.brand span{font-size:11px}}
</style></head><body><main class="shell">
<header class="topbar"><div class="brand"><div class="mark" aria-hidden="true">N</div><div><strong>nanolize</strong><span id="workflow-label">Execution workspace · Capability execution</span></div></div><div class="private">Private workspace</div></header>
<div class="eyebrow">From selection to evidence</div><h1 id="run-heading">Your selected core, in progress.</h1><p class="intro">Follow the actual execution phases, then review the result branch and verification evidence. A completed run can still have coverage gaps.</p>
<div class="grid"><section><div class="card" aria-live="polite"><div class="card-head"><h2>Run status</h2><span id="state" class="pill">Not submitted</span></div><div id="status-title" class="status-title">Connecting to the runner</div><p id="status-copy" class="status-copy">Checking availability before confirming a run.</p><div class="phases" aria-hidden="true"><div class="phase" data-phase="queued"></div><div class="phase" data-phase="preparing"></div><div class="phase" data-phase="baseline"></div><div class="phase" data-phase="refactoring"></div><div class="phase" data-phase="verifying"></div><div class="phase" data-phase="publishing"></div></div><div class="legend"><span>Queued</span><span>Preparing</span><span>Baseline</span><span>Agent</span><span>Verification</span><span>Publishing</span></div><div id="notice" class="notice" hidden></div><div class="actions"><button id="retry" class="button" hidden>Retry connection</button><button id="cancel-run" class="button" hidden>Cancel run</button><button id="resume-run" class="button" hidden>Resume checkpoint</button><button id="cleanup-run" class="button" hidden>Retry cleanup</button><a id="result-link" class="button primary" target="_blank" rel="noopener noreferrer" hidden>Open result</a></div></div><div class="card"><div class="card-head"><h2>Recent phase events</h2><span id="event-count" class="small">No events yet</span></div><p id="events-empty" class="empty">Phase events will appear when reported by the runner.</p><ol id="events" class="timeline"></ol></div></section>
<aside class="side"><div class="card"><div class="card-head"><h2>Selection</h2><span id="connection" class="pill">Checking</span></div><div class="fact-label">Requested source target</div><div id="target" class="target">—</div><hr class="rule"><div class="facts"><div><div class="fact-label">Pinned / excluded capabilities</div><div id="selection-count" class="fact-value">—</div></div><div><div class="fact-label">Manifest</div><div id="manifest" class="fact-value">—</div></div><div><div class="fact-label">Job ID</div><div id="job-id" class="fact-value">Not assigned</div></div><div><div class="fact-label">Result branch</div><div id="branch" class="fact-value">Not reported</div></div><div><div class="fact-label">Source budget</div><div id="budget" class="fact-value">Not verified</div></div><div><div class="fact-label">Attempt</div><div id="attempt" class="fact-value">Not reported</div></div><div><div class="fact-label">Executor</div><div id="executor" class="fact-value">Not reported</div></div><div><div class="fact-label">Resource cleanup</div><div id="cleanup" class="fact-value">Not reported</div></div></div><hr class="rule"><details><summary>View submitted selection</summary><pre id="selection-json">No selection loaded.</pre></details></div><div id="verification-card" class="card" hidden><h2>Result &amp; verification</h2><pre id="verification"></pre><p class="small">Selected checks provide evidence for exercised behavior, not proof of full upstream equivalence.</p></div></aside></div><footer class="footer">nanolize · Selection, execution, and verification remain separate evidence.</footer></main>
<script>
(function () {
  'use strict';
  var KEY = 'nanolize.execution.v1', record = null, busy = false, timer = null;
  var $ = function (id) { return document.getElementById(id); };
  var names = {queued:'Queued',preparing:'Preparing workspace',baseline:'Capturing original baseline',agent:'Agent working',verification:'Verifying candidate',completed:'Completed',completed_with_gaps:'Completed with gaps',failed:'Failed',running:'Running',succeeded:'Succeeded',cancelled:'Cancelled',paused:'Paused',cancel_requested:'Cancellation requested',cancelling:'Cancelling',cleanup_pending:'Cleanup pending'};
  function stateOf(job) { return job && (job.status || job.state); }
  function terminal(state) { return ['completed','completed_with_gaps','failed','succeeded','cancelled'].includes(state); }
  function hasContract() { return record && /^[a-f0-9]{64}$/.test(record.operation_contract_digest) && !record.contractRejected; }
  function pendingCleanup(job) { return job && (job.cleanup_pending === true || stateOf(job) === 'cleanup_pending'); }
  function notice(message) { $('notice').textContent = message || ''; $('notice').hidden = !message; }
  function normalize(value) {
    var keys = ['schema_version','manifest_sha256','retain_percent','locked','excluded'];
    if (value && value.schema_version !== 3) throw Error('Legacy selection: reopen the current graph review.');
    if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).some(function(k){return !keys.includes(k);}) || keys.some(function(k){return !Object.prototype.hasOwnProperty.call(value,k);}) || value.schema_version !== 3 || typeof value.manifest_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(value.manifest_sha256) || typeof value.retain_percent !== 'number' || !Number.isFinite(value.retain_percent) || value.retain_percent <= 0 || value.retain_percent > 100) throw Error('The review selection is invalid. Return to the capability review and submit again.');
    ['locked','excluded'].forEach(function(k){if(!Array.isArray(value[k]) || value[k].length>500 || new Set(value[k]).size!==value[k].length || value[k].some(function(id){return typeof id!=='string' || !/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(id);}))throw Error('The capability selection is invalid.');});
    if(value.locked.some(function(id){return value.excluded.includes(id);}))throw Error('A capability cannot be both pinned and excluded.');
    return {schema_version:value.schema_version,manifest_sha256:value.manifest_sha256,retain_percent:value.retain_percent,locked:value.locked.slice().sort(),excluded:value.excluded.slice().sort()};
  }
  function checkedJob(job, expectedId) {
    if (!job || typeof job.job_id !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(job.job_id) ||
        (expectedId && job.job_id !== expectedId) || !Object.prototype.hasOwnProperty.call(names,stateOf(job))) throw Error('The execution backend returned an invalid job identity or state.');
    return job;
  }
  function canAction(action, job) {
    if (!record || !record.jobId || !hasContract() || !job) return false;
    if (action === 'cleanup') return pendingCleanup(job);
    if (action === 'resume') return ['failed','cancelled','paused'].includes(stateOf(job)) && job.resume_available === true && !pendingCleanup(job);
    return action === 'cancel' && !terminal(stateOf(job)) && !['cancel_requested','cancelling','cleanup_pending'].includes(stateOf(job)) && job.phase !== 'publishing';
  }
  function controls(job) {
    ['cancel','resume','cleanup'].forEach(function(action) {
      var button = $(action + '-run');
      button.hidden = !canAction(action,job); button.disabled = busy;
    });
    $('retry').disabled = busy;
  }
  function setBusy(value) { busy = value; controls(record && record.lastJob); }
  function save() { sessionStorage.setItem(KEY, JSON.stringify(record)); }
  function selection() {
    $('workflow-label').textContent='Selected graph rewrite';
    $('run-heading').textContent='Rewriting your selected graph.';
    $('target').textContent=record.selection.retain_percent+'%';
    $('selection-count').textContent=record.selection.locked.length+' pinned · '+record.selection.excluded.length+' excluded';
    $('manifest').textContent=record.selection.manifest_sha256.slice(0,16)+'…';
    $('selection-json').textContent=JSON.stringify(record.selection,null,2);
  }
  function safeLink(value) { try { var url=new URL(value);return url.protocol==='https:'&&!url.username&&!url.password?url.href:null; }catch(_){return null;} }
  function render(job) {
    var state=stateOf(job),phaseAliases={agent:'refactoring',verification:'verifying'},phase=phaseAliases[job.phase]||job.phase;
    $('state').textContent=names[state]||state;
    $('state').dataset.tone=state==='failed'?'red':['completed_with_gaps','cancelled','cancelling','cleanup_pending','paused'].includes(state)?'amber':['completed','succeeded'].includes(state)?'green':'';
    $('status-title').textContent=names[state]||state;
    $('status-copy').textContent=pendingCleanup(job)?'Resource shutdown is not confirmed. Retry cleanup to check and release this run’s owned resources.':terminal(state)?'Review the branch and evidence below; completion alone does not establish full compatibility.':'Current phase: '+job.phase;
    $('job-id').textContent=job.job_id;
    var branch=job.branch||(job.result&&job.result.branch);
    $('branch').textContent=typeof branch==='string'?branch:branch&&typeof branch.name==='string'?branch.name:'Not reported';
    $('budget').textContent=(job.budget_status||(job.result&&job.result.budget_status))?String(job.budget_status||job.result.budget_status):'Not verified';
    $('attempt').textContent=Number.isInteger(job.attempt)&&job.attempt>=0?String(job.attempt)+(Number.isInteger(job.max_attempts)&&job.max_attempts>0?' / '+job.max_attempts:''):'Not reported';
    $('executor').textContent=job.executor&&typeof job.executor.kind==='string'?job.executor.kind+(typeof job.executor.state==='string'?' · '+job.executor.state:''):'Not reported';
    $('cleanup').textContent=pendingCleanup(job)?'Pending confirmation':job.cleanup_pending===false?'No cleanup pending':'Not reported';
    var events=Array.isArray(job.events)?job.events:[];
    $('events').replaceChildren();$('events-empty').hidden=events.length>0;$('event-count').textContent=events.length?events.length+' reported':'No events yet';
    events.forEach(function(event){var li=document.createElement('li'),heading=document.createElement('div'),message=document.createElement('div');heading.className='event-heading';message.className='event-message';heading.textContent=[event.time,event.phase].filter(Boolean).join(' · ');message.textContent=event.message||'';li.append(heading,message);$('events').append(li);});
    document.querySelectorAll('[data-phase]').forEach(function(node){node.classList.toggle('active',node.dataset.phase===state||node.dataset.phase===phase);node.classList.toggle('observed',events.some(function(e){return (phaseAliases[e.phase]||e.phase)===node.dataset.phase;}));});
    var summary=job.verification_summary||job.result;
    $('verification-card').hidden=!summary;$('verification').textContent=summary?JSON.stringify(summary,null,2):'';
    var link=safeLink(job.result_url||(job.result&&(job.result.url||job.result.result_url)));
    $('result-link').hidden=!link;if(link)$('result-link').href=link;
    controls(job);
  }
  async function api(path, options) {
    var response=await fetch(path,Object.assign({credentials:'same-origin',cache:'no-store',mode:'same-origin',redirect:'error'},options||{})),body;
    try{body=await response.json();}catch(_){throw Error('The execution backend returned an unreadable response.');}
    if(!response.ok){
      if(body.error==='operation_contract_mismatch'||body.code==='operation_contract_mismatch'){
        if(record){record.contractRejected=true;save();}
        throw Error('Operation contract changed or is unknown. Reload the current capability review; no operation was accepted.');
      }
      throw Error(body.message||'The execution backend is offline or unavailable.');
    }
    return body;
  }
  async function health() {
    try {
      var response=await fetch('/api/health',{credentials:'same-origin',cache:'no-store',mode:'same-origin',redirect:'error'}),body=await response.json();
      if(!response.ok||body.ready!==true)throw Error('offline');
      // Readiness cannot supply or replace the contract identity from the source review.
      $('connection').textContent='Runner online';$('connection').dataset.tone='green';return true;
    } catch(_){$('connection').textContent='Runner offline';$('connection').dataset.tone='amber';return false;}
  }
  function later() { if(timer)clearTimeout(timer);timer=setTimeout(poll,2500); }
  async function poll() {
    if(!record||!record.jobId||busy)return;setBusy(true);
    try {
      var job=checkedJob(await api('/api/jobs/'+encodeURIComponent(record.jobId)),record.jobId);
      record.lastJob=job;record.submission='confirmed';save();render(job);notice(job.error||'');
      $('connection').textContent='Runner online';$('connection').dataset.tone='green';$('retry').hidden=true;
      if(!terminal(stateOf(job)))later();
    } catch(failure){notice(failure.message+' Last confirmed results may be out of date.');$('connection').textContent='Connection unavailable';$('connection').dataset.tone='amber';$('retry').hidden=false;$('retry').textContent='Retry connection';later();}
    finally{setBusy(false);}
  }
  async function submit() {
    if(busy||!record||record.jobId)return;
    if(!hasContract()){notice('This review has an unknown or rejected operation contract. Reload the current capability review before submitting.');$('retry').hidden=true;return;}
    setBusy(true);record.submission='sending';save();$('retry').hidden=true;
    $('status-title').textContent='Confirming submission';$('status-copy').textContent='A run is not queued until the runner confirms it.';notice('');
    try {
      var job=checkedJob(await api('/api/jobs',{method:'POST',headers:{'content-type':'application/json','Idempotency-Key':record.requestKey},body:JSON.stringify(Object.assign({},record.selection,{operation_contract_digest:record.operation_contract_digest}))}));
      record.jobId=job.job_id;record.submission='confirmed';record.lastJob=job;save();render(job);
      if(!terminal(stateOf(job)))later();
    } catch(failure){record.submission='unconfirmed';save();$('state').textContent='Not confirmed';$('state').dataset.tone='amber';$('status-title').textContent='Submission not confirmed';$('status-copy').textContent='No queued state has been confirmed for this request.';notice(failure.message+(hasContract()?' Retry uses the same request key.':''));$('retry').hidden=!hasContract();$('retry').textContent='Retry submission';}
    finally{setBusy(false);}
  }
  async function control(action) {
    if(busy||!canAction(action,record&&record.lastJob))return;
    if(timer)clearTimeout(timer);setBusy(true);notice('');
    try {
      var job=checkedJob(await api('/api/jobs/'+encodeURIComponent(record.jobId)+'/'+action,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({operation_contract_digest:record.operation_contract_digest})}),record.jobId);
      record.lastJob=job;save();render(job);notice(job.error||'');$('retry').hidden=true;
      if(!terminal(stateOf(job)))later();
    } catch(failure){notice(failure.message+' The control request was not confirmed. Reading status does not submit a new run.');}
    finally{setBusy(false);}
  }
  function incoming() {
    var url=new URL(location.href),hash=url.hash.slice(1),params=new URLSearchParams(hash),raw=params.get('nanolize-selection'),key=params.get('nanolize-request'),digest=params.get('nanolize-contract');
    if(!raw){raw=url.searchParams.get('nanolize-selection');key=url.searchParams.get('nanolize-request');digest=url.searchParams.get('nanolize-contract');}
    if(!raw&&hash){if(hash.startsWith('selection='))raw=new URLSearchParams(hash).get('selection');else if(hash.startsWith('%7B')||hash.startsWith('%7b')||hash.startsWith('{'))raw=decodeURIComponent(hash);}
    url.searchParams.delete('nanolize-selection');url.searchParams.delete('nanolize-request');url.searchParams.delete('nanolize-contract');url.hash='';history.replaceState(null,'',url.pathname+url.search);
    if(!raw)return null;
    if(!/^[a-f0-9]{64}$/.test(digest))throw Error('This handoff has an unknown operation contract. Reopen the current capability review and use Submit; the health endpoint cannot upgrade an older page.');
    var value;try{value=JSON.parse(raw);}catch(_){value=JSON.parse(decodeURIComponent(raw));}
    if(key&&!/^[A-Za-z0-9._:-]{16,128}$/.test(key))throw Error('The submission request key is invalid.');
    return {selection:normalize(value),requestKey:key,operation_contract_digest:digest};
  }
  async function boot() {
    try {
      var received=incoming(),stored=sessionStorage.getItem(KEY);
      if(stored){try{record=JSON.parse(stored);record.selection=normalize(record.selection);if(!/^[A-Za-z0-9._:-]{16,128}$/.test(record.requestKey))record=null;if(record&&record.jobId&&!/^[A-Za-z0-9_-]{1,128}$/.test(record.jobId))record=null;}catch(_){record=null;}}
      if(received&&(!record||JSON.stringify(received.selection)!==JSON.stringify(record.selection)||(received.requestKey&&received.requestKey!==record.requestKey)||received.operation_contract_digest!==record.operation_contract_digest)){
        record={selection:received.selection,operation_contract_digest:received.operation_contract_digest,requestKey:received.requestKey||crypto.randomUUID(),submission:'new',jobId:null,lastJob:null};save();
      }
      if(!record){$('status-title').textContent='No selection received';$('status-copy').textContent='Open this workspace using Submit on the capability review page.';await health();return;}
      save();selection();if(record.lastJob)render(checkedJob(record.lastJob,record.jobId));var online=await health();
      if(record.jobId){if(online)await poll();else{notice('The runner is offline. These are the last confirmed results.');$('retry').hidden=false;later();}return;}
      if(!hasContract()){$('status-title').textContent='Review contract unavailable';$('status-copy').textContent='Reopen the current capability review before starting a run.';notice('An older saved selection cannot borrow the health endpoint’s current contract identity.');$('retry').hidden=true;return;}
      if(record.submission==='new'&&online){await submit();return;}
      $('state').textContent='Not confirmed';$('state').dataset.tone='amber';$('status-title').textContent=online?'Submission needs confirmation':'Runner unavailable';$('status-copy').textContent='Refresh does not resubmit this request.';notice(online?'A previous submission has no confirmed job ID. Retry with the same request key to recover safely.':'The execution backend is offline. No new queued state has been confirmed.');$('retry').hidden=false;$('retry').textContent='Retry submission';
    } catch(failure){$('status-title').textContent='Unable to continue';$('status-copy').textContent='Review the message below before retrying.';notice(failure.message||'Session storage is required to preserve submission identity.');}
  }
  $('retry').onclick=async function(){if(busy)return;if(record&&record.jobId)await poll();else if(await health())await submit();else notice('The execution backend remains offline. Submission was not confirmed.');};
  ['cancel','resume','cleanup'].forEach(function(action){$(action+'-run').onclick=function(){return control(action);};});
  boot();
})();
</script></body></html>`;
