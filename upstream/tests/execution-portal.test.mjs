// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import worker, {handleRequest, PORTAL_HTML, validateSelection} from '../examples/execution_portal/worker.mjs';

const ENV = {NANOLIZE_RUNNER_URL:'https://runner.example/private-prefix',NANOLIZE_RUNNER_SECRET:'server-only-secret-0123456789'};
const SELECTION = {schema_version:3,manifest_sha256:'a'.repeat(64),retain_percent:50,locked:['faster-mask-rcnn'],excluded:[]};
const CONTRACT = 'c'.repeat(64);
const LIVE_SELECTION = {...SELECTION, operation_contract_digest: CONTRACT};
const KEY = 'nanolize-request-0123456789abcdef';
const JOB = {job_id:'job-0123456789',state:'queued',phase:'queued',status_url:'/api/jobs/job-0123456789'};
const response = (body, status=200) => new Response(JSON.stringify(body),{status,headers:{'content-type':'application/json'}});
function request(path='/', options={}) {return new Request('https://portal.example'+path, options);}
function post(body=LIVE_SELECTION, headers={}) {
  if (body === SELECTION) body = LIVE_SELECTION;
  return request('/api/jobs',{method:'POST',headers:{origin:'https://portal.example','content-type':'application/json','idempotency-key':KEY,...headers},body:typeof body==='string'?body:JSON.stringify(body)});
}
function browser(href, storage=new Map(), options={}) {
  class Element {
    constructor(){this.textContent='';this.hidden=false;this.children=[];this.dataset={};this.classList={toggle(){}};}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=[...children];}
    set innerHTML(_){throw Error('External data must never use innerHTML');}
  }
  const ids=new Map([...PORTAL_HTML.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)].map(match=>{
    const element = new Element(); element.hidden = /\bhidden\b/.test(match[0]); return [match[1], element];
  }));
  const phases=['queued','preparing','baseline','refactoring','verifying','publishing'].map(phase=>{const e=new Element();e.dataset.phase=phase;return e;});
  const calls=[],timers=[],location={href};
  const context={URL,URLSearchParams,console,encodeURIComponent,decodeURIComponent,
    location,history:{replaceState(_state,_title,url){location.href=new URL(url,location.href).href;}},
    crypto:{randomUUID(){return '01234567-89ab-4cde-8f01-234567890abc';}},
    document:{getElementById(id){assert.ok(ids.has(id),id);return ids.get(id);},createElement(){return new Element();},querySelectorAll(){return phases;}},
    sessionStorage:{getItem(key){return storage.get(key)||null;},setItem(key,value){storage.set(key,value);}},
    setTimeout(fn){timers.push(fn);return timers.length;},clearTimeout(){},
    fetch:async(path,init={})=>{
      calls.push({path,init});
      if(options.fetch){const custom=await options.fetch(path,init);if(custom!==undefined)return custom;}
      if(path==='/api/health')return response({ready:options.online!==false,operation_contract_digest:options.healthContract||CONTRACT},options.online===false?503:200);
      if(path==='/api/jobs')return response(options.job||JOB,202);
      return response(options.statusJob||{...JOB,state:'agent',phase:'agent',events:[{time:'2026-10-30T12:00:00Z',phase:'agent',message:'<img src=x onerror=alert(1)>'}]});
    },
  };
  const script=PORTAL_HTML.match(/<script>([\s\S]*?)<\/script>/)[1];
  new vm.Script(script).runInNewContext(context);
  return {calls,storage,location,ids,timers,async settle(predicate){for(let i=0;i<100&&!predicate();i++)await new Promise(resolve=>setImmediate(resolve));assert.ok(predicate(),'Browser operation did not settle');}};
}

test('retention transport preserves positive targets without changing feature scope',async()=>{
  for(const retain_percent of [0.5,50,100]){
    const value={...SELECTION,retain_percent};
    assert.equal(validateSelection(value).retain_percent,retain_percent);
    let forwarded;
    const r=await handleRequest(post({...value,operation_contract_digest:CONTRACT}),ENV,async(_url,init)=>{
      forwarded=JSON.parse(init.body);return response(JOB,202);
    });
    assert.equal(r.status,202);assert.equal(forwarded.retain_percent,retain_percent);
  }
  for(const retain_percent of [0,-0.01,100.01,NaN,Infinity,-Infinity,true,'50',null]){
    assert.throws(()=>validateSelection({...SELECTION,retain_percent}));
  }
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify({...SELECTION,retain_percent:0}),
    'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const page=browser('https://portal.example/?'+params);
  await page.settle(()=>page.ids.get('status-title').textContent==='Unable to continue');
  assert.equal(page.calls.filter(call=>call.path==='/api/jobs').length,0);
  const rejected=await handleRequest(post({...LIVE_SELECTION,retain_percent:0}),ENV,
    async()=>response({error:'budget_unreachable'},422));
  assert.equal(rejected.status,400);
});

test('HTML is self-contained English and never embeds server bindings',async()=>{
  const r=await handleRequest(request('/?nanolize-selection=example&nanolize-request=example'),ENV,()=>{throw Error('no fetch');});
  assert.equal(r.status,200);const html=await r.text();
  assert.ok(html.includes('Execution workspace'));
  assert.ok(!html.includes(ENV.NANOLIZE_RUNNER_SECRET));assert.ok(!html.includes(ENV.NANOLIZE_RUNNER_URL));
  assert.ok(!/\.innerHTML\b/.test(html));assert.equal(r.headers.get('cache-control'),'no-store');
});

test('POST forwards the five-field selection plus source contract, service auth, and request key',async()=>{
  let call;
  const r=await handleRequest(post(SELECTION,{authorization:'Bearer caller-secret',cookie:'private-session=1'}),ENV,async(url,init)=>{call={url,init};return response(JOB,202);});
  assert.equal(r.status,202);assert.equal(call.url,'https://runner.example/private-prefix/api/jobs');
  assert.equal(call.init.headers.authorization,'Bearer '+ENV.NANOLIZE_RUNNER_SECRET);
  assert.equal(call.init.headers['idempotency-key'],KEY);assert.equal(call.init.headers.cookie,undefined);
  assert.ok(!JSON.stringify(call).includes('caller-secret'));assert.deepEqual(JSON.parse(call.init.body),{...validateSelection(SELECTION),operation_contract_digest:CONTRACT});
  assert.equal(call.init.redirect,'manual');
  assert.equal((await r.json()).status_url,'/api/jobs/'+JOB.job_id);
});

test('the Worker default export ignores the platform execution context argument',async()=>{
  const original=globalThis.fetch;
  globalThis.fetch=async()=>response({ready:true});
  try{assert.deepEqual(await (await worker.fetch(request('/api/health'),ENV,{waitUntil(){}})).json(),{ready:true});}
  finally{globalThis.fetch=original;}
});

test('only exact API routes and allowed methods are accepted',async()=>{
  let calls=0;const fetcher=async()=>{calls++;return response(JOB);};
  for(const [path,method,status] of [['/api/jobs','GET',405],['/api/jobs/job-1','POST',405],['/api/jobs/job-1','DELETE',405],['/api/jobs/job-1/logs','GET',404],['/api/jobs/job%2F1','GET',404],['/api/health','POST',405],['/anything','GET',404],['/','HEAD',405],['/api/health?url=https://other.example','GET',400]]){
    assert.equal((await handleRequest(request(path,{method}),ENV,fetcher)).status,status,path+' '+method);
  }
  assert.equal(calls,0);
});

test('POST requires same-origin JSON and a valid request key',async()=>{
  let calls=0;const fetcher=async()=>{calls++;return response(JOB,202);};
  for(const [headers,status] of [[{origin:'https://other.example'},403],[{origin:''},403],[{'content-type':'text/plain'},415],[{'idempotency-key':'short'},400]]){
    assert.equal((await handleRequest(post(SELECTION,headers),ENV,fetcher)).status,status);
  }
  const noOrigin=request('/api/jobs',{method:'POST',headers:{'content-type':'application/json','idempotency-key':KEY},body:JSON.stringify(SELECTION)});
  assert.equal((await handleRequest(noOrigin,ENV,fetcher)).status,403);assert.equal(calls,0);
});

test('invalid, extra-field, and wrapped selection bodies are rejected',async()=>{
  let calls=0;const fetcher=async()=>{calls++;return response(JOB,202);};
  for(const body of ['not JSON',{...SELECTION,extra:true},{selection:SELECTION},{...SELECTION,retain_percent:101},{...SELECTION,locked:['x'],excluded:['x']},{...SELECTION,locked:['../core']},{...SELECTION,manifest_sha256:'bad'},{...SELECTION,manifest_sha256:['a'.repeat(64)]}]){
    assert.equal((await handleRequest(post(body),ENV,fetcher)).status,400);
  }
  assert.equal(calls,0);
});

test('body size is bounded by actual streaming bytes and early content length',async()=>{
  let calls=0;const fetcher=async()=>{calls++;return response(JOB,202);};
  assert.equal((await handleRequest(post('x'.repeat(65537)),ENV,fetcher)).status,413);
  assert.equal((await handleRequest(post(SELECTION,{'content-length':'65537'}),ENV,fetcher)).status,413);
  const stream=new ReadableStream({start(controller){controller.enqueue(new Uint8Array(32768));controller.enqueue(new Uint8Array(32769));controller.close();}});
  const streamed=request('/api/jobs',{method:'POST',headers:{origin:'https://portal.example','content-type':'application/json','idempotency-key':KEY},body:stream,duplex:'half'});
  assert.equal((await handleRequest(streamed,ENV,fetcher)).status,413);assert.equal(calls,0);
});

test('health exposes only readiness and offline status is a real 503',async()=>{
  const online=await handleRequest(request('/api/health'),ENV,async()=>response({ready:true,secret:'hidden'}));
  assert.equal(online.status,200);assert.deepEqual(await online.json(),{ready:true});
  for(const fetcher of [async()=>response({ready:false}),async()=>response({ready:true},503),async()=>{throw Error('private URL '+ENV.NANOLIZE_RUNNER_URL);}]){
    const r=await handleRequest(request('/api/health'),ENV,fetcher);assert.equal(r.status,503);assert.deepEqual(await r.json(),{ready:false});
  }
});

test('misconfigured backend URLs fail closed without exposing configuration',async()=>{
  for(const url of ['http://runner.example','https://name:password@runner.example','https://runner.example?token=private','https://runner.example/#secret']){
    const r=await handleRequest(post(),{...ENV,NANOLIZE_RUNNER_URL:url},()=>{throw Error('must not fetch');});
    assert.equal(r.status,503);assert.ok(!(await r.text()).includes(url));
  }
});

test('backend failure and redirects never become synthetic queued jobs',async()=>{
  for(const fetcher of [async()=>response({error:ENV.NANOLIZE_RUNNER_SECRET,url:ENV.NANOLIZE_RUNNER_URL},503),async()=>{throw Error('offline '+ENV.NANOLIZE_RUNNER_SECRET);},async()=>new Response(null,{status:302,headers:{location:'https://untrusted.example'}})]){
    const r=await handleRequest(post(),ENV,fetcher);assert.equal(r.status,503);const body=await r.text();
    assert.ok(body.includes('not confirmed'));assert.ok(!body.includes('"state":"queued"'));assert.ok(!body.includes(ENV.NANOLIZE_RUNNER_SECRET));assert.ok(!body.includes(ENV.NANOLIZE_RUNNER_URL));
  }
});

test('job responses project allowed fields and redact service secrets and origins',async()=>{
  const r=await handleRequest(request('/api/jobs/'+JOB.job_id),ENV,async(url,init)=>{
    assert.equal(url,'https://runner.example/private-prefix/api/jobs/'+JOB.job_id);assert.equal(init.method,'GET');
    return response({...JOB,state:'completed_with_gaps',phase:'verification',internal_secret:'omit',status_url:ENV.NANOLIZE_RUNNER_URL+'/api/jobs/x',events:[{time:'now',phase:'verification',message:ENV.NANOLIZE_RUNNER_SECRET+' '+ENV.NANOLIZE_RUNNER_URL}],verification_summary:{passed:21,authorization:'omit',detail:'see https://runner.example/private'},branch:'results/d2-nano50'});
  });
  assert.equal(r.status,200);const body=await r.text();assert.ok(!body.includes(ENV.NANOLIZE_RUNNER_SECRET));assert.ok(!body.includes('https://runner.example'));assert.ok(!body.includes('internal_secret'));assert.ok(!body.includes('authorization'));
  const job=JSON.parse(body);assert.equal(job.state,'completed_with_gaps');assert.equal(job.branch,'results/d2-nano50');assert.equal(job.status_url,'/api/jobs/'+JOB.job_id);
});

test('unrecognized or mismatched job responses are not accepted',async()=>{
  for(const value of [{...JOB,state:'invented-success'},{...JOB,job_id:'different-job'},{job_id:JOB.job_id}]){
    assert.equal((await handleRequest(request('/api/jobs/'+JOB.job_id),ENV,async()=>response(value))).status,503);
  }
  assert.equal((await handleRequest(post(),ENV,async()=>response({state:'queued',phase:'queued'},202))).status,503);
});

test('primary runner status/phase/nested result protocol is preserved',async()=>{
  const primary={job_id:'0123456789abcdef0123456789abcdef',status:'running',phase:'refactoring',events:[],result:null};
  const running=await handleRequest(request('/api/jobs/'+primary.job_id),ENV,async()=>response(primary));
  const job=await running.json();assert.equal(running.status,200);assert.equal(job.status,'running');assert.equal(job.phase,'refactoring');
  for(const status of ['succeeded','completed_with_gaps','failed','cancelled']){
    const final={...primary,status,phase:'completed',result:{summary:'Actual candidate result',branch:'results/nano-core',budget_status:'met',verification_status:'unverified',size:{source_lines:35000}}};
    const r=await handleRequest(request('/api/jobs/'+primary.job_id),ENV,async()=>response(final));const body=await r.json();
    assert.equal(r.status,200);assert.equal(body.status,status);assert.deepEqual(body.result,final.result);assert.equal(body.branch,final.result.branch);assert.equal(body.budget_status,'met');
  }
});

test('query handoff submits once, clears the URL, and refresh only resumes polling',async()=>{
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const first=browser('https://portal.example/?'+params);
  await first.settle(()=>first.storage.has('nanolize.execution.v1')&&JSON.parse(first.storage.get('nanolize.execution.v1')).jobId===JOB.job_id);
  assert.equal(first.calls.filter(c=>c.path==='/api/jobs').length,1);assert.equal(first.location.href,'https://portal.example/');
  assert.equal(first.calls.find(c=>c.path==='/api/jobs').init.headers['Idempotency-Key'],KEY);
  const refreshed=browser(first.location.href,first.storage);
  await refreshed.settle(()=>refreshed.calls.some(c=>c.path==='/api/jobs/'+JOB.job_id));
  assert.equal(refreshed.calls.filter(c=>c.path==='/api/jobs').length,0);
  await refreshed.settle(()=>refreshed.ids.get('events').children.length===1);
  assert.equal(refreshed.ids.get('events').children[0].children[1].textContent,'<img src=x onerror=alert(1)>');
});

test('hash handoff takes precedence and both handoff locations are cleared',async()=>{
  const other={...SELECTION,retain_percent:80};
  const query=new URLSearchParams({'nanolize-selection':JSON.stringify(other),'nanolize-request':'query-request-0123456789','nanolize-contract':'d'.repeat(64)});
  const hash=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const page=browser('https://portal.example/?'+query+'#'+hash);
  await page.settle(()=>page.calls.some(c=>c.path==='/api/jobs'));
  assert.equal(JSON.parse(page.calls.find(c=>c.path==='/api/jobs').init.body).retain_percent,50);
  assert.equal(page.location.href,'https://portal.example/');
});

test('legacy fragments without a source contract cannot borrow health identity to start',async()=>{
  for(const hash of [encodeURIComponent(JSON.stringify(SELECTION)),'selection='+encodeURIComponent(JSON.stringify(SELECTION))]){
    const page=browser('https://portal.example/#'+hash);await page.settle(()=>page.ids.get('status-title').textContent==='Unable to continue');
    assert.equal(page.calls.filter(c=>c.path==='/api/jobs').length,0);
    assert.match(page.ids.get('notice').textContent,/unknown operation contract/);
    assert.equal(page.location.href,'https://portal.example/');
  }
});

test('a refreshed unconfirmed request never automatically POSTs again',async()=>{
  const storage=new Map([['nanolize.execution.v1',JSON.stringify({selection:SELECTION,operation_contract_digest:CONTRACT,requestKey:KEY,submission:'sending',jobId:null,lastJob:null})]]);
  const page=browser('https://portal.example/',storage);
  await page.settle(()=>page.ids.get('retry').hidden===false&&page.ids.get('status-title').textContent==='Submission needs confirmation');
  assert.equal(page.calls.filter(c=>c.path==='/api/jobs').length,0);
  await page.ids.get('retry').onclick();
  assert.equal(page.calls.filter(c=>c.path==='/api/jobs').length,1);
  assert.equal(page.calls.find(c=>c.path==='/api/jobs').init.headers['Idempotency-Key'],KEY);
});

test('offline UI does not POST or display a fabricated queued state',async()=>{
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const page=browser('https://portal.example/?'+params,new Map(),{online:false});
  await page.settle(()=>page.ids.get('status-title').textContent==='Runner unavailable');
  assert.equal(page.calls.filter(c=>c.path==='/api/jobs').length,0);assert.equal(page.ids.get('state').textContent,'Not confirmed');assert.equal(page.ids.get('job-id').textContent,'');
});

test('UI handles succeeded runner status and nested result without polling forever',async()=>{
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const job={job_id:'0123456789abcdef0123456789abcdef',status:'succeeded',phase:'completed',events:[],result:{summary:'Finished with original evidence',branch:'results/core',budget_status:'met',verification_status:'passed',size:{source_lines:35000}}};
  const page=browser('https://portal.example/?'+params,new Map(),{job});
  await page.settle(()=>page.ids.get('state').textContent==='Succeeded');
  assert.equal(page.ids.get('branch').textContent,'results/core');assert.equal(page.ids.get('budget').textContent,'met');assert.ok(page.ids.get('verification').textContent.includes('Finished with original evidence'));assert.equal(page.timers.length,0);
});

test('missing handoff identity fails before forwarding and stale identity remains a 409',async()=>{
  let calls=0;
  const missing=await handleRequest(post({...SELECTION}),ENV,async()=>{calls++;return response(JOB,202);});
  assert.equal(missing.status,409);
  assert.equal((await missing.json()).error,'operation_contract_mismatch');
  assert.equal(calls,0);
  const stale=await handleRequest(post(LIVE_SELECTION),ENV,async(_url,init)=>{
    calls++;assert.equal(JSON.parse(init.body).operation_contract_digest,CONTRACT);
    return response({code:'operation_contract_mismatch',operation_contract_digest:'d'.repeat(64)},409);
  });
  assert.equal(stale.status,409);
  assert.equal((await stale.json()).error,'operation_contract_mismatch');
  assert.equal(calls,1);
});

test('job controls forward only source identity to an existing job with no new-submit key',async()=>{
  for(const action of ['cancel','resume','cleanup']){
    let call;
    const r=await handleRequest(request('/api/jobs/'+JOB.job_id+'/'+action,{method:'POST',
      headers:{origin:'https://portal.example','content-type':'application/json'},
      body:JSON.stringify({operation_contract_digest:CONTRACT})}),ENV,async(url,init)=>{
      call={url,init};return response({...JOB,state:'cancelling',cleanup_pending:true,resume_available:false},202);
    });
    assert.equal(r.status,202);
    assert.equal(call.url,ENV.NANOLIZE_RUNNER_URL+'/api/jobs/'+JOB.job_id+'/'+action);
    assert.deepEqual(JSON.parse(call.init.body),{operation_contract_digest:CONTRACT});
    assert.equal(call.init.headers['idempotency-key'],undefined);
    const job=await r.json();assert.equal(job.cleanup_pending,true);assert.equal(job.resume_available,false);
  }
  for(const [body,status] of [[{},409],[{operation_contract_digest:CONTRACT,selection:SELECTION},400]]){
    const r=await handleRequest(request('/api/jobs/'+JOB.job_id+'/resume',{method:'POST',
      headers:{origin:'https://portal.example','content-type':'application/json'},body:JSON.stringify(body)}),ENV,()=>{throw Error('must not forward');});
    assert.equal(r.status,status);
  }
});

test('executor metadata is projected without backend handles and readiness identity stays explicit',async()=>{
  const r=await handleRequest(request('/api/jobs/'+JOB.job_id),ENV,async()=>response({...JOB,
    attempt:1,max_attempts:3,cleanup_pending:true,resume_available:false,
    executor:{kind:'slurm',state:'PENDING',handle:'private-handle',owner:'private-owner'}}));
  const job=await r.json();
  assert.deepEqual(job.executor,{kind:'slurm',state:'PENDING'});
  assert.equal(job.attempt,1);assert.equal(job.max_attempts,3);
  assert.equal(job.resume_available,false);assert.equal(job.cleanup_pending,true);
  const health=await handleRequest(request('/api/health'),ENV,async()=>response({ready:true,operation_contract_digest:CONTRACT,secret:'never-return'}));
  assert.deepEqual(await health.json(),{ready:true,operation_contract_digest:CONTRACT});
});

test('portal controls cancel, retry cleanup and resume one job without duplicate submissions',async()=>{
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  let cancelDone,resumeDone,cleanupAttempts=0;
  const common={job_id:JOB.job_id,status:'running',phase:'refactoring',events:[],attempt:1,max_attempts:3,executor:{kind:'slurm',state:'RUNNING'}};
  const page=browser('https://portal.example/?'+params,new Map(),{job:common,fetch:async(path,init)=>{
    if(path.endsWith('/cancel'))return new Promise(resolve=>{cancelDone=resolve;});
    if(path.endsWith('/cleanup'))return ++cleanupAttempts===1?response({message:'Shutdown is not confirmed'},503):
      response({...common,status:'cancelled',cleanup_pending:false,resume_available:true},202);
    if(path.endsWith('/resume'))return new Promise(resolve=>{resumeDone=resolve;});
  }});
  await page.settle(()=>page.ids.get('state').textContent==='Running'&&!page.ids.get('cancel-run').disabled);
  assert.equal(page.ids.get('cancel-run').hidden,false);
  assert.equal(page.ids.get('resume-run').hidden,true);
  assert.equal(page.ids.get('attempt').textContent,'1 / 3');
  assert.equal(page.ids.get('executor').textContent,'slurm · RUNNING');
  const cancelling=page.ids.get('cancel-run').onclick();
  await page.ids.get('cancel-run').onclick();
  assert.equal(page.calls.filter(c=>c.path.endsWith('/cancel')).length,1);
  cancelDone(response({...common,status:'cancelling',cleanup_pending:true,resume_available:false},202));
  await cancelling;
  assert.equal(page.ids.get('state').textContent,'Cancelling');
  assert.equal(page.ids.get('cancel-run').hidden,true);
  assert.equal(page.ids.get('cleanup-run').hidden,false);
  assert.equal(page.ids.get('resume-run').hidden,true);
  assert.equal(page.ids.get('cleanup').textContent,'Pending confirmation');
  await page.ids.get('cleanup-run').onclick();
  assert.match(page.ids.get('notice').textContent,/Shutdown is not confirmed/);
  assert.equal(page.ids.get('cleanup-run').hidden,false);
  assert.equal(page.ids.get('cleanup-run').disabled,false);
  await page.ids.get('cleanup-run').onclick();
  assert.equal(page.ids.get('state').textContent,'Cancelled');
  assert.equal(page.ids.get('resume-run').hidden,false);
  assert.equal(page.ids.get('cleanup-run').hidden,true);
  const resuming=page.ids.get('resume-run').onclick();
  await page.ids.get('resume-run').onclick();
  assert.equal(page.calls.filter(c=>c.path.endsWith('/resume')).length,1);
  resumeDone(response({...common,status:'queued',resume_available:false},202));
  await resuming;
  assert.equal(page.ids.get('state').textContent,'Queued');
  assert.equal(page.ids.get('resume-run').hidden,true);
  assert.equal(page.calls.filter(c=>c.path==='/api/jobs').length,1);
  for(const call of page.calls.filter(c=>/\/(cancel|resume|cleanup)$/.test(c.path))){
    assert.deepEqual(JSON.parse(call.init.body),{operation_contract_digest:CONTRACT});
    assert.equal(call.init.headers['Idempotency-Key'],undefined);
  }
  const stored=JSON.parse(page.storage.get('nanolize.execution.v1'));
  assert.equal(stored.jobId,JOB.job_id);assert.equal(stored.requestKey,KEY);
});

test('false or missing checkpoint availability never exposes or invokes resume',async()=>{
  for(const available of [false,undefined,'true']){
    const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
    const page=browser('https://portal.example/?'+params,new Map(),{job:{...JOB,state:'failed',resume_available:available}});
    await page.settle(()=>page.ids.get('state').textContent==='Failed');
    assert.equal(page.ids.get('resume-run').hidden,true);
    await page.ids.get('resume-run').onclick();
    assert.equal(page.calls.some(c=>c.path.endsWith('/resume')),false);
  }
});

test('health never upgrades missing or rejected source contracts, including after refresh',async()=>{
  const pending=new Map([['nanolize.execution.v1',JSON.stringify({selection:SELECTION,requestKey:KEY,submission:'new',jobId:null,lastJob:null})]]);
  const old=browser('https://portal.example/',pending,{healthContract:'d'.repeat(64)});
  await old.settle(()=>old.ids.get('status-title').textContent==='Review contract unavailable');
  assert.equal(old.calls.filter(c=>c.path==='/api/jobs').length,0);
  assert.equal(old.ids.get('retry').hidden,true);
  assert.equal(JSON.parse(pending.get('nanolize.execution.v1')).operation_contract_digest,undefined);
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const page=browser('https://portal.example/?'+params,new Map(),{healthContract:'d'.repeat(64),fetch:async(path,init)=>{
    if(path==='/api/jobs'){
      assert.equal(JSON.parse(init.body).operation_contract_digest,CONTRACT);
      return response({error:'operation_contract_mismatch',message:'Reload current review'},409);
    }
  }});
  await page.settle(()=>page.ids.get('status-title').textContent==='Submission not confirmed');
  assert.equal(page.ids.get('retry').hidden,true);
  assert.match(page.ids.get('notice').textContent,/Reload the current capability review/);
  assert.equal(JSON.parse(page.storage.get('nanolize.execution.v1')).operation_contract_digest,CONTRACT);
  const refreshed=browser('https://portal.example/',page.storage,{healthContract:'d'.repeat(64)});
  await refreshed.settle(()=>refreshed.ids.get('status-title').textContent==='Review contract unavailable');
  assert.equal(refreshed.calls.filter(c=>c.path==='/api/jobs').length,0);
});

test('a confirmed legacy job remains readable but gains no mutation rights from health',async()=>{
  const lastJob={...JOB,state:'failed',resume_available:true};
  const saved=new Map([['nanolize.execution.v1',JSON.stringify({selection:SELECTION,requestKey:KEY,submission:'confirmed',jobId:JOB.job_id,lastJob})]]);
  const page=browser('https://portal.example/',saved,{statusJob:lastJob});
  await page.settle(()=>page.calls.some(c=>c.path==='/api/jobs/'+JOB.job_id)&&page.ids.get('state').textContent==='Failed');
  assert.equal(page.ids.get('resume-run').hidden,true);
  await page.ids.get('resume-run').onclick();
  assert.equal(page.calls.some(c=>c.init.method==='POST'),false);
});

test('schema three selection preserves explicit exclusions and independent target', async () => {
  const selection = {...SELECTION, schema_version: 3, retain_percent: 25, locked: []};
  assert.deepEqual(validateSelection(selection), selection);
  let forwarded;
  const result = await handleRequest(post({...selection, operation_contract_digest: CONTRACT}), ENV,
    async (_url, init) => { forwarded = JSON.parse(init.body); return response(JOB, 202); });
  assert.equal(result.status, 202);
  assert.deepEqual(forwarded, {...selection, operation_contract_digest: CONTRACT});
  const selected = {...selection, excluded: ['extra']};
  assert.deepEqual(validateSelection(selected), selected);
});

test('rewrite selection rejects legacy formats and invalid targets before contacting a runner', async () => {
  const selection = {...SELECTION, schema_version: 3, locked: []};
  let calls = 0;
  for (const value of [
    {...selection, mode: 'unknown'}, {...selection, schema_version: 2, mode: 'rewrite'},
    {...selection, retain_percent: 0}, {...selection, schema_version: 1},
    {...selection, runner: ['unsafe']}, {...SELECTION, mode: 'rewrite'},
    {...selection, task_effort_enabled: false},
  ]) {
    assert.throws(() => validateSelection(value));
    const result = await handleRequest(post({...value, operation_contract_digest: CONTRACT}), ENV,
      async () => { calls++; return response(JOB, 202); });
    assert.equal(result.status, 400);
    const query = new URLSearchParams({'nanolize-selection': JSON.stringify(value), 'nanolize-request': KEY,
      'nanolize-contract': CONTRACT});
    const page = browser('https://portal.example/?' + query);
    await page.settle(() => page.ids.get('status-title').textContent === 'Unable to continue');
    assert.equal(page.calls.filter(c => c.path === '/api/jobs').length, 0);
  }
  assert.equal(calls, 0);
});

test('rewrite handoff, browser storage and refresh retain explicit scope', async () => {
  const selection = {...SELECTION, schema_version: 3, retain_percent: 37.5, locked: [], excluded: ['extra']};
  const params = new URLSearchParams({'nanolize-selection': JSON.stringify(selection),
    'nanolize-request': KEY, 'nanolize-contract': CONTRACT});
  const first = browser('https://portal.example/?' + params);
  await first.settle(() => first.storage.has('nanolize.execution.v1') &&
    JSON.parse(first.storage.get('nanolize.execution.v1')).jobId === JOB.job_id);
  assert.deepEqual(JSON.parse(first.calls.find(c => c.path === '/api/jobs').init.body),
    {...selection, operation_contract_digest: CONTRACT});
  assert.match(first.ids.get('workflow-label').textContent, /graph rewrite/);
  assert.match(first.ids.get('selection-count').textContent, /1 excluded/);
  assert.equal(first.ids.get('target').textContent, '37.5%');
  const refreshed = browser(first.location.href, first.storage);
  await refreshed.settle(() => refreshed.calls.some(c => c.path === '/api/jobs/' + JOB.job_id));
  assert.equal(refreshed.calls.filter(c => c.path === '/api/jobs').length, 0);
  assert.deepEqual(JSON.parse(refreshed.ids.get('selection-json').textContent).excluded, ['extra']);
});

test('a paused job passes the portal, keeps polling and offers cancel, and resume once it is available',async()=>{
  const primary={job_id:'0123456789abcdef0123456789abcdef',status:'paused',phase:'paused',resume_available:false,
    events:[{time:'2026-11-10T12:00:00Z',phase:'paused',message:'Waiting for the owner to answer the controller\'s question.'}]};
  const passed=await handleRequest(request('/api/jobs/'+primary.job_id),ENV,async()=>response(primary));
  const body=await passed.json();
  assert.equal(passed.status,200);assert.equal(body.status,'paused');assert.equal(body.resume_available,false);
  assert.equal(body.events[0].message,primary.events[0].message);
  const params=new URLSearchParams({'nanolize-selection':JSON.stringify(SELECTION),'nanolize-request':KEY,'nanolize-contract':CONTRACT});
  const waiting={job_id:JOB.job_id,status:'paused',phase:'paused',events:[],resume_available:false};
  let statusJob=waiting;
  const page=browser('https://portal.example/?'+params,new Map(),{job:waiting,fetch:async(path,init={})=>{
    if(path==='/api/jobs/'+JOB.job_id&&(!init.method||init.method==='GET'))return response(statusJob);
  }});
  await page.settle(()=>page.ids.get('state').textContent==='Paused'&&!page.ids.get('cancel-run').disabled);
  assert.equal(page.ids.get('state').dataset.tone,'amber');
  assert.equal(page.ids.get('cancel-run').hidden,false);
  assert.equal(page.ids.get('resume-run').hidden,true);
  assert.equal(page.timers.length>0,true,'a paused run is polled until its owner acts');
  statusJob={...waiting,resume_available:true};
  await page.timers.at(-1)();
  assert.equal(page.ids.get('resume-run').hidden,false);
  assert.equal(page.ids.get('cancel-run').hidden,false);
});
