// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// Gestures are exercised against rendered HTML in Chromium. The local Submit
// endpoint is a fixed transport fixture and never invokes a coding agent.
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), http = require("node:http");
const {spawnSync} = require("node:child_process"), {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");
const ROOT = path.resolve(__dirname,"..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

function fixture(groupCount=4) {
  const capabilities = [{id:"app",label:"Gesture review",parent:null,required:true,files:[],depth:0}], inventory = {};
  for (let group=0; group<groupCount; group++) {
    capabilities.push({id:`g${group}`,label:`Workflow ${group}`,parent:"app",files:[],depth:1});
    for (let child=0; child<3; child++) {
      const id=`g${group}m${child}`, file=id+".py";
      inventory[file]={lines:10};
      capabilities.push({id,label:`Operation ${group}-${child}`,description:`Public behavior ${group}-${child}`,
        parent:`g${group}`,depth:2,files:[file],required:group===0&&child===0,
        depends_on:group===3&&child===1?["g2m1"]:[],
        features:[{id:"input",label:`Read ${group}-${child}`},{id:"output",label:`Return ${group}-${child}`} ]});
    }
  }
  for (const node of capabilities) Object.assign(node,{required:Boolean(node.required),paths:[...node.files],
    depends_on:node.depends_on||[],evidence:[],own_lines:node.files.length*10});
  const understanding={schema_version:2,provider:"codegraph",review_status:"owner_reviewed",behavior_verified:false,
    source:{git_head:"b".repeat(40),content_sha256:"c".repeat(64)},graph_sha256:"d".repeat(64),
    tool:{version:"1.6.4",extraction_version:"29"},ownership_sha256:"e".repeat(64),
    nodes:[],relations:[{source:"g1m0",target:"g2m0",kind:"related",evidence:"extracted",counts:{imports:1,calls:2},from_init:0,modules:0}],
    coverage:{source_files:groupCount*3,mapped_source_files:groupCount*3,unmapped_source_files:0,unindexed_source_files:0},diagnostics:[]};
  const checks=[{name:"Frozen behavior",argv:["python","-c","print('fixture')"],capabilities:["g0m0"],compare:"output",role:"original",timeout:30}];
  const manifest={schema_version:1,name:"Gesture review",goal:"Review the complete scope through a continuous map.",capabilities,checks,understanding};
  const base={schema_version:1,operation:"capability_plan",mode:"rewrite",scope_policy:"explicit",name:manifest.name,goal:manifest.goal,
    capabilities,inventory,manifest,understanding,manifest_sha256:"a".repeat(64),git_head:"b".repeat(40),retain_percent:50,
    locked:[],excluded:[],protected_files:[],complete:true,warnings:[],limitations:[],baseline:{source_files:groupCount*3,source_lines:groupCount*30}};
  return {...base,...planner.planCapabilities(base)};
}

function reportFor(plan) {
  const failed="g0m0",total=plan.baseline.source_lines;
  return {schema_version:1,operation:"nanolize_report",report_id:"e".repeat(64),
    binding:{original_git_head:"b".repeat(40),candidate_git_head:"f".repeat(40)},
    summary:{before:total,after:total/2,reduction_percent:50,status_counts:{failed:1,unknown:plan.capabilities.length-1},
      evidence_counts:{failed:1,direct_passed:0,direct_partial:0,related_passed:0,related_only:0,unverified:plan.capabilities.length-1,retired:0}},
    nodes:plan.capabilities.map(node=>({id:node.id,name:node.label,parent:node.parent,
      loc:{before:node.id==="app"?total:node.files.length?10:30,after:node.id==="app"?total/2:node.files.length?5:15,reduction_percent:50,mapping_status:"mapped",before_files:[],after_files:[]},
      validation:{status:node.id===failed?"failed":"unknown",executed:node.id===failed,independently_tested:node.id===failed,
        checks:node.id===failed?[{name:"Direct local regression",status:"regressed",baseline_status:"passed",candidate_status:"failed",scope:"retained",role:"original",target_capabilities:[failed]}]:[],blockers:[],
        // As report_site sets it on every node (report_attribution.evidence_summary).
        evidence:{category:node.id===failed?"failed":"unverified",direct:{total:node.id===failed?1:0,passed:0,failed:node.id===failed?1:0,inconclusive:0},
          related:{total:0,passed:0,failed:0,inconclusive:0},coverage:node.id===failed?"limited":"not_established",count_unit:"check_records"}}})),
    methodology:["Synthetic read-only report; one direct local failure."],installation:{status:"not_run",checks_passed:0,checks_total:0}};
}

async function setup(t,groupCount=4) {
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),"nanolize-semantic-zoom-")),plan=fixture(groupCount),contract="9".repeat(64),posted=[];
  const script="import json,sys\nfrom pathlib import Path\nfrom nanolize.viewer import write_capability_view\nfrom nanolize.public_view import render_public_preview\nx=json.load(sys.stdin);root=Path(sys.argv[1])\nwrite_capability_view(x['plan'],root/'index.html',execution={'mode':'api','submit_url':'/api/jobs','operation_contract_digest':sys.argv[2]})\n(root/'public.html').write_bytes(render_public_preview(root/'index.html','2030-01-02T03:04:05Z'))\nwrite_capability_view(x['plan'],root/'report.html',report=x['report'])";
  const rendered=spawnSync(process.env.NANOLIZE_BROWSER_PYTHON||path.join(ROOT,".venv/bin/python"),
    ["-c",script,directory,contract],{cwd:ROOT,env:{...process.env,PYTHONPATH:path.join(ROOT,"src")},input:JSON.stringify({plan,report:reportFor(plan)}),encoding:"utf8",timeout:30000});
  assert.equal(rendered.status,0,rendered.stderr);
  const job={job_id:"7".repeat(32),status:"completed_with_gaps",phase:"done",events:[],status_url:"/api/jobs/"+"7".repeat(32),
    result:{summary:"Gesture transport fixture",verification_status:"checks_passed",budget_status:"met"}};
  const server=http.createServer((request,response)=>{
    if (["/","/public.html","/report.html"].includes(request.url)) {response.setHeader("Content-Type","text/html");response.end(fs.readFileSync(path.join(directory,request.url==="/"?"index.html":request.url.slice(1))));return;}
    response.setHeader("Content-Type","application/json");
    if (request.url==="/api/health") {response.end(JSON.stringify({ready:true,operation_contract_digest:contract}));return;}
    if (request.url==="/api/jobs"&&request.method==="POST") {let raw="";request.on("data",chunk=>raw+=chunk);request.on("end",()=>{posted.push(JSON.parse(raw));response.statusCode=202;response.end(JSON.stringify(job));});return;}
    if (request.url===job.status_url) {response.end(JSON.stringify(job));return;}
    response.statusCode=404;response.end("{}");
  });
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const {chromium}=require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser=await chromium.launch({headless:true,executablePath:process.env.NANOLIZE_CHROMIUM_PATH,args:["--no-sandbox"]});
  t.after(async()=>{await browser.close();await new Promise(resolve=>server.close(resolve));});
  t.diagnostic("Click tree browser evidence: "+directory);
  return {directory,plan,contract,posted,browser,url:"http://127.0.0.1:"+server.address().port};
}

async function selection(page,directory,name) {
  const waiting=page.waitForEvent("download");await page.locator("#export-button").click();
  const download=await waiting,target=path.join(directory,name+".json");await download.saveAs(target);
  return JSON.parse(fs.readFileSync(target));
}
async function settled(page) {
  await page.waitForFunction(()=>!NanolizeCapabilityView.camera().transitioning);
  // A deliberate later gesture starts only after the input burst has ended.
  await page.waitForTimeout(200);
  // Continuous zoom eases independently of a semantic level transition.
  // Wait for its actual final camera before testing an unrelated pan gesture.
  await page.evaluate(()=>{delete window.__semanticCameraSample;delete window.__semanticStableFrames;});
  await page.waitForFunction(()=>{
    const now=NanolizeCapabilityView.camera(),previous=window.__semanticCameraSample;
    const same=previous&&["x","y","zoom"].every(key=>Math.abs(now[key]-previous[key])<1e-7);
    window.__semanticCameraSample=now;window.__semanticStableFrames=same?(window.__semanticStableFrames||0)+1:0;
    return !now.transitioning&&window.__semanticStableFrames>=3;
  },null,{polling:"raf",timeout:3000});
}
async function focus(page) {return page.evaluate(()=>NanolizeCapabilityView.navigation().focusId);}
async function nodePoint(page,id,fx=.5,fy=.5) {
  const card=page.locator(`.node-row[data-capability-id="${id}"]`);await card.scrollIntoViewIfNeeded();
  const box=await card.boundingBox();assert(box,"Missing visible card "+id);
  return {x:box.x+box.width*fx,y:box.y+box.height*fy,box};
}
async function wheel(page,point,delta,steps=1,{ctrl=false,delay=24}={}) {
  await page.mouse.move(point.x,point.y);
  if (ctrl) await page.keyboard.down("Control");
  try {for (let i=0;i<steps;i++){await page.mouse.wheel(0,delta);if(delay)await page.waitForTimeout(delay);}}
  finally {if(ctrl)await page.keyboard.up("Control");}
}
async function navigation(page) {return page.evaluate(()=>NanolizeCapabilityView.navigation());}
async function expand(page,id) {await page.locator(`[data-expand-node="${id}"]`).click();await settled(page);}

for (const reducedMotion of ['no-preference','reduce']) {
  test(`click expansion persists while camera gestures leave the tree unchanged (${reducedMotion})`,{skip:!enabled,timeout:90000},async t=>{
    const state=await setup(t),page=await state.browser.newPage({viewport:{width:1512,height:1100},acceptDownloads:true,reducedMotion});
    const errors=[];page.on('pageerror',error=>errors.push(error.message));
    await page.goto(state.url);
    const before=await selection(page,state.directory,'initial');
    assert.equal((await navigation(page)).visibleIds.length,5);
    await expand(page,'g0');await expand(page,'g0m1');await expand(page,'g1');
    assert((await navigation(page)).visibleIds.includes('g0m1'));
    assert((await navigation(page)).visibleIds.includes('g1m2'));
    assert.equal(await page.locator('.function-node').count(),2);
    await page.locator('.node-row[data-capability-id="g1m2"] .node-check').uncheck();
    await expand(page,'g1');await expand(page,'g1');
    assert.equal(await page.locator('.node-row[data-capability-id="g1m2"] .node-check').isChecked(),false);
    const choices=await selection(page,state.directory,'choices'),open=await navigation(page);
    const point=await nodePoint(page,'g0m1',.6,.4);
    const old=await page.evaluate(()=>NanolizeCapabilityView.camera());
    await wheel(page,point,-40);await settled(page);
    const scaled=await page.locator('.node-row[data-capability-id="g0m1"]').boundingBox();
    assert((await page.evaluate(()=>NanolizeCapabilityView.camera().zoom))>old.zoom);
    assert(Math.abs((point.x-scaled.x)/scaled.width-.6)<.03,'Wheel preserves cursor anchor');
    await wheel(page,point,-120,10,{delay:8});await settled(page);
    assert.deepEqual(await navigation(page),open,'Large wheel bursts must never open or collapse nodes');
    await page.locator('#fit-tree').click();await settled(page);
    const pinchPoint=await nodePoint(page,'g1');
    await wheel(page,pinchPoint,-70,3,{ctrl:true});await settled(page);
    assert.deepEqual(await navigation(page),open,'Trackpad pinch must only change the camera');
    await page.locator('#capability-tree').focus();await page.keyboard.press('-');await settled(page);
    assert.deepEqual(await navigation(page),open);
    await page.locator('#tree-search').fill('Return 3-2');
    assert((await navigation(page)).visibleIds.includes('g3m2'));
    assert((await navigation(page)).visibleIds.includes('g0m1'));
    await page.locator('#tree-search').fill('');
    assert.deepEqual(await navigation(page),open,'Clearing search restores exactly the open tree');
    await page.locator('#tree-search').fill('Operation 3-2');
    await expand(page,'g3m2');
    assert.equal(await page.locator('#tree-search').inputValue(),'');
    assert((await navigation(page)).expandedIds.includes('g3'));
    assert((await navigation(page)).visibleIds.includes('g0m1'),'Opening a search result keeps neighbouring context');
    await page.locator('[data-expand-node="g1"]').focus();await page.keyboard.press('Enter');
    assert(!(await navigation(page)).visibleIds.includes('g1m2'),'Keyboard activates branch controls');
    assert.deepEqual(await selection(page,state.directory,'unchanged'),choices);
    assert.notDeepEqual(choices,before);
    await page.locator('#submit-button').click();
    await page.waitForFunction(()=>document.querySelector('#execution-panel').textContent.includes('Gesture transport fixture'));
    assert.deepEqual(state.posted,[{...choices,operation_contract_digest:state.contract}]);
    await page.screenshot({path:path.join(state.directory,'expanded-'+reducedMotion+'.png'),fullPage:true});
    assert.deepEqual(errors,[]);
  });
}

test('report links reveal ancestors, preserve evidence and remain read-only on desktop and mobile',{skip:!enabled,timeout:90000},async t=>{
  const state=await setup(t),page=await state.browser.newPage({viewport:{width:1440,height:1100},reducedMotion:'reduce'}),errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(state.url+'/report.html#node=g0m0');
  assert.equal(await page.evaluate(()=>NanolizeCapabilityView.activeId()),'g0m0');
  assert((await navigation(page)).expandedIds.includes('g0'));
  await expand(page,'g0m0');
  assert.equal(await page.locator('.function-node .report-status.failed').count(),0,'Steps never inherit module failure');
  assert(await page.locator('.node-row[data-capability-id="g0m0"] .report-status.failed').count()>0);
  assert(await page.locator('#submit-button').isHidden());
  assert.equal(await page.locator('.node-check:not(:disabled)').count(),0);
  assert.equal(await page.evaluate(()=>getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()),'#ECEEF0');
  const frozen=await page.locator('#nanolize-data').textContent();
  await expand(page,'g1');await page.locator('#zoom-in').click();await settled(page);
  assert.equal(await page.locator('#nanolize-data').textContent(),frozen);
  await page.screenshot({path:path.join(state.directory,'report-desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});await page.locator('#fit-tree').click();
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.screenshot({path:path.join(state.directory,'report-mobile.png'),fullPage:true});
  assert.deepEqual(errors,[]);
});

test('touch pinch and dragging preserve scope; public previews use the same click tree',{skip:!enabled,timeout:90000},async t=>{
  const state=await setup(t),context=await state.browser.newContext({viewport:{width:820,height:1100},hasTouch:true,isMobile:true,acceptDownloads:true,reducedMotion:'reduce'});
  const page=await context.newPage(),errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(state.url);await settled(page);
  // A click on card content (away from its controls) expands the branch too.
  await page.locator('.node-row[data-capability-id="g0"]').click();
  assert((await navigation(page)).visibleIds.includes('g0m1'));
  const before=await selection(page,state.directory,'touch-before'),open=await navigation(page);
  const point=await nodePoint(page,'g0',.55,.45),cdp=await context.newCDPSession(page);
  const oldZoom=await page.evaluate(()=>NanolizeCapabilityView.camera().zoom);
  const touches=distance=>[{id:1,x:point.x-distance,y:point.y},{id:2,x:point.x+distance,y:point.y}];
  await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:touches(18)});
  for(const distance of [22,28,36,48,64,82]){await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:touches(distance)});await page.waitForTimeout(25);}
  await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});await settled(page);
  assert((await page.evaluate(()=>NanolizeCapabilityView.camera().zoom))>oldZoom);
  assert.deepEqual(await navigation(page),open);
  const checkbox=page.locator('.node-row[data-capability-id="g0m1"] .node-check');
  await checkbox.scrollIntoViewIfNeeded();const bounds=await checkbox.boundingBox();
  const contact={id:4,x:bounds.x+bounds.width/2,y:bounds.y+bounds.height/2};
  const cameraBefore=await page.evaluate(()=>NanolizeCapabilityView.camera());
  await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[contact]});
  await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{...contact,x:contact.x+60,y:contact.y+10}]});
  await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
  assert(await checkbox.isChecked(),'Dragging a checkbox must not toggle its selection');
  assert(Math.abs((await page.evaluate(()=>NanolizeCapabilityView.camera().x))-cameraBefore.x)>30,'Touch drag pans');
  assert.deepEqual(await selection(page,state.directory,'touch-after'),before);
  await page.goto(state.url+'/public.html');await expand(page,'g1');
  assert(await page.locator('#submit-button').isHidden());
  assert.deepEqual(await selection(page,state.directory,'public'),before);
  await page.locator('#toggle-canvas-fullscreen').click();
  await page.waitForFunction(()=>document.querySelector('#toggle-canvas-fullscreen').getAttribute('aria-pressed')==='true');
  assert((await navigation(page)).expandedIds.includes('g1'));
  await page.locator('#toggle-canvas-fullscreen').click();
  assert.deepEqual(errors,[]);assert.deepEqual(state.posted,[]);
});
