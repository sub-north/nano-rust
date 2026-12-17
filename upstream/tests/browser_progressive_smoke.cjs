// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// Real browser coverage of progressive browsing, complete selection export and
// the Submit transport. The local API is a fixed fixture, never a coding agent.
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), http = require("node:http");
const {spawnSync} = require("node:child_process");
const {test} = require("node:test");
const planner = require("../src/nanolize/assets/planner.js");
const ROOT = path.resolve(__dirname, "..");
const enabled = Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE && process.env.NANOLIZE_CHROMIUM_PATH);

function fixture() {
  const capabilities = [{id:"app",label:"Project overview",parent:null,required:true,files:[],depth:0}];
  const inventory = {"shared.py":{lines:9}};
  for (let group = 0; group < 18; group++) {
    capabilities.push({id:`g${group}`,label:`Feature group ${group}`,parent:"app",files:[],depth:1});
    for (let module = 0; module < 8; module++) {
      const id = `g${group}m${module}`, file = id+".py";
      inventory[file] = {lines:10};
      capabilities.push({id,label:`Capability ${group}-${module}`,description:`Functional contract ${group}-${module}`,
        parent:`g${group}`,depth:2,files:[file,...(module === 0 ? ["shared.py"] : [])],
        required:group === 0 && module === 0,
        depends_on:group === 3 && module === 2 ? ["g2m1"] : [],
        features:[{id:"input",label:`Read input ${group}-${module}`},
          {id:"compute",label:`Compute output ${group}-${module}`},
          {id:"errors",label:`Handle errors ${group}-${module}`} ]});
    }
  }
  for (const node of capabilities) Object.assign(node, {required:Boolean(node.required),
    depends_on:node.depends_on || [],paths:[...node.files],evidence:[],
    own_lines:node.files.reduce((sum,file)=>sum+inventory[file].lines,0)});
  const checks = [{name:"Frozen behavior",argv:["python","-c","print('fixture')"],
    capabilities:["g0m0"],compare:"output",role:"original",timeout:30}];
  const understanding = {provider:"codegraph",schema_version:2,review_status:"owner_reviewed",behavior_verified:false,
    tool:{version:"1.6.4"},nodes:[],relations:[
    {source:"g5m2",target:"g6m3",kind:"related",evidence:"extracted",counts:{calls:2},from_init:0,modules:0}
  ],coverage:{source_files:Object.keys(inventory).length,mapped_source_files:Object.keys(inventory).length,
    unmapped_source_files:0,unindexed_source_files:0},diagnostic_count:0};
  const manifest = {schema_version:1,name:"Progressive capability review",goal:"Choose functional groups before exploring details.",
    capabilities,checks,understanding};
  const base = {schema_version:1,operation:"capability_plan",mode:"rewrite",scope_policy:"explicit",
    name:manifest.name,goal:manifest.goal,capabilities,inventory,manifest,understanding,
    manifest_sha256:"a".repeat(64),git_head:"b".repeat(40),retain_percent:50,locked:[],excluded:[],
    protected_files:[],complete:true,warnings:[],limitations:[],
    baseline:{source_files:Object.keys(inventory).length,source_lines:Object.values(inventory).reduce((sum,x)=>sum+x.lines,0)}};
  return {...base,...planner.planCapabilities(base)};
}

async function exportSelection(page, directory, name) {
  const waiting = page.waitForEvent("download");
  await page.locator("#export-button").click();
  const download = await waiting, destination = path.join(directory,name+".json");
  await download.saveAs(destination);
  return JSON.parse(fs.readFileSync(destination,"utf8"));
}

test("progressive review selects hidden descendants and submits the full frozen scope", {skip:!enabled,timeout:120000}, async t => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(),"nanolize-progressive-browser-"));
  const plan = fixture(), contract = "c".repeat(64), posted = [];
  const render = spawnSync(process.env.NANOLIZE_BROWSER_PYTHON || path.join(ROOT,".venv/bin/python"),
    ["-c","import json,sys\nfrom nanolize.viewer import write_capability_view\nwrite_capability_view(json.load(sys.stdin),sys.argv[1],execution={'mode':'api','submit_url':'/api/jobs','operation_contract_digest':sys.argv[2]})",path.join(directory,"index.html"),contract],
    {cwd:ROOT,env:{...process.env,PYTHONPATH:path.join(ROOT,"src")},input:JSON.stringify(plan),encoding:"utf8",timeout:30000});
  assert.equal(render.status,0,render.stderr);
  const job = {job_id:"d".repeat(32),status:"completed_with_gaps",phase:"done",events:[],
    status_url:"/api/jobs/"+"d".repeat(32),result:{verification_status:"checks_passed",budget_status:"met",summary:"Synthetic transport fixture"}};
  // What a review's service tells its own page on its owner's machine (structure_details.local_details): the
  // places of the fixture's one relation, a hint pair, a file without an index entry. This page is served from
  // 127.0.0.1, so it asks.
  const structure = {schema_version:1,available:true,sites_per_pair:50,left_out:0,
    sites:{"g5m2 -> g6m3":{total:3,sites:[{path:"g5m2.py",line:4,kind:"calls",to:"g6m3.py",name:"compute"},
      {path:"g5m2.py",line:9,kind:"calls",to:"g6m3.py",name:"compute"}]}},
    hints:{"g6m3 -> g5m2":{counts:{calls:1},total:1,sites:[{path:"g6m3.py",line:2,kind:"calls",to:"g5m2.py",name:"Reader::read",resolved_by:"instance-method"}]}},
    not_indexed:["g5m2.py"]};
  let asked = 0;
  const server = http.createServer((request,response)=>{
    if (request.url === "/") {response.setHeader("Content-Type","text/html");response.end(fs.readFileSync(path.join(directory,"index.html")));return;}
    response.setHeader("Content-Type","application/json");
    if (request.url === "/api/health") {response.end(JSON.stringify({ready:true,operation_contract_digest:contract}));return;}
    if (request.url === "/api/structure" && request.method === "GET") {asked++;response.end(JSON.stringify(structure));return;}
    if (request.url === "/api/jobs" && request.method === "POST") {
      let raw="";request.on("data",chunk=>raw+=chunk);request.on("end",()=>{posted.push(JSON.parse(raw));response.statusCode=202;response.end(JSON.stringify(job));});return;
    }
    if (request.url === job.status_url) {response.end(JSON.stringify(job));return;}
    response.statusCode=404;response.end("{}");
  });
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  const {chromium} = require(process.env.NANOLIZE_PLAYWRIGHT_MODULE);
  const browser = await chromium.launch({headless:true,executablePath:process.env.NANOLIZE_CHROMIUM_PATH,args:["--no-sandbox"]});
  const page = await browser.newPage({viewport:{width:1512,height:1100},acceptDownloads:true,reducedMotion:"reduce"});
  const errors=[];page.on("pageerror",error=>errors.push(error.message));
  try {
    await page.goto("http://127.0.0.1:"+server.address().port+"/");
    const frozen = await page.locator("#nanolize-data").textContent();
    const initial = await exportSelection(page,directory,"initial");
    assert.equal(await page.evaluate(()=>NanolizeCapabilityView.viewMode()),"tree");
    assert.equal(await page.locator(".node-row").count(),19);
    assert.equal(await page.locator(".function-node").count(),0);
    assert(await page.locator("#submit-button").isEnabled());
    await page.screenshot({path:path.join(directory,"overview-desktop.png"),fullPage:true});
    assert(await page.locator('[data-expand-node="g17"]').isVisible());
    await page.locator('[data-expand-node="g17"]').click();
    assert((await page.locator("#scope-breadcrumbs").innerText()).includes("Feature group 17"));
    assert.equal(await page.locator('.node-row[data-capability-id="g17m7"]').count(),1);
    await page.locator('[data-expand-node="g17m7"]').click();
    assert.equal(await page.locator(".function-node").count(),3);
    await page.locator("#scope-overview").click();
    assert.deepEqual(await exportSelection(page,directory,"after-navigation"),initial);
    assert.deepEqual(await page.evaluate(()=>NanolizeCapabilityView.navigation().expandedIds),["app"]);


    await page.locator('[data-expand-node="g2"]').click();
    assert(await page.locator('.node-row[data-capability-id="g2m1"] .node-check').isDisabled(),
      "A selected feature's necessary dependency cannot be removed independently");
    await page.locator("#scope-overview").click();
    await page.locator('[data-expand-node="g3"]').click();
    await page.locator('.node-row[data-capability-id="g3m2"] .node-check').uncheck();
    await page.locator("#scope-overview").click();
    await page.locator('[data-expand-node="g2"]').click();
    await page.locator('.node-row[data-capability-id="g2m1"] .node-check').uncheck();
    await page.locator("#scope-overview").click();
    const group = page.locator('.node-row[data-capability-id="g2"] .node-check');
    assert(await group.evaluate(node=>node.indeterminate));
    await group.click();
    assert.deepEqual((await exportSelection(page,directory,"group-restored")).excluded,["g3m2"]);
    await group.uncheck();
    const removed = await exportSelection(page,directory,"group-removed");
    const after = planner.planCapabilities(plan,{...removed,mode:"rewrite",scopePolicy:"explicit",retainPercent:removed.retain_percent});
    for (let i=0;i<8;i++) assert(!after.selection.kept.includes("g2m"+i));
    assert(!after.selection.kept.includes("g3m2"),"Dependency closure must include affected hidden consumers");
    assert(after.selection.kept.includes("g0m0"));
    await page.locator("#tree-search").fill("Capability 17-7");
    assert.equal(await page.locator('.node-row[data-capability-id="g17m7"]').count(),1);
    await page.locator("#tree-search").fill("");
    await page.locator('[data-view-mode="graph"]').click();
    assert.equal(await page.locator(".node-row").count(),19);
    assert.deepEqual(await exportSelection(page,directory,"other-view"),removed);
    await page.locator('[data-view-mode="tree"]').click();
    assert.equal(await page.locator("#budget-slider, #budget-number").count(),0);
    const final = await exportSelection(page,directory,"final");
    assert.deepEqual(final.excluded,removed.excluded);assert.equal(final.retain_percent,50);
    assert.deepEqual(Object.keys(final).sort(),["excluded","locked","manifest_sha256","retain_percent","schema_version"]);
    await page.locator("#submit-button").click();
    await page.waitForFunction(()=>document.querySelector("#execution-panel").textContent.includes("Synthetic transport fixture"));
    assert.equal(posted.length,1);assert.deepEqual(posted[0],{...final,operation_contract_digest:contract});
    await page.reload();
    await page.waitForFunction(()=>document.querySelector("#execution-panel").textContent.includes("Synthetic transport fixture"));
    assert.equal(posted.length,1);
    assert.equal(await page.locator("#nanolize-data").textContent(),frozen);
    assert(await page.locator("#scope-overview").isDisabled());
    await page.screenshot({path:path.join(directory,"selection-desktop.png"),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.locator("#fit-tree").click();
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(directory,"overview-mobile.png"),fullPage:true});
    // The places, the hint pair and the unindexed file, as the service listed them (asked once a page load).
    assert.equal(asked,2);
    await page.evaluate(()=>NanolizeCapabilityView.inspect("g5m2"));
    // The places are lists a person opens, and their lines are made then.
    assert.equal(await page.locator("#detail-content .relation-sites").count(),2);
    assert.equal(await page.locator("#detail-content .relation-sites li").count(),0);
    for (const summary of await page.locator("#detail-content .relation-sites summary").all()) await summary.click();
    assert(await page.locator("#detail-content .relation-sites li").first().isVisible());
    const inspected = await page.locator("#detail-content").textContent();
    assert(inspected.includes("3 placesg5m2.py:4 calls -> g6m3.py (compute)g5m2.py:9 calls -> g6m3.py (compute)1 more is not listed here. The binding report beside the index has it."));
    assert(inspected.includes("HINTS · INFERRED, MAY BE WRONG"));
    assert(inspected.includes("It may reference this capability: 1 call. Matched by a name or a type, not through an import: inferred, may be wrong."));
    assert(inspected.includes("g6m3.py:2 calls -> g5m2.py (Reader::read) · instance-method"));
    assert(inspected.includes("g5m2.py · no index entry"));
    // Leaving out what kept code references says so, with the places.
    await page.evaluate(()=>NanolizeCapabilityView.inspect("g6m3"));
    await page.getByRole("button",{name:"Exclude module",exact:true}).click();
    assert((await page.locator("#scope-references").textContent()).includes("Capability 5-2 (kept) references Capability 6-3 (left out): 2 calls: all in ordinary files."));
    await page.locator("#scope-references .relation-sites summary").click();
    assert((await page.locator("#scope-references").textContent()).includes("g5m2.py:4 calls -> g6m3.py (compute)"));
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"the list fits a phone");
    await page.screenshot({path:path.join(directory,"references-mobile.png"),fullPage:true});
    assert.deepEqual(errors,[]);
    t.diagnostic("Progressive review browser evidence: "+directory);
  } catch (error) {await page.screenshot({path:path.join(directory,"failure.png"),fullPage:true});t.diagnostic("Progressive review failure: "+directory);throw error;}
  finally {await browser.close();await new Promise(resolve=>server.close(resolve));}
});
