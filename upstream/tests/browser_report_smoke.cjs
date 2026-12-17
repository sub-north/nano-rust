// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
// Optional browser checks: same NANOLIZE_PLAYWRIGHT_MODULE, NANOLIZE_CHROMIUM_PATH and
// NANOLIZE_BROWSER_PYTHON settings as the existing graph/tree smoke suites.
const assert=require("node:assert/strict"),fs=require("node:fs"),os=require("node:os"),path=require("node:path");
const {test}=require("node:test"),{spawnSync}=require("node:child_process"),{pathToFileURL}=require("node:url");
const planner=require("../src/nanolize/assets/planner.js");
const {expandAll,settleCamera}=require("./browser_tree_smoke.cjs");
const ROOT=path.resolve(__dirname,".."),enabled=Boolean(process.env.NANOLIZE_PLAYWRIGHT_MODULE&&process.env.NANOLIZE_CHROMIUM_PATH);

test("post-nanolize report preserves native graph browsing and frozen evidence",{skip:!enabled,timeout:90000},async()=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"nanolize-report-ui-"));
  const capabilities=[
    {id:"app",label:"Synthetic project",parent:null,depth:0,required:true,files:[],own_lines:0,depends_on:[]},
    {id:"core",label:"Core workflow",parent:"app",depth:1,required:true,files:["core.py"],own_lines:40,depends_on:[],features:[{id:"step",label:"A functional step"}]},
    {id:"extra",label:"New layout",parent:"app",depth:1,files:["extra.py"],own_lines:30,depends_on:[]},
    {id:"failed",label:"Failed workflow",parent:"app",depth:1,files:["failed.py"],own_lines:20,depends_on:["core"]}
  ];
  const base={schema_version:1,operation:"capability_plan",mode:"rewrite",scope_policy:"explicit",name:"Synthetic post-nanolize report",goal:"Compare a rewritten graph with recorded evidence.",
    capabilities,inventory:{"core.py":{lines:40},"extra.py":{lines:30},"failed.py":{lines:20}},baseline:{source_lines:90,source_files:3},retain_percent:50,locked:[],excluded:[],protected_files:[],complete:true,warnings:[],limitations:[],
    manifest_sha256:"a".repeat(64),manifest:{checks:[]},understanding:{provider:"codegraph",schema_version:2,review_status:"owner_reviewed",behavior_verified:false,tool:{version:"1.6.4"},nodes:[],
      relations:[{source:"core",target:"extra",kind:"related",evidence:"extracted",counts:{imports:1},from_init:0,modules:0}],
      coverage:{source_files:3,mapped_source_files:3,unmapped_source_files:0,unindexed_source_files:0},diagnostic_count:0}};
  const plan={...base,...planner.planCapabilities(base)};
  const statuses={app:"partial",core:"verified",extra:"unknown",failed:"failed"};
  const report={schema_version:1,operation:"nanolize_report",report_id:"r".repeat(64),binding:{original_git_head:"a".repeat(40),candidate_git_head:"b".repeat(40)},summary:{before:90,after:40,reduction_percent:55.556,status_counts:{verified:1,partial:1,failed:1,unknown:1,retired:0}},
    nodes:capabilities.map(node=>({id:node.id,name:node.label,parent:node.parent,loc:{before:node.id==="app"?90:node.own_lines,after:node.id==="extra"?null:node.id==="app"?40:10,reduction_percent:node.id==="extra"?null:node.id==="app"?55.556:100*(node.own_lines-10)/node.own_lines,mapping_status:node.id==="extra"?"unmapped":"mapped",before_files:node.files.map(file=>({path:file,lines:node.own_lines})),after_files:node.id==="extra"?[]:[{path:"new/layout.py",lines:10}]},validation:{status:statuses[node.id],executed:node.id!=="extra",independently_tested:true,baseline_status:"passed",candidate_status:node.id==="failed"?"failed":"passed",checks:node.id==="extra"?[]:[{name:"Behavior <img src=x onerror=alert(1)>",status:node.id==="failed"?"regressed":"passed",baseline_status:"passed",candidate_status:node.id==="failed"?"failed":"passed",scope:"retained",role:"original",target_capabilities:[node.id]}],blockers:[]}})),
    methodology:["Associated file counts overlap; checks do not prove full equivalence."],installation:{status:"not_run",checks_passed:0,checks_total:0},
    rewrite_progress:{priority:"functionality_first",behavior_acceptance:"not_established",size_acceptance:"unmet",author_attempts:3,repair_attempts:1,optimization_attempts:1,restorations:1,max_optimization_attempts:3,accepted_candidate_available:true}};
  const coreRecord=report.nodes.find(node=>node.id==="core");
  coreRecord.validation.checks=Array.from({length:6},(_,index)=>({...coreRecord.validation.checks[0],name:"Check "+index+" <img src=x onerror=alert(1)>"}));
  // Evidence as report_site sets it on every node (report_attribution.evidence_summary); the page shows it as given.
  const categories={app:"direct_passed",core:"direct_passed",extra:"unverified",failed:"failed"};
  for(const node of report.nodes){
    const total=node.validation.checks.length,failed=node.id==="failed"?total:0;
    node.validation.evidence={category:categories[node.id],direct:{total,passed:total-failed,failed,inconclusive:0},
      related:{total:0,passed:0,failed:0,inconclusive:0},coverage:total?"limited":"not_established",count_unit:"check_records"};
  }
  report.summary.evidence_counts={failed:1,direct_passed:2,direct_partial:0,related_passed:0,related_only:0,unverified:1,retired:0};
  report.summary.structure_index={state:"none",reason:null};  // the job ran without a structure index
  const script="import json,sys\nfrom nanolize.viewer import write_capability_view\nx=json.load(sys.stdin)\nwrite_capability_view(x['plan'],sys.argv[1],report=x['report'])";
  const rendered=spawnSync(process.env.NANOLIZE_BROWSER_PYTHON||path.join(ROOT,".venv/bin/python"),["-c",script,path.join(dir,"index.html")],{cwd:ROOT,env:{...process.env,PYTHONPATH:path.join(ROOT,"src")},input:JSON.stringify({plan,report}),encoding:"utf8"});
  assert.equal(rendered.status,0,rendered.stderr);
  const {chromium}=require(process.env.NANOLIZE_PLAYWRIGHT_MODULE),browser=await chromium.launch({headless:true,executablePath:process.env.NANOLIZE_CHROMIUM_PATH,args:["--no-sandbox"]});
  const page=await browser.newPage({viewport:{width:1512,height:1120},acceptDownloads:true,reducedMotion:"reduce"}),errors=[],requests=[];
  page.on("pageerror",error=>errors.push(error.message));page.on("request",request=>requests.push(request.url()));
  try {
    await page.goto(pathToFileURL(path.join(dir,"index.html")).href);
    await page.waitForFunction(()=>NanolizeReport.controller.ready);
    // A job that ran without a structure index says so between the outcomes and the graph, outside the collapsed details.
    const indexNote=page.locator("#report-structure-index");
    assert.match(await indexNote.textContent(),/^This job ran without a structure index:/);
    assert(await indexNote.isVisible());
    assert.deepEqual(await indexNote.evaluate(node=>[node.previousElementSibling.id,node.nextElementSibling.matches(".editor-grid"),Boolean(node.closest("details"))]),["report-outcomes",true,false]);
    assert.match(await page.locator("#report-overall-verification").textContent(),/Functionality first: Behavior acceptance not established · Token target not met/);
    assert.match(await page.locator("#report-overall-verification").textContent(),/1 repair rounds · 1 optimization rounds · 1 accepted-candidate restorations/);
    const assertGraphVisible=async()=>{
      await page.evaluate(()=>{document.querySelector("#report-details").open=false;window.scrollTo(0,0);});
      await settleCamera(page);
      const visible=await page.locator("#capability-tree").evaluate(canvas=>{
        const rect=canvas.getBoundingClientRect();
        return {height:Math.min(rect.bottom,innerHeight)-Math.max(rect.top,0),top:rect.top};
      });
      assert(visible.height>=160, "Graph must occupy at least 160px of the first viewport: "+JSON.stringify(visible));
      assert.equal(await page.locator("iframe").count(),0);
      assert.equal(await page.locator("#report-details").getAttribute("open"),null);
      const node=page.locator('.node-row[data-capability-id="extra"]');
      await node.click();
      assert(await page.locator("#report-detail").isVisible());
    };
    await assertGraphVisible();
    const frozen=await page.locator("#nanolize-data").textContent();
    assert.equal(await page.locator(".node-row").count(),4);
    assert.equal(await page.locator(".report-node").count(),4);
    assert.equal(await page.evaluate(()=>NanolizeCapabilityView.viewMode()),"tree");
    assert.equal(await page.locator(".function-node").count(),0);
    await page.click('[data-view-mode="graph"]');
    await expandAll(page);
    assert.equal(await page.locator(".node-check:visible").count(),0);
    assert.equal(await page.locator("#budget-slider, #budget-number").count(),0);
    for(const id of ["export-button","submit-button","reset-button"]){assert(await page.locator("#"+id).isHidden());assert(await page.locator("#"+id).isDisabled());}
    await page.evaluate(()=>NanolizeCapabilityView.inspect("core"));
    await page.waitForSelector('#report-detail[data-report-node="core"]');
    assert.match(await page.locator("#report-detail").innerText(),/Direct checks passed/);
    assert.equal(await page.locator("#report-detail img").count(),0);
    assert.equal(await page.locator("#report-detail .report-check-disclosure[open]").count(),0);
    await page.locator("#report-detail .report-check-disclosure > summary").click();
    assert.equal(await page.locator("#report-detail .report-check:visible").count(),6);
    assert.match(await page.locator("#report-detail").innerText(),/<img/);
    await page.selectOption("#report-status-filter","failed");
    assert.equal(await page.locator(".node-row:not(.report-muted)").count(),1);
    assert.equal(await page.locator(".node-row").count(),5);
    await page.selectOption("#report-status-filter","all");
    await page.evaluate(()=>NanolizeCapabilityView.inspect("extra"));
    await page.click('[data-report-tab="code"]');
    assert.match(await page.locator("#report-detail").innerText(),/30 → Unmapped/);
    await page.click('[data-view-mode="tree"]');
    assert.equal(await page.locator(".node-row").count(),5);
    await page.evaluate(()=>NanolizeCapabilityView.inspect("$function:core:id:step"));
    await page.waitForSelector('#report-detail[data-report-node="$function:core:id:step"]');
    assert.match(await page.locator("#report-detail").innerText(),/not independently tested/);
    assert.equal(await page.locator('.function-node[data-report-inherited="true"]').count(),1);
    await page.click("#collapse-all");assert.equal(await page.locator(".node-row").count(),4);
    assert.equal(await page.locator(".function-node").count(),0);
    await expandAll(page);assert.equal(await page.locator(".node-row").count(),5);
    await page.fill("#tree-search","New layout");assert.equal(await page.locator(".node-row").count(),5,"Search retains open context");assert.equal(await page.locator(".node-row:not(.is-context)").count(),1);await page.fill("#tree-search","");
    const zoom=await page.locator("#zoom-level").innerText();await page.click("#zoom-in");await settleCamera(page);assert.notEqual(await page.locator("#zoom-level").innerText(),zoom);await page.click("#fit-tree");
    const before=await page.evaluate(()=>NanolizeReport.controller.getState().refreshes);await page.waitForTimeout(200);assert.equal(await page.evaluate(()=>NanolizeReport.controller.getState().refreshes),before);
    await page.locator("#report-details > summary").click();
    // The JSON and CSV downloads are the files report_site publishes beside the page.
    assert.deepEqual(await page.locator("[data-report-export]").evaluateAll(links=>links.map(link=>[link.dataset.reportExport,link.getAttribute("href")])),
      [["json","data.json"],["csv","metrics.csv"]]);
    assert.equal(await page.locator("#nanolize-data").textContent(),frozen);
    await page.screenshot({path:path.join(dir,"desktop.png"),fullPage:true});
    await page.setViewportSize({width:390,height:844});await page.evaluate(()=>NanolizeCapabilityView.fitTree());
    await assertGraphVisible();
    await page.locator("#toggle-canvas-fullscreen").click();
    await page.waitForFunction(()=>document.querySelector("#toggle-canvas-fullscreen").getAttribute("aria-pressed")==="true");
    assert(await page.locator(".node-row:visible").first().isVisible());
    await page.locator("#toggle-canvas-fullscreen").click();
    await page.waitForFunction(()=>document.querySelector("#toggle-canvas-fullscreen").getAttribute("aria-pressed")==="false");
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(dir,"mobile.png"),fullPage:true});
    assert.deepEqual(errors,[]);assert(requests.every(url=>url.startsWith("file:")));
    console.log("Report browser evidence: "+dir);
  } finally {await browser.close();}
});
