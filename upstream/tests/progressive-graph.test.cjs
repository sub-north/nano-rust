// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert = require("node:assert/strict");
const {test} = require("node:test");
const graph = require("../src/nanolize/assets/progressive-graph.js");
const planner = require("../src/nanolize/assets/planner.js");
const {buildNodes} = require("../src/nanolize/assets/function-tree.js");

function fixture() {
  const capabilities = [
    {id:"app",label:"Application",parent:null,required:true},
    {id:"core",label:"Runtime core",parent:"app",required:true,files:["core.py"]},
    {id:"models",label:"Model architectures",parent:"app"},
    {id:"dense",label:"Dense network",parent:"models",files:["dense.py","shared.py"],features:[{label:"Decode tokens",description:"Keep inference output stable."}]},
    {id:"moe",label:"Mixture of experts",parent:"models",files:["moe.py","shared.py"]},
    {id:"outputs",label:"Output formats",parent:"app"},
    {id:"json",label:"JSON output",parent:"outputs",files:["json.py"],depends_on:["dense"]},
    {id:"csv",label:"CSV output",parent:"outputs",files:["csv.py"]},
    {id:"metrics",label:"Metrics",parent:"app",files:["metrics.py"]},
    {id:"dashboard",label:"Dashboard",parent:"app",files:["dashboard.py"],depends_on:["metrics"]}
  ].map(node => ({files:[],depends_on:[],required:false,...node}));
  const inventory = Object.fromEntries([["core.py",10],["dense.py",12],["moe.py",20],["shared.py",4],
    ["json.py",5],["csv.py",5],["metrics.py",3],["dashboard.py",3]].map(([path,lines])=>[path,{lines}]));
  const plan = {capabilities, inventory, mode:"rewrite",scope_policy:"explicit",retain_percent:50,
    protected_files:[],locked:[],excluded:[],baseline:{source_lines:62},manifest:{checks:[]}};
  const index = graph.createIndex(buildNodes(capabilities));
  const requested = {mode:"rewrite",scopePolicy:"explicit",retainPercent:50,locked:[],excluded:[]};
  const kept = planner.planCapabilities(plan,requested).selection.kept;
  return {plan,index,requested,kept};
}

test("overview shows real functional groups, then drills one level with breadcrumbs", () => {
  const {index} = fixture();
  const overview = graph.frame(index);
  assert.equal(overview.contextId,"app");
  assert.deepEqual(overview.levelIds,["core","models","outputs","metrics","dashboard"]);
  assert(!overview.ids.includes("dense"));
  assert.deepEqual(overview.breadcrumbs,[]);
  const inside = graph.frame(index,{focusId:"models"});
  assert.deepEqual(inside.ids,["models","dense","moe"]);
  assert.deepEqual(inside.breadcrumbs,["app","models"]);
  const leaf = graph.frame(index,{focusId:"dense",includeDetails:true});
  assert.equal(leaf.levelIds.length,1);
  assert.equal(index.byId.get(leaf.levelIds[0]).owner,"dense");
  assert.deepEqual(leaf.breadcrumbs,["app","models","dense"]);
});

test("forests and single-leaf repositories do not invent semantic groups", () => {
  const forest = graph.createIndex([{id:"a",parent:null},{id:"a1",parent:"a"},{id:"b",parent:null}]);
  assert.deepEqual(graph.frame(forest).ids,["a","b"]);
  assert.equal(graph.frame(forest).contextId,null);
  const single = graph.createIndex([{id:"only"}]);
  assert.deepEqual(graph.frame(single).ids,["only"]);
  assert.deepEqual(graph.frame(single,{focusId:"only"}).ids,["only"]);
});

test("broad levels remain bounded and every module is reachable across pages", () => {
  const index = graph.createIndex([{id:"root",parent:null},...Array.from({length:37},(_,i)=>({id:"item"+i,label:"Feature "+i,parent:"root"}))]);
  const first = graph.frame(index);
  assert.equal(first.ids.length,13); // Context + 12 choices.
  assert.equal(first.total,37);
  assert.equal(first.pages,4);
  assert.equal(first.candidateIds.length,37);
  const reached = new Set();
  for (let page=0;page<first.pages;page++) for (const id of graph.frame(index,{page}).levelIds) reached.add(id);
  assert.equal(reached.size,37);
  const last = graph.frame(index,{page:99});
  assert.equal(last.page,3);
  assert.equal(last.start,37);
  assert.equal(last.end,37);
  assert.deepEqual(last.levelIds,["item36"]);
  assert.throws(()=>graph.frame(index,{pageSize:Infinity}),/between 1 and 100/);
});

test("deep containment is iterative and cycles or missing parents are rejected", () => {
  const nodes = Array.from({length:2500},(_,i)=>({id:"n"+i,parent:i?"n"+(i-1):null}));
  const index = graph.createIndex(nodes);
  assert.equal(index.descendants("n0").length,2500);
  assert.equal(index.ancestors("n2499").length,2499);
  assert.deepEqual(graph.frame(index,{focusId:"n2498"}).ids,["n2498","n2499"]);
  assert.throws(()=>graph.createIndex([{id:"a",parent:"b"},{id:"b",parent:"a"}]),/cycle/);
  assert.throws(()=>graph.createIndex([{id:"a",parent:"missing"}]),/Unknown capability parent/);
});

test("deep search finds hidden modules and function details without expanding everything", () => {
  const {index,kept} = fixture();
  assert.deepEqual(graph.frame(index,{search:"dense",kept}).levelIds,["dense"]);
  const detail = graph.frame(index,{search:"decode tokens",kept});
  assert.equal(detail.total,1);
  assert(index.byId.get(detail.levelIds[0]).detail);
  const globalSearch=graph.frame(index,{focusId:"outputs",search:"dense",kept});
  assert.deepEqual(globalSearch.levelIds,["dense"]);
  assert.equal(globalSearch.contextId,null);
  assert.deepEqual(graph.frame(index,{search:"missing",kept}).ids,[]);
  assert.equal(graph.frame(index,{search:"missing",kept}).total,0);
});

test("group states reflect hidden functional members, not empty container selection", () => {
  const {plan,index,requested,kept} = fixture();
  const all = graph.summarize(plan,index,"models",kept);
  assert.equal(all.state,"all"); assert.equal(all.total,2); assert.equal(all.checked,true);
  const partial = planner.planCapabilities(plan,{...requested,excluded:["dense"]});
  const mixed = graph.summarize(plan,index,"models",partial.selection.kept);
  assert.equal(mixed.state,"some"); assert.equal(mixed.kept,1); assert.equal(mixed.indeterminate,true);
  const none = planner.planCapabilities(plan,{...requested,excluded:["dense","moe"]});
  assert(none.selection.kept.includes("models")); // Non-imported structural containers remain in the planner.
  assert.equal(graph.summarize(plan,index,"models",none.selection.kept).state,"none");
  assert(graph.frame(index,{filter:"removed",kept:partial.selection.kept}).levelIds.includes("models"));
  assert(graph.frame(index,{filter:"kept",kept:partial.selection.kept}).levelIds.includes("models"));
});

test("group source summaries count shared files once and preserve missing measurements", () => {
  const {plan,index,kept} = fixture();
  const summary = graph.summarize(plan,index,"models",kept);
  assert.equal(summary.lines,36);
  assert.deepEqual(summary.files,["dense.py","moe.py","shared.py"]);
  delete plan.inventory["shared.py"];
  const missing = graph.summarize(plan,index,"models",kept);
  assert.equal(missing.lines,null); assert.equal(missing.knownLines,32); assert.equal(missing.unknownFiles,1);
});

test("removing a group preserves dependencies still used outside that group", () => {
  const {plan,index,requested} = fixture();
  const choices = graph.selectGroup(plan,index,requested,"models",false,planner);
  assert.deepEqual(choices.excluded,["moe"]);
  assert.deepEqual(choices.affectedOutside,[]);
  const result = planner.planCapabilities(plan,{...requested,...choices});
  assert.deepEqual(result.selection.removed,["moe"]);
  assert(result.selection.kept.includes("dense"));
  assert(result.selection.kept.includes("json"));
  assert.equal(result.retain_percent,50);
});

test("coarse removal preserves required capabilities, pins and their dependencies", () => {
  const {plan,index,requested} = fixture();
  requested.locked=["json"];
  const choices = graph.selectGroup(plan,index,requested,"models",false,planner);
  assert.deepEqual(choices.locked,["json"]);
  assert.deepEqual(choices.excluded,["moe"]);
  assert.equal(choices.protectedCount,1);
  const all = graph.selectGroup(plan,index,requested,"app",false,planner);
  const result = planner.planCapabilities(plan,{...requested,...all});
  for (const id of ["app","core","models","dense","outputs","json"]) assert(result.selection.kept.includes(id),id);
  for (const id of ["moe","csv","metrics","dashboard"]) assert(result.selection.removed.includes(id),id);
  assert.deepEqual(all.locked,["json"]);
});

test("keeping a group restores every child while preserving unrelated exclusions and pins", () => {
  const {plan,index,requested} = fixture();
  requested.excluded=["dense","moe","metrics"];
  requested.locked=["csv"];
  const snapshot=JSON.stringify(requested);
  const choices=graph.selectGroup(plan,index,requested,"models",true,planner);
  const result=planner.planCapabilities(plan,{...requested,...choices});
  assert.deepEqual(choices.locked,["csv"]);
  assert(choices.excluded.includes("metrics"));
  for(const id of ["models","dense","moe"])assert(result.selection.kept.includes(id),id);
  assert(result.selection.kept.includes("json"));
  assert(!choices.excluded.includes("json"));
  for(const id of ["metrics","dashboard"])assert(result.selection.removed.includes(id),id);
  assert.equal(JSON.stringify(requested),snapshot);
});

test("reopening a child beneath an excluded ancestor preserves removed sibling choices", () => {
  const {plan,index,requested} = fixture();
  requested.excluded=["models","metrics"];
  const choices=graph.selectGroup(plan,index,requested,"dense",true,planner);
  const result=planner.planCapabilities(plan,{...requested,...choices});
  assert(result.selection.kept.includes("models"));
  assert(result.selection.kept.includes("dense"));
  for(const id of ["moe","metrics","dashboard"])assert(result.selection.removed.includes(id),id);
  assert(result.selection.kept.includes("json"));
  assert(!choices.excluded.includes("models"));
  assert(choices.excluded.includes("moe"));
  assert.deepEqual(choices.locked,[]);
});

test("an optional dependency unlocks after its last selected consumer is removed", () => {
  const {plan,index,requested} = fixture();
  const blocked=graph.selectGroup(plan,index,requested,"dense",false,planner);
  assert(!planner.planCapabilities(plan,{...requested,...blocked}).selection.removed.includes("dense"));
  const noConsumer=graph.selectGroup(plan,index,requested,"json",false,planner);
  const unlocked=graph.selectGroup(plan,index,{...requested,...noConsumer},"dense",false,planner);
  const result=planner.planCapabilities(plan,{...requested,...unlocked});
  assert(result.selection.removed.includes("dense"));
  assert(result.selection.removed.includes("json"));
  assert(result.selection.kept.includes("core"));
});

test("keeping a dependent restores required cross-group dependencies only", () => {
  const {plan,index,requested} = fixture();
  requested.excluded=["models","json"];
  const choices=graph.selectGroup(plan,index,requested,"json",true,planner);
  const result=planner.planCapabilities(plan,{...requested,...choices});
  for(const id of ["json","dense","models"])assert(result.selection.kept.includes(id),id);
  assert(result.selection.removed.includes("moe"));
  assert.deepEqual(choices.affectedOutside,["models","dense"]);
});

test("relationship projection aggregates hidden descendants without promoting advisory edges", () => {
  const {index}=fixture();
  const edges=[
    {source:"dense",target:"metrics",kind:"depends_on",advisory:false,evidence:"manifest"},
    {source:"moe",target:"metrics",kind:"depends_on",advisory:false,evidence:"owner"},
    {source:"moe",target:"metrics",kind:"depends_on",advisory:false,evidence:"owner"},
    {source:"dense",target:"metrics",kind:"depends_on",advisory:true,evidence:"inferred"},
    {source:"models",target:"dense",kind:"hierarchy",evidence:"manifest"},
    {source:"json",target:"dense",kind:"depends_on",advisory:false,evidence:"manifest"}
  ];
  const snapshot=JSON.stringify(edges);
  const projected=graph.projectRelations(index,["app","models","outputs","metrics"],edges);
  const dependencies=projected.filter(edge=>edge.source==="models"&&edge.target==="metrics");
  assert.equal(dependencies.length,2);
  const hard=dependencies.find(edge=>!edge.advisory),hint=dependencies.find(edge=>edge.advisory);
  assert.equal(hard.count,2);assert.equal(hard.aggregated,true);
  assert.deepEqual(hard.evidenceTags,["manifest","owner"]);
  assert.equal(hint.count,1);assert.deepEqual(hint.evidenceTags,["inferred"]);
  assert(projected.some(edge=>edge.source==="outputs"&&edge.target==="models"));
  assert(!projected.some(edge=>edge.source===edge.target));
  assert.equal(JSON.stringify(edges),snapshot);
});

test("a line that stands for several capability pairs adds up what the index counted for each", () => {
  // The page counted the pairs a group's line summarizes and showed nothing of the references behind them.
  const nodes=[{id:"app",parent:null},{id:"models",parent:"app"},{id:"dense",parent:"models"},{id:"moe",parent:"models"},
    {id:"metrics",parent:"app"},{id:"json",parent:"metrics"}];
  const index=graph.createIndex(nodes);
  const edges=[
    {source:"dense",target:"json",kind:"related",evidence:"extracted",evidenceTags:["extracted"],advisory:false,counts:{imports:2,calls:3},from_init:1,modules:0,references:5},
    {source:"moe",target:"metrics",kind:"related",evidence:"extracted",evidenceTags:["extracted"],advisory:false,counts:{imports:1,extends:4},from_init:0,modules:1,references:5},
    {source:"dense",target:"moe",kind:"related",evidence:"extracted",evidenceTags:["extracted"],advisory:false,counts:{calls:7},from_init:0,modules:0,references:7},
    {source:"models",target:"metrics",kind:"depends_on",evidence:"manifest",evidenceTags:["manifest"],advisory:false}];
  const snapshot=JSON.stringify(edges);
  const lifted=graph.projectRelations(index,["app","models","metrics"],edges);
  const related=lifted.find(edge=>edge.kind==="related");
  assert.deepEqual([related.source,related.target,related.count,related.aggregated],["models","metrics",2,true]);
  assert.deepEqual(related.counts,{imports:3,calls:3,extends:4});
  assert.deepEqual([related.references,related.from_init,related.modules],[10,1,1]);
  // A pair inside one visible group is no line, and a relationship without counts gains none.
  assert.equal(lifted.filter(edge=>edge.kind==="related").length,1);
  const declared=lifted.find(edge=>edge.kind==="depends_on");
  assert.deepEqual(["counts","references","from_init","modules"].filter(key=>key in declared),[]);
  // With both ends visible a line is its own pair, with its own counts; the same pair listed twice counts once.
  const exact=graph.projectRelations(index,nodes.map(node=>node.id),[...edges,edges[0]]).find(edge=>edge.source==="dense"&&edge.target==="json");
  assert.deepEqual([exact.count,exact.aggregated,exact.counts,exact.references],[1,false,{imports:2,calls:3},5]);
  assert.equal(JSON.stringify(edges),snapshot,"the page's relationships are not changed by drawing them");
});

test("view navigation never changes planner data, budget, selections or hidden contracts", () => {
  const {plan,index,requested,kept}=fixture();
  const snapshot=JSON.stringify({plan,requested});
  for(const focusId of ["","models","dense","app"]){
    const visible=graph.frame(index,{focusId,includeDetails:true,kept});
    for(const id of visible.ids)graph.summarize(plan,index,id,kept);
    graph.projectRelations(index,visible.ids,[]);
  }
  assert.equal(JSON.stringify({plan,requested}),snapshot);
  assert.deepEqual(planner.planCapabilities(plan,requested).selection.kept,kept);
});

test("historical plans and function details cannot become independent group choices", () => {
  const {plan,index,requested}=fixture();
  assert.throws(()=>graph.selectGroup({...plan,scope_policy:null},index,{...requested,scopePolicy:null},"models",false,planner),/Historical/);
  const detail=[...index.byId.values()].find(node=>node.detail);
  assert.throws(()=>graph.selectGroup(plan,index,requested,detail.id,false,planner),/owning module/);
});


test("semantic zoom source tokens deduplicate shared files and exclude global configuration",()=>{
  const nodes=[{id:"app",parent:null,files:[]},{id:"a",parent:"app",files:["a.py","shared.py"]},{id:"b",parent:"app",files:["shared.py"]}];
  const plan={capabilities:nodes,inventory:{"a.py":{lines:20},"shared.py":{lines:10}},size_measurement:{metric:"tokens",inventory:{"a.py":{tokens:7},"shared.py":{tokens:3},"settings.json":{tokens:99}}}};
  const api=require("../src/nanolize/assets/progressive-graph.js"),index=api.createIndex(nodes);
  const summary=api.summarize(plan,index,"app",new Set(["app","a","b"]));
  assert.equal(summary.tokens,10);assert.equal(summary.lines,30);
  assert.equal(api.summarize(plan,index,"a",new Set(["app","a","b"])).tokens,10);
  delete plan.size_measurement.inventory["a.py"];
  assert.equal(api.summarize(plan,index,"app",new Set(["app","a","b"])).tokens,null);
  // A file the owner has carried is measured on neither side: nothing, not unknown.
  plan.size_measurement.excluded_files={"a.py":{category:"carried",sha256:"0".repeat(64),bytes:9}};
  assert.equal(api.summarize(plan,index,"app",new Set(["app","a","b"])).tokens,3);
  // And it is counted as kept, so that a card of few or no tokens can say why; a summary without one has no count.
  assert.equal(api.summarize(plan,index,"app",new Set(["app","a","b"])).carriedFiles,1);
  assert.equal("carriedFiles" in api.summarize(plan,index,"b",new Set(["app","a","b"])),false);
  plan.size_measurement.excluded_files["a.py"].category="documentation";
  assert.equal(api.summarize(plan,index,"app",new Set(["app","a","b"])).tokens,null);
  assert.equal("carriedFiles" in api.summarize(plan,index,"app",new Set(["app","a","b"])),false);
});


test("scope shortcuts remain editable and never mutate foundations", () => {
  const {plan,index,requested}=fixture(), snapshot=JSON.stringify(plan);
  const core=planner.scopePreset(plan,"core");
  const selected=planner.planCapabilities(plan,{...requested,...core});
  assert(selected.selection.kept.includes("core"));
  assert(selected.selection.removed.includes("json"));
  const custom=graph.selectGroup(plan,index,{...requested,...core},"json",true,planner);
  const expanded=planner.planCapabilities(plan,{...requested,...custom});
  assert(expanded.selection.kept.includes("dense"));
  assert(expanded.selection.kept.includes("json"));
  assert(expanded.selection.removed.includes("moe"));
  const all=planner.scopePreset(plan,"all");
  assert.deepEqual(planner.planCapabilities(plan,{...requested,...all}).selection.removed,[]);
  assert.equal(JSON.stringify(plan),snapshot);
});
