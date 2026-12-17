// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert=require("node:assert/strict");
const {test}=require("node:test");
const report=require("../src/nanolize/assets/report.js");
const tree=require("../src/nanolize/assets/function-tree.js");

test("unknown code mapping is never displayed as zero or a reduction",()=>{
  assert.equal(report.lines(null),"Unmapped");
  assert.equal(report.lines(undefined),"Unmapped");
  assert.equal(report.lines(0),"0");
  assert.equal(report.reduction({before:40,after:null,reduction_percent:100}),"Unmapped");
  assert.equal(report.reduction({before:40,after:20,reduction_percent:null}),"Not comparable");
  assert.equal(report.reduction({before:40,after:20,reduction_percent:50}),"−50.0%");
  assert.equal(report.reduction({before:40,after:60,reduction_percent:-50}),"+50.0%");
});

test("a report states for every delivery that its author could read the original, and what was lent call by call",()=>{
  // Before: a report called its author source-free unless a repair had read original source after a failed check.
  const statement="The author could read the original's source of every checked capability. A passing check shows that the behavior was kept, not that it was written without sight of the original.";
  for(const summary of [{}, {source_consulted:null}, {source_consulted:{author_calls:0,calls:[]}}, undefined])
    assert.deepEqual(report.sourceAccess(summary),{statement,note:"",calls:[],draft:false});
  const one=report.sourceAccess({source_consulted:{author_calls:1,files:12,calls:[{job:"main",mode:"initial",files:12,omitted:0,opened:5,overlap_percent:21.4}]}});
  assert.equal(one.note,"1 author call was lent original files (12 distinct files in this job). Counted call by call, the sessions opened 5 of 12 files lent.");
  assert.deepEqual(one.calls,[{number:1,job:"This job",kind:"First implementation",files:12,omitted:0,opened:"5",overlap:"21%"}]);
  // A runner that cannot say how many files its session opened: said, never shown as zero.
  const mixed=report.sourceAccess({source_consulted:{author_calls:3,files:10,draft_files:30,calls:[
    {job:"draft",mode:"initial",files:30,omitted:2,opened:null,overlap_percent:null},
    {job:"main",mode:"repair",files:8,omitted:0,opened:3,overlap_percent:35},
    {job:"main",mode:"speculative_repair",files:2,omitted:0,opened:0,overlap_percent:36}]},assertion_values:{author_calls:2,cases:4}});
  // Both jobs lend from the same original: each job's distinct files are said for it, never added up.
  assert.equal(mixed.note,"3 author calls were lent original files (10 distinct files in this job, 30 distinct files in the draft job). 1 of them is a call of the draft job, which wrote the first implementation this job imported. "
    +"Counted call by call, the sessions opened 3 of 10 files lent in the 2 calls whose runner reports it. For 1 call the number of files opened is not available: the runner does not report it. "
    +"Repair calls were told what the failed assertions of 4 failing cases compared.");
  assert.deepEqual(mixed.calls.map(call=>[call.job,call.kind,call.omitted,call.opened,call.overlap]),
    [["Draft job","First implementation",2,"Not available","Not measured"],["This job","Repair",0,"3","35%"],["This job","speculative repair",0,"0","36%"]]);
  assert.equal(mixed.draft,true);
  // Totals of a job that recorded more calls than a report lists, and of one whose records name no call.
  assert.match(report.sourceAccess({source_consulted:{author_calls:205,files:9,calls:[{job:"main",mode:"repair",files:1,opened:1}],calls_not_listed:5}}).note,
    /^205 author calls were lent original files \(9 distinct files in this job\)\. .* 5 later calls are counted and not listed\.$/);
  assert.equal(report.sourceAccess({source_consulted:{author_calls:2,files:3,calls:[]}}).note,"2 author calls were lent original files (3 distinct files in this job).");
  // Three calls that were lent the same twelve files: twelve distinct files, thirty-six lendings.
  assert.equal(report.sourceAccess({source_consulted:{author_calls:3,files:12,calls:[1,2,3].map(()=>({job:"main",mode:"repair",files:12,omitted:0,opened:4}))}}).note,
    "3 author calls were lent original files (12 distinct files in this job). Counted call by call, the sessions opened 12 of 36 files lent.");
  assert.equal(report.sourceAccess({source_consulted:{author_calls:1,draft_files:7,calls:[{job:"draft",mode:"initial",files:7,opened:null}]}}).note,
    "1 author call was lent original files (7 distinct files in the draft job). 1 of them is a call of the draft job, which wrote the first implementation this job imported. "
    +"For 1 call the number of files opened is not available: the runner does not report it.");
  assert.equal(report.sourceAccess({assertion_values:{cases:0}}).note,"");
  assert.equal(report.sourceAccess({assertion_values:{author_calls:2,cases:1}}).note,"Repair calls were told what the failed assertions of 1 failing case compared.");
  // And where a failed check's output first differed from the original's.
  assert.equal(report.sourceAccess({assertion_values:{author_calls:2,cases:0,output_differences:3}}).note,
    "Repair calls were told the first line in which the output of 3 failed checks differed from the original's.");
  assert.equal(report.sourceAccess({assertion_values:{author_calls:2,cases:1,output_differences:1}}).note,
    "Repair calls were told what the failed assertions of 1 failing case compared. Repair calls were told the first line in which the output of 1 failed check differed from the original's.");
});

test("the overlap with the original is stated with its two marks, which refuse nothing unless the owner said so",()=>{
  assert.equal(report.overlapText(undefined),"");
  assert.equal(report.overlapText({percent:27}),"");
  const base={percent:27,compared_lines:1840,mark_percent:40,mark_function_percent:60,function_lines:8,functions_marked:0,marked_functions:[],refused_saves:false};
  assert.equal(report.overlapText(base),"27% of the 1,840 compared lines of the delivered code repeat the original line for line, within the mark of 40%. "
    +"No function repeats the original by more than 60%. The marks (40% of the whole; 60% of a function of 8 compared lines or more) are thresholds for reading these numbers: no save was refused for them. "
    +"Compared are function bodies and other statements, not signatures, imports, comments or docstrings; renamed variables escape the comparison.");
  const over=report.overlapText({...base,percent:52,functions_marked:3});
  assert.match(over,/^52% of the 1,840 compared lines .*, above the mark of 40%\. 3 functions repeat the original by more than 60%\./);
  assert.match(report.overlapText({...base,functions_marked:1}),/ 1 function repeats the original by more than 60%\./);
  // A job whose owner turned the refusal on: the same two values were limits there, and the report says so.
  assert.match(report.overlapText({...base,refused_saves:true}),/ were limits in this job: a save over them could be sent back to its author to be written again, a file a limited number of times\./);
  assert.doesNotMatch(report.overlapText({...base,refused_saves:true}),/no save was refused/);
  // Without a share there is nothing to say (a delivery with too little code has no such record); limits the owner removed.
  assert.equal(report.overlapText({...base,percent:null,compared_lines:12}),"");
  assert.equal(report.overlapText({...base,mark_percent:null,mark_function_percent:null}),
    "27% of the 1,840 compared lines of the delivered code repeat the original line for line. Compared are function bodies and other statements, not signatures, imports, comments or docstrings; renamed variables escape the comparison.");
});

for(const status of ["failed","verified","partial","unknown"])test("function steps retain "+status+" owner evidence as context without inheriting its result",()=>{
  const capabilities=[{id:"work",label:"Work",features:[{id:"one",label:"A step"}]}];
  const owner={id:"work",loc:{before:40,after:20},validation:{status,executed:true,independently_tested:true,
    baseline_status:"passed",candidate_status:status==="failed"?"failed":"passed",
    checks:[{name:"owner-check",status,evidence_id:"check-evidence",target_capabilities:["work"]}],
    related_checks:[{name:"descendant-check",status:"regressed",evidence_id:"related-evidence"}],
    context:{status:"failed",blockers:["A descendant check failed."]},blockers:["Owner coverage remains limited."]}};
  const before=JSON.stringify(owner),records=new Map([["work",owner]]),native=tree.buildNodes(capabilities);
  const parent=report.nodeRecord(native[0],records),step=report.nodeRecord(native[1],records);
  assert.equal(parent.inherited,false);
  assert.deepEqual(parent.validation,owner.validation);
  assert.equal(parent.owner_validation,undefined);
  assert.equal(step.id,"$function:work:id:one");
  assert.equal(step.owner,"work");
  assert.equal(step.inherited,true);
  assert.equal(step.validation.status,"unknown");
  assert.equal(step.validation.executed,false);
  assert.equal(step.validation.independently_tested,false);
  assert.equal(step.validation.baseline_status,"not_run");
  assert.equal(step.validation.candidate_status,"not_run");
  assert.deepEqual(step.validation.checks,[]);
  assert.deepEqual(step.validation.related_checks,[]);
  assert.equal(step.validation.context,undefined);
  assert.strictEqual(step.owner_validation,owner.validation);
  assert.equal(step.owner_validation.checks[0].evidence_id,"check-evidence");
  assert.equal(step.owner_validation.related_checks[0].evidence_id,"related-evidence");
  assert.deepEqual(step.loc,owner.loc);
  assert.equal(JSON.stringify(owner),before);
  assert.equal(report.nodeRecord({id:"missing"},records),null);
});

test("function steps preserve their retired owning module’s scope without inheriting execution",()=>{
  const owner={id:"work",loc:{before:40,after:null},validation:{status:"retired",executed:true,independently_tested:true,
    baseline_status:"passed",candidate_status:"passed",checks:[{name:"historical-check",status:"passed",evidence_id:"original-evidence"}]}};
  const before=JSON.stringify(owner),records=new Map([["work",owner]]);
  const step=report.nodeRecord({id:"$function:work:id:one",owner:"work",detail:true,label:"A step"},records);
  assert.equal(step.validation.status,"retired");
  assert.equal(step.validation.executed,false);
  assert.equal(step.validation.independently_tested,false);
  assert.equal(step.validation.baseline_status,"out_of_scope");
  assert.equal(step.validation.candidate_status,"out_of_scope");
  assert.deepEqual(step.validation.checks,[]);
  assert.match(step.validation.blockers[0],/out of scope with its owning module/);
  assert.strictEqual(step.owner_validation,owner.validation);
  assert.equal(step.owner_validation.checks[0].evidence_id,"original-evidence");
  assert.equal(JSON.stringify(owner),before);
});

test("module records use local status even when related evidence failed",()=>{
  const local={id:"parent",name:"Parent",validation:{status:"unknown",executed:false,independently_tested:false,checks:[],
    related_checks:[{name:"child-check",status:"regressed",evidence_id:"child-evidence"}],context:{status:"failed",candidate_status:"failed"}}};
  const record=report.nodeRecord({id:"parent",label:"Parent"},new Map([["parent",local]]));
  assert.equal(record.validation.status,"unknown");
  assert.equal(record.validation.executed,false);
  assert.equal(record.validation.related_checks[0].evidence_id,"child-evidence");
  assert.equal(record.validation.context.status,"failed");
});

const observed=(name,status="passed",extra={})=>({name,evidence_id:name,scope:"retained",status,
  baseline_status:"passed",candidate_status:status==="passed"?"passed":"failed",...extra});

const counts=(total=0,passed=0,failed=0)=>({total,passed,failed,inconclusive:total-passed-failed});
const evidence=(category,direct=counts(),related=counts())=>({category,direct,related,coverage:"limited",count_unit:"check_records"});

test("the page shows each node's evidence as report_site computed it",()=>{
  // report_attribution.evidence_summary is the one source; the page never recounts check records.
  const node={id:"m",validation:{status:"unknown",checks:[observed("a","failed")],related_checks:[],evidence:evidence("related_passed",counts(),counts(1,1))}};
  assert.strictEqual(report.evidenceFor(node),node.validation.evidence);
  assert.deepEqual(report.evidenceDisplay(node),{category:"related_passed",label:"Related checks passed",evidence:node.validation.evidence});
  const inconclusive={id:"n",validation:{status:"unknown",evidence:evidence("unverified",counts(1))}};
  assert.equal(report.evidenceDisplay(inconclusive).label,"No conclusive results");
});

test("function steps point to module evidence without displaying its pass or failure",()=>{
  for(const status of ["passed","failed"]) {
    const owner={id:"m",validation:{status:status==="passed"?"partial":"failed",scope:"capability_only",checks:[observed("a",status)],
      evidence:evidence(status==="passed"?"direct_passed":"failed",counts(1,status==="passed"?1:0,status==="passed"?0:1))}};
    const step=report.nodeRecord({id:"step",owner:"m",detail:true,label:"Step"},new Map([["m",owner]]));
    assert.equal(report.evidenceDisplay(step).category,"module_context");
    assert.equal(report.evidenceDisplay(step).label,"Module evidence available");
    assert.equal(step.validation.executed,false);assert.equal(step.validation.status,"unknown");
  }
  const empty=report.nodeRecord({id:"step",owner:"m",detail:true},new Map([["m",{id:"m",validation:{status:"unknown",checks:[],evidence:evidence("unverified")}}]]));
  assert.equal(report.evidenceDisplay(empty).label,"No step checks");
});

test("primary report size uses frozen code tokens while legacy lines remain correctly labelled",()=>{
  const old={summary:{before:100,after:50,reduction_percent:50}};
  assert.equal(report.codeSize(old).unit,"lines");
  assert.match(report.codeSize(old).label,/historical/);
  const current={summary:{...old.summary,code_size:{metric:"tokens",before:900,after:600,reduction_percent:33.333}}};
  assert.equal(report.codeSize(current).unit,"tokens");
  assert.equal(report.codeSize(current).before,900);
  assert.equal(report.codeSize(current).label,"Source + configuration tokens");
  const node={id:"m",loc:{before:100,after:50},tokens:{metric:"source_tokens",before:700,after:null,mapping_status:"unmapped"}};
  assert.equal(report.nodeSize(node).unit,"source tokens");
  assert.equal(report.nodeSize(node).after,null);
  assert.equal(report.reduction(report.nodeSize(node)),"Unmapped");
});

test("the repair history says why repair stopped and what it rejected",()=>{
  // Before: the public report hid the stop reason and the rejected and reverted attempts.
  const progress={repair_attempts:4,optimization_attempts:1,restorations:1,rejected_attempts:2,failed_optimizations:1,stop_reason:"time_exhausted"};
  assert.equal(report.repairHistory(progress),"4 repair rounds · 1 optimization rounds · 1 accepted-candidate restorations · 2 rejected attempts · "
    +"1 reverted optimizations. Repair stopped because too little job time remained for another author call.");
  assert.doesNotMatch(report.repairHistory({...progress,stop_reason:null}),/Repair stopped/);
  for(const reason of ["repair_stalled","attempt_limit_reached","repair_limit_reached","inconclusive_checks"])
    assert.match(report.repairHistory({...progress,stop_reason:reason}),/Repair stopped/,reason);
});

test("the behavior headline says that the criteria passed where a check is no criterion",()=>{
  const made=(status,acceptance,direct=[],related=[],unattributed=[])=>({summary:{verification_status:status,unattributed_checks:unattributed},
    rewrite_progress:{behavior_acceptance:acceptance},nodes:[{validation:{checks:direct,related_checks:related}},{validation:{checks:related}}]});
  const passed={name:"value",status:"passed"},broken={name:"broken",status:"preexisting_failure",not_criterion:"failed_on_original"};
  const flaky={name:"flaky",status:"unverified",not_criterion:"flaky_on_original"};
  assert.equal(report.behaviorHeadline(made("checks_passed","passed",[passed])),"Configured behavior checks passed");
  // Before: the same words where a check the original itself fails had failed on both sides.
  assert.equal(report.behaviorHeadline(made("checks_passed","passed",[passed,broken])),
    "Configured behavior checks that are criteria passed (1 check is no criterion)");
  // A check counts once, wherever the report shows it: under a module, as a related check, or under none.
  assert.equal(report.behaviorHeadline(made("checks_passed","passed",[passed,broken],[broken,flaky],[flaky])),
    "Configured behavior checks that are criteria passed (2 checks are no criteria)");
  // A check judged by its exit status alone is a criterion in that.
  assert.equal(report.behaviorHeadline(made("checks_passed","passed",[passed,{name:"printed",status:"unverified",not_criterion:"unstable_output_on_original"}])),
    "Configured behavior checks passed");
  // So is one whose output on the original differs with the tree it runs in, and its card says that: the
  // output of such a check is the same in every run, so "differs from run to run" would be false of it.
  assert.equal(report.behaviorHeadline(made("checks_passed","passed",[passed,{name:"placed",status:"unverified",not_criterion:"tree_dependent_output"}])),
    "Configured behavior checks passed");
  assert.equal(report.notCriterion.tree_dependent_output,"by its exit status and cases: its output differs from the original's only where the original's own output differs with the tree it runs in");
  assert.match(report.notCriterion.unstable_output_on_original,/differs from run to run/);
  // Any other comparison is worded as it was.
  assert.equal(report.behaviorHeadline(made("unverified","passed",[passed,broken])),"Configured behavior acceptance passed");
  assert.equal(report.behaviorHeadline(made("regressed","not_established",[passed])),"Behavior acceptance not established");
  assert.equal(report.behaviorHeadline({summary:{},rewrite_progress:{}}),"Behavior acceptance not established");
});

test("the overall verification says how many retained checks were set aside for the scope, and that they are gaps",()=>{
  // Before: "Recorded checks passed" with "(2 checks are no criteria)" in the headline; only each check's own
  // card said that the original itself fails it once what the selection removes is taken out.
  const made=(direct=[],related=[],unattributed=[])=>({summary:{verification_status:"checks_passed",unattributed_checks:unattributed},
    rewrite_progress:{behavior_acceptance:"passed"},nodes:[{validation:{checks:direct,related_checks:related}},{validation:{checks:related}}]});
  const passed={name:"check-1",status:"passed"},flaky={name:"check-2",status:"unverified",not_criterion:"flaky_on_original"};
  const scoped=name=>({name,status:"unverified",not_criterion:"fails_in_scope_baseline"});
  // A report without such a check says nothing: a check that is no criterion for another reason is not one.
  for(const none of [made([passed]),made([passed,flaky],[flaky]),{summary:{}},{nodes:[{}],summary:{unattributed_checks:[null]}}])assert.equal(report.scopeAsideText(none),"");
  // It says what the delivered code's comparison showed, and nothing of what earlier candidates were asked.
  const one="1 retained check fails on the original itself once what the selection removes is taken out, and the delivered code fails it only as the original does there. "
    +"It is no criterion of this delivery and no passed check: it is a gap of it. Each such check is marked below with its result as it was observed.";
  assert.equal(report.scopeAsideText(made([passed,scoped("check-3")])),one);
  // Each check once, wherever the report shows it: under a module, as a related check, or under none.
  const two="2 retained checks fail on the original itself once what the selection removes is taken out, and the delivered code fails them only as the original does there. "
    +"They are no criteria of this delivery and no passed checks: they are gaps of it. Each such check is marked below with its result as it was observed.";
  assert.equal(report.scopeAsideText(made([passed,scoped("check-3"),flaky],[scoped("check-3"),scoped("check-4")],[scoped("check-4")])),two);
  // A count only: no name of a check is in the sentence.
  assert.doesNotMatch(report.scopeAsideText(made([scoped("tests/test_private.py::test_name")])),/test_private|test_name/);
  // The block the page puts under the overall verification: a heading and the sentence, or nothing at all.
  const make=(tag,text,className)=>({tag,text:text??null,className:className??null,children:[],dataset:{},append(...nodes){this.children.push(...nodes);}});
  assert.deepEqual(report.scopeAsideBlock(make,made([passed,scoped("check-3")])).map(node=>[node.tag,node.text]),
    [["strong","Set aside for the scope of this selection"],["p",one]]);
  assert.deepEqual(report.scopeAsideBlock(make,made([passed,flaky])),[]);
});

test("the replay's words say what it measured when no public test left acceptance",()=>{
  const group=(tests,passed,kept,regressed)=>({tests,original_passed:passed,candidate_passed:kept,regressed});
  const replay=(open,tied,again,more={})=>({status:"completed",summary:{public:open,coupled:tied,kept:again,set_aside:0,files:2,
    files_not_replayed:0,files_without_result:0,cases:{original:9,candidate:9},...more}});
  // A check that left whole: the public tests are the headline.
  const whole=report.replayText(replay(group(3,3,2,1),group(4,4,1,3),group(0,0,0,0)));
  assert.match(whole,/^Replayed after delivery on the original and on the delivered code \(2 test files, 9 cases run on the original and 9 on the delivered code\): of 3 public test functions that pass on the original, 2 pass on the delivered code and 1 do not\./);
  assert.match(whole,/Of 4 structure-coupled ones that pass on the original, 3 pass no more, which a rewrite is free to cause\./);
  assert.match(whole,/it changed no status and no author saw it\.$/);
  // The public tests were recovered: "of 0 public test functions ... 0 pass" read as "no difference found".
  const recovered=report.replayText(replay(group(0,0,0,0),group(1,1,1,0),group(4,3,2,1),{files:1,files_not_replayed:1}));
  assert.doesNotMatch(recovered,/of 0 public test functions/);
  assert.match(recovered,/no test function that uses only the public interface left acceptance, so this replay can show no behaviour difference\. What it measured is the structure-coupled tests\. Of 1 structure-coupled ones that pass on the original, 0 pass no more/);
  assert.match(recovered,/4 are acceptance criteria again: the job's own checks run them, and they are not counted here \(1 of them, run with a file they share with tests that left, pass no more there\)\./);
  assert.match(recovered,/1 test files hold no test that left and were not run\./);
  // Nothing left acceptance at all: nothing was replayed, and the words do not speak of a run.
  const none=report.replayText(replay(group(0,0,0,0),group(0,0,0,0),group(4,0,0,0),{files:0,files_not_replayed:2,cases:{original:0,candidate:0}}));
  assert.match(none,/^No test of these checks was replayed after delivery: none of them left acceptance\. 4 are acceptance criteria again/);
  assert.doesNotMatch(none,/Replayed after delivery on the original/);
  // The job's time ended on the second side: what was not run there is said, and is no difference.
  const cut=report.replayText(replay(group(3,3,0,0),group(4,4,1,1),group(0,0,0,0),{files_without_result:1}));
  assert.match(cut,/of 3 public test functions that pass on the original, 0 pass on the delivered code and 0 do not\. 3 more were not run on the delivered code \(their file's run ended without a result\), which says nothing of them\./);
  assert.match(cut,/Of 4 structure-coupled ones that pass on the original, 1 pass no more, which a rewrite is free to cause\. 2 more were not run on the delivered code/);
  const zero=group(0,0,0,0),of=(open,tied=zero,again=zero)=>({public:open,coupled:tied,kept:again});
  assert.match(report.moduleReplayText(of(group(3,3,1,0))),/1 pass on the delivered code and 0 do not\. 2 more were not run on the delivered code, which says nothing of them\.$/);
  assert.doesNotMatch(whole,/were not run on the delivered code/);
  assert.equal(report.replayText({status:"off"}),"The replay of these tests on the delivered code was switched off by the owner.");
  assert.equal(report.replayText(null),"");
  assert.match(report.moduleReplayText(of(group(3,3,2,1))),/of 3 public test functions of this module that pass on the original, 2 pass on the delivered code and 1 do not\./);
  assert.equal(report.moduleReplayText(of(zero)),
    "Replayed after delivery: no public test function of this module left acceptance, so the replay shows no behaviour difference for it.");
  // The public tests were recovered: a module said "none left" and nothing of what the replay ran of it.
  assert.equal(report.moduleReplayText(of(zero,group(2,2,1,1),{...group(5,4,3,1),replayed:4})),
    "Replayed after delivery: no public test function of this module left acceptance, so the replay shows no behaviour difference for it."
    +" Of 2 structure-coupled ones that pass on the original, 1 pass no more, which a rewrite is free to cause."
    +" 5 are acceptance criteria again: the job's own checks run them; of the 4 that ran here with a file they share with tests that left,"
    +" 4 pass on the original and 1 of those pass no more.");
  // Criteria again whose files hold no test that left were not run here: nothing is said of how they came out.
  assert.match(report.moduleReplayText(of(zero,zero,{...group(5,0,0,0),replayed:0})),/5 are acceptance criteria again: the job's own checks run them\.$/);
});

/* What a delivery with performance acceptance on publishes (performance_evidence.public); a job
   without the switch publishes no such object. */
const measured={status:"failed",tolerance_percent:20,repetitions:5,benchmarks:9,criteria:7,passed:5,slower:2,error:0,timed_out:0,
  inconclusive:0,widened:1,largest_slower_percent:43,place:"slurm",by_processor_time:0,capabilities:{core:{criteria:2,passed:1,slower:1,inconclusive:0}},
  not_criteria:{total:2,by_reason:{slowdown_not_detected:1,too_noisy:1}},leaves:{measured:4,without_criteria:2},
  repairs:{used:2,max:2},rolled_back_optimizations:0};

test("a report says what the performance acceptance measured against the original",()=>{
  assert.equal(report.performanceText(measured),
    "7 of 9 designed performance benchmarks were criteria (a timed one only after it noticed an artificial slowdown of its leaf). "
    +"Not criteria: 1 slowdown not detected, 1 too noisy. 4 selected leaves have a criterion and 2 have none, so nothing is claimed for those. "
    +"Against the original, 5 held its performance (a timed benchmark may run 20% slower), 2 did not, running slower than allowed or doing more counted work (the slowest by 43%). "
    +"For 1 benchmark the allowed difference was widened because two runs of the original differed by more than 20%. "
    +"Measured on a compute node, original and candidate in turns in one batch of up to 5 rounds. "
    +"The delivered code keeps the checked behavior and is slower than the owner allows: a gap of this delivery (performance_not_preserved), not a failure of the job. "
    +"2 of 2 allowed performance repairs were used.");
  assert.equal(report.modulePerformanceText(measured.capabilities.core),
    "2 performance benchmarks of this module were criteria: 1 held the original's performance, 1 did not (slower than allowed, more counted work, an error or the time limit) and 0 gave no conclusive measurement.");
  // Numbers of the project's own benchmark command that its owner says this module does the work of: said, with that it is only declared.
  const declared="of the project's own benchmark command, counted here because the command's owner names this module: declared, not verified.";
  // One of several criteria, several of them, and the module's one criterion: each in its number.
  assert.ok(report.modulePerformanceText({...measured.capabilities.core,unverified:1}).endsWith("gave no conclusive measurement. 1 of them is a number "+declared));
  assert.ok(report.modulePerformanceText({...measured.capabilities.core,unverified:2}).endsWith("gave no conclusive measurement. 2 of them are numbers "+declared));
  assert.ok(report.modulePerformanceText({criteria:3,passed:2,slower:1,inconclusive:0,unverified:3}).endsWith("gave no conclusive measurement. 3 of them are numbers "+declared));
  assert.ok(report.modulePerformanceText({criteria:1,passed:1,slower:0,inconclusive:0,unverified:1}).endsWith("gave no conclusive measurement. It is a number "+declared));
  for(const counts of [{...measured.capabilities.core,unverified:1},{...measured.capabilities.core,unverified:2},{criteria:1,passed:1,slower:0,inconclusive:0,unverified:1}])
    assert.doesNotMatch(report.modulePerformanceText(counts),/\b1 of them are|of it is|[02-9] of them is/,JSON.stringify(counts));
  for(const none of [0,undefined,null,"1",1.5])
    assert.ok(report.modulePerformanceText({...measured.capabilities.core,unverified:none}).endsWith("gave no conclusive measurement."),String(none));
});

test("the report's words follow every way a performance comparison can end",()=>{
  const all={...measured,benchmarks:7,not_criteria:{total:0,by_reason:{}},leaves:{measured:6,without_criteria:0},repairs:{used:0,max:2}};
  // Passed: no gap is named, and nothing is said of repairs that were not needed.
  assert.equal(report.performanceText({...all,status:"passed",passed:7,slower:0,widened:0,largest_slower_percent:null,place:"local"}),
    "7 of 7 designed performance benchmarks were criteria (a timed one only after it noticed an artificial slowdown of its leaf). "
    +"Against the original, 7 held its performance (a timed benchmark may run 20% slower). "
    +"Measured where the job ran, original and candidate in turns in one batch of up to 5 rounds.");
  // Criteria that could not run fail the comparison too; an inconclusive one claims nothing.
  const failed=report.performanceText({...all,passed:4,slower:1,error:1,timed_out:1,largest_slower_percent:null,widened:0,place:"worker"});
  assert.match(failed,/4 held its performance \(a timed benchmark may run 20% slower\), 1 did not, running slower than allowed or doing more counted work, 1 raised an error on the delivered code, 1 did not finish within the time limit\. Measured in the job's own process,/);
  const unsure=report.performanceText({...all,status:"inconclusive",passed:6,slower:0,inconclusive:1,widened:0,largest_slower_percent:null,place:"elsewhere",rolled_back_optimizations:1});
  assert.match(unsure,/6 held its performance \(a timed benchmark may run 20% slower\), 1 gave no conclusive measurement\. Original and candidate were measured in turns in one batch of up to 5 rounds\. The measurement decided nothing for the inconclusive benchmarks, so this report does not claim that performance is preserved\. 1 optimization was undone because a benchmark that had passed failed after it\.$/);
  assert.doesNotMatch(unsure,/not a failure of the job/);
  // A record that names no place measured nothing in a batch (its criteria are count tests alone): no word of turns or rounds.
  const counted=report.performanceText({...all,status:"passed",passed:7,slower:0,widened:0,largest_slower_percent:null,place:null});
  assert.match(counted,/7 held its performance \(a timed benchmark may run 20% slower\)\. Nothing was timed: the criteria are tests that count work, read from the behavior comparison of the delivered code\.$/);
  assert.doesNotMatch(counted,/in turns|rounds/);
  // Nothing was measured: said as that, never as a pass.
  assert.equal(report.performanceText({status:"no_criteria",tolerance_percent:20,repetitions:5,benchmarks:2,criteria:0,
      not_criteria:{total:2,by_reason:{too_noisy:2}},leaves:{measured:0,without_criteria:3},repairs:{used:0,max:2},rolled_back_optimizations:0}),
    "0 of 2 designed performance benchmarks were criteria (a timed one only after it noticed an artificial slowdown of its leaf). Not criteria: 2 too noisy. "
    +"0 selected leaves have a criterion and 3 have none, so nothing is claimed for those. Nothing was measured, so this report claims nothing about performance.");
  assert.equal(report.performanceText({status:"no_criteria",benchmarks:0,criteria:0}),
    "No performance benchmark was designed for the selected leaves. Nothing was measured, so this report claims nothing about performance.");
  assert.match(report.performanceText({...measured,status:"not_measured",reason:"behavior_acceptance_pending"}),
    /No comparison with the original is bound to the delivered code \(behavior acceptance pending\), so this report claims nothing about performance\. 2 of 2 allowed performance repairs were used\.$/);
  // A job whose design of the benchmarks stopped: none was designed, which is another thing than "none was accepted"
  // or "none became a criterion", and the report says which.
  const owed=[{id:"claim-1",status:"not_measured",reason:"design_not_run",device:"cpu",gpus:0,capability:"core",measures:"One step.",
    source:{file:"README.md",line:3,quote:"It trains fast"}}];
  assert.equal(report.performanceText({status:"not_measured",reason:"design_not_run",scope:"declared",claims:owed,benchmarks:0,criteria:0,
      tolerance_percent:20,repetitions:5,repairs:{used:0,max:2}}),
    "The project declares 1 performance claim: 0 have a frozen benchmark and 1 has none. The design of the job's benchmarks did not "
    +"run to its end. Nothing was measured, so this report claims nothing about performance.");
  // The sentence goes by the claims, not by the reason of the delivered candidate's record: a job whose design
  // stopped and whose candidate was never accepted has another reason there, or none.
  for (const reason of ["behavior_acceptance_pending","size_not_measured",undefined]) {
    const said=report.performanceText({status:"not_measured",...(reason?{reason}:{}),scope:"declared",claims:owed,benchmarks:0,criteria:0,
      tolerance_percent:20,repetitions:5,repairs:{used:0,max:2}});
    assert.match(said,/and 1 has none\. The design of the job's benchmarks did not run to its end\. No comparison with the original is bound/,String(reason));
    assert.doesNotMatch(said,/was accepted/,String(reason));
  }
  assert.match(report.performanceText({status:"no_criteria",scope:"declared",claims:[{...owed[0],reason:"designer_declined"}],benchmarks:0,
      criteria:0,tolerance_percent:20,repetitions:5,repairs:{used:0,max:2}}),
    /No benchmark designed for them was accepted\. Nothing was measured, so this report claims nothing about performance\.$/);
});

test("a report says for how many criteria the processor time decided, and what that leaves unjudged",()=>{
  // Where a machine holds processes up, the seconds of equal code differ by more than the tolerance and the
  // processor time decides a timed benchmark: the delivered code is then not held to the time it waits.
  const words=report.performanceText({...measured,by_processor_time:2});
  assert.match(words,/in one batch of up to 5 rounds\. For 2 timed criteria the seconds of equal code varied more than 20% on that machine, so the processor time decided them: there the delivered code is not held to the time it waits \(a sleep, a lock, the network, a child process\)\. The delivered code keeps the checked behavior/);
  assert.match(report.performanceText({...measured,status:"passed",passed:7,slower:0,by_processor_time:1}),
    /For 1 timed criterion the seconds of equal code varied more than 20% on that machine, so the processor time decided it: there the delivered code is not held/);
});

test("a report whose comparison the seconds decided says nothing of the processor time",()=>{
  const {by_processor_time,...older}=measured;
  for(const summary of [measured,older,{...measured,by_processor_time:null}])assert.doesNotMatch(report.performanceText(summary),/processor/);
  assert.equal(report.performanceText(older),report.performanceText(measured));
  // Nothing was measured: no clock decided anything.
  assert.doesNotMatch(report.performanceText({...measured,status:"not_measured",reason:"no_contract",by_processor_time:3}),/processor/);
});

/* A job measures what the project itself declares (scope "declared", the default): its summary lists the
   project's claims (performance_evidence.claim_rows), and a project that declares none says not_declared.
   A row's status "measured" says that a benchmark of the claim is frozen (timed on the original when the
   contract was frozen); its `compared` says whether the delivered code was measured against it. */
const claimed=[
  {id:"parse-speed",device:"cpu",status:"measured",compared:true,gpus:0,outcome:"passed",capability:"core",kind:"statement",criteria:2,
    source:{file:"README.md",line:21,quote:"Parses a million rows in under a second"},measures:"Parsing a large table."},
  {id:"train-speed",device:"gpu",status:"measured",compared:true,gpus:1,outcome:"slower",capability:"train",kind:"statement",criteria:1,claimed_gpus:8,
    source:{file:"docs/speed.md",line:7,quote:"Trains in two hours on 8 GPUs"},measures:"One training step."},
  {id:"tokenize",device:"cpu",status:"measured",compared:true,gpus:0,reason:"slowdown_not_detected",capability:"text",kind:"benchmark",criteria:0,
    source:{file:"benchmarks/run.py",line:3},measures:"Tokenizing a corpus."},
  {id:"eval-speed",device:"gpu",status:"not_measured",gpus:0,reason:"no_gpu_available",capability:"eval",kind:"statement",claimed_gpus:2,
    source:{file:"README.md",line:30,quote:"Evaluation is fast"},measures:"One evaluation pass."}];
const declared={...measured,scope:"declared",claims:claimed,gpu_models:["Model A 80GB"],benchmarks:4,criteria:3,passed:2,slower:1,widened:0,
  not_criteria:{total:1,by_reason:{slowdown_not_detected:1}},leaves:{measured:2,without_criteria:1},repairs:{used:0,max:2}};
const undeclared={status:"not_declared",scope:"declared",claims:[],tolerance_percent:20,repetitions:5,benchmarks:0,criteria:0,
  not_criteria:{total:0,by_reason:{}},leaves:{measured:0,without_criteria:0},repairs:{used:0,max:2},rolled_back_optimizations:0};
// The page's element factory, as plain objects: what a block holds, each text as text.
const element=(tag,text,className)=>({tag,text:text??null,className:className??null,children:[],dataset:{},append(...nodes){this.children.push(...nodes);}});
// What a report says of a delivery whose gap is that something was owed a measurement and none decided (its summary's ``gap``).
const notMeasuredGap="What was to be measured against the delivered code was not measured, or its measurement decided nothing: "
  +"a gap of this delivery (performance_not_measured), not a failure of the job.";

/* The project's own benchmark commands (command claims) of a delivery's summary (performance_evidence.command_rows),
   here of a record of the command claims alone: the delivered code's behavior comparison left gaps. */
const speed={id:"perf-1",name:"tokens_per_second",direction:"higher",criterion:true,tolerance_percent:10,max_spread_percent:5};
const commandClaims=[
  {id:"text-speed",status:"measured",compared:true,gpus:1,repeats:3,criteria:2,outcome:"error",measures:"Tokens per second of the text benchmark.",
    numbers:[{...speed,status:"passed",original:100.5,candidate:98.25,slower_percent:2.3,spread_percent:1.49},
      {id:"perf-2",name:"peak_memory",direction:"lower",criterion:true,memory:true,tolerance_percent:5,max_spread_percent:2.5,status:"error",reason:"number_not_found"},
      {id:"perf-3",name:"first_token_ms",direction:"lower",criterion:false,reason:"not_stable",tolerance_percent:5,max_spread_percent:2.5,
        status:"measured",original:6.19,candidate:5.5,slower_percent:-11.1,spread_percent:8.89}]},
  {id:"video-speed",status:"measured",compared:false,uncompared:"no_gpu_available",gpus:2,repeats:3,criteria:1,
    numbers:[{id:"perf-4",name:"frames_per_second",direction:"higher",criterion:true,tolerance_percent:10,max_spread_percent:5,original:16.4,spread_percent:0.7}]},
  {id:"train-speed",status:"not_measured",reason:"fails_on_original",gpus:8,repeats:3,criteria:0,
    numbers:[{id:"perf-5",name:"steps_per_second",direction:"higher",criterion:false,reason:"fails_on_original"}]}];
const labelled={status:"inconclusive",behavior:"not_fully_verified",scope:"declared",claims:[],commands:commandClaims,gpu_models:["Model A 80GB"],
  tolerance_percent:20,repetitions:5,benchmarks:5,criteria:3,passed:1,slower:0,error:1,timed_out:0,inconclusive:1,widened:0,
  largest_slower_percent:null,place:"slurm",by_processor_time:0,capabilities:{},not_criteria:{total:2,by_reason:{not_stable:1,fails_on_original:1}},
  leaves:{measured:0,without_criteria:0},repairs:{used:0,max:2},rolled_back_optimizations:0};

test("a report lists the project's own benchmark commands number by number and never calls a record of them alone preserved",()=>{
  // The review's E-1: the report site showed nothing of the command claims, and wrote "preserved" for a record of
  // them alone that passed. Such a record is information: its status is inconclusive, and the page says why.
  assert.equal(report.performanceLabels[labelled.status],"not established");
  assert.equal(report.performanceText(labelled),
    "The project's own benchmark commands: 3 command claims with 5 numbers, 3 of them criteria (a number is one only when the original's "
    +"repeats of the command are steady); each is listed below with the figures of both sides. "
    +"Against the original, 1 held its performance (a timed benchmark may run 20% slower), 1 raised an error on the delivered code, "
    +"1 gave no conclusive measurement. "
    +"Measured on a compute node, original and candidate in turns in one batch of up to 5 rounds. "
    +"The claims measured with a GPU ran in a batch of their own, on Model A 80GB. "
    +"Only the project's own benchmark commands were measured, on code whose behavior was not fully verified: their figures are "
    +"information, and this report does not claim that performance is preserved.");
  assert.doesNotMatch(report.performanceText(labelled),/designed performance benchmark|decided nothing for the inconclusive|not a failure of the job/);
  const table=report.performanceCommandsBlock(element,labelled);
  assert.deepEqual([table.tag,table.id,table.className],["table","report-performance-commands","effort-table claims-table"]);
  assert.deepEqual(table.children[0].children[0].children.map(cell=>cell.text),
    ["Command claim","What is measured","Number","Original","Delivered code","Result"]);
  assert.deepEqual(table.children[1].children.map(row=>row.children.map(cell=>cell.text)),[
    ["text-speed","Tokens per second of the text benchmark.","tokens_per_second (higher is better)","100.5","98.25",
      "within the allowed difference; 2.3% worse (allowed 10%)"],
    ["text-speed","Tokens per second of the text benchmark.","peak_memory (lower is better)","—","—",
      "the measurement failed on the delivered code: number not found"],
    ["text-speed","Tokens per second of the text benchmark.","first_token_ms (lower is better)","6.19","5.5","no criterion: not stable; 11.1% better"],
    ["video-speed","—","frames_per_second (higher is better)","16.4","—","the delivered code was not measured against it: no gpu available"],
    ["train-speed","—","—","—","—","not measured: fails on original"]]);
  assert.deepEqual(table.children[1].children.map(row=>row.dataset.claim),["text-speed","text-speed","text-speed","video-speed","train-speed"]);
  // A verified comparison of the same claims that passed is judged as every comparison: preserved, with no such sentence.
  const verified={...labelled,status:"passed",passed:3,error:0,inconclusive:0};
  delete verified.behavior;
  assert.equal(report.performanceLabels[verified.status],"preserved");
  assert.doesNotMatch(report.performanceText(verified),/not fully verified/);
  // Beside designed benchmarks the command claims' numbers are not counted as designed ones.
  assert.match(report.performanceText({...verified,benchmarks:9,criteria:6,not_criteria:{total:0,by_reason:{}},claims:undefined,scope:"leaves"}),
    /^3 of 4 designed performance benchmarks were criteria \(a timed one only after it noticed an artificial slowdown of its leaf\)\. The project's own benchmark commands: 3 command claims/);
  // A summary without command claims has no such table and no such sentence; a row that names no claim is not shown.
  for(const none of [measured,declared,{...labelled,commands:undefined},{...labelled,commands:"text-speed"},{...labelled,commands:[null,{id:7},{id:"Not An Id"}]},
    {...labelled,status:"not_declared"}])assert.equal(report.performanceCommandsBlock(element,none),null);
  assert.doesNotMatch(report.performanceText(measured),/benchmark commands/);
});

test("a report of a job that measures what the project declares counts the claims and lists each with its source and how it ended",()=>{
  assert.equal(report.performanceText(declared),
    "The project declares 4 performance claims: 3 measured on the delivered code (1 with a GPU, 1 deciding nothing) and 1 with no benchmark. "
    +"3 of 4 benchmarks designed for them were criteria (one only after it noticed an artificial slowdown of its claim's capability). "
    +"Not criteria: 1 slowdown not detected. "
    +"Against the original, 2 held its performance (a timed benchmark may run 20% slower), 1 did not, running slower than allowed or doing more counted work (the slowest by 43%). "
    +"Measured on a compute node, original and candidate in turns in one batch of up to 5 rounds. "
    +"The claims measured with a GPU ran in a batch of their own, on Model A 80GB. "
    +"The delivered code keeps the checked behavior and is slower than the owner allows: a gap of this delivery (performance_not_preserved), not a failure of the job.");
  // What has no criterion is said claim by claim: nothing is said of leaves, which such a job does not measure.
  assert.doesNotMatch(report.performanceText(declared),/lea(f|ves)/);
  const table=report.performanceClaimsBlock(element,declared);
  assert.deepEqual([table.tag,table.id,table.className],["table","report-performance-claims","effort-table claims-table"]);
  assert.deepEqual(table.children[0].children[0].children.map(cell=>cell.text),["Claim","The project's words","What is measured","Measurement"]);
  const rows=table.children[1].children;
  assert.deepEqual(rows.map(row=>row.children.map(cell=>cell.text)),[
    ["parse-speed","“Parses a million rows in under a second” (README.md, line 21)","Parsing a large table.",
      "measured on CPU with 0 GPUs: held its performance"],
    ["train-speed","“Trains in two hours on 8 GPUs” (docs/speed.md, line 7)","One training step.",
      "measured on GPU with 1 GPU — the project names 8: slower than allowed"],
    ["tokenize","benchmarks/run.py, line 3","Tokenizing a corpus.",
      "measured on CPU with 0 GPUs, decides nothing: its benchmark did not get slower when its capability was made slower"],
    ["eval-speed","“Evaluation is fast” (README.md, line 30)","One evaluation pass.","not measured: it runs on a GPU and none could be had"]]);
  assert.deepEqual(rows.map(row=>row.dataset.claim),["parse-speed","train-speed","tokenize","eval-speed"]);
  assert.equal(rows[0].children[3].dataset.label,"Measurement");
  // With every claim measured and deciding, and none on a GPU, the first sentence says that and no more.
  const plain=report.performanceText({...declared,status:"passed",passed:3,slower:0,largest_slower_percent:null,gpu_models:undefined,
    claims:[claimed[0]],benchmarks:1,criteria:1,not_criteria:{total:0,by_reason:{}}});
  assert.match(plain,/^The project declares 1 performance claim: 1 measured on the delivered code\. 1 of 1 benchmark designed for them was a criterion \(one only/);
  assert.doesNotMatch(plain,/GPU/);
  // No benchmark of any claim was accepted: said of the claims.
  assert.match(report.performanceText({...declared,status:"no_criteria",benchmarks:0,criteria:0,claims:[claimed[3]]}),
    /^The project declares 1 performance claim: 0 have a frozen benchmark and 1 has none\. No benchmark designed for them was accepted\. Nothing was measured, so this report claims nothing about performance\.$/);
  // The delivery says that none of the claims was owed a measurement (its gap is null): no gap, said so. A delivery
  // that names the gap of what was not measured, and one from before deliveries said their gap, read as they did.
  const unowed="None of the project's performance claims was to be measured against the delivered code (each is listed with its reason): no gap of this delivery, and this report claims nothing about performance.";
  for(const status of ["no_criteria","not_measured"])
    assert.ok(report.performanceText({...declared,status,gap:null,benchmarks:0,criteria:0,claims:[claimed[3]]}).endsWith(unowed),status);
  assert.ok(report.performanceText({...declared,status:"no_criteria",gap:"performance_not_measured",benchmarks:0,criteria:0,claims:[claimed[3]]})
    .endsWith("Nothing was measured, so this report claims nothing about performance. "+notMeasuredGap));
  assert.ok(report.performanceText({...declared,status:"no_criteria",benchmarks:0,criteria:0,claims:[claimed[3]]})
    .endsWith("has none. No benchmark designed for them was accepted. Nothing was measured, so this report claims nothing about performance."));
  // The two reasons of a claim that names a command claim have words like every other.
  assert.equal(report.claimReasonText("command_not_measured"),"the command claim it names was not measured on the original");
  assert.equal(report.performanceAcceptance.not_applicable,"No performance claim to measure");
  assert.equal(report.claimReasonText("command_without_criterion"),"no number of the command claim it names is a criterion");
});

test("a claim with a frozen benchmark that the delivered code was not measured against is never said to be measured",()=>{
  // The delivery's comparison ran for the claims of the processor and could get no GPU: the claim of the GPU has a
  // benchmark, timed on the original when the contract was frozen, and nothing was measured on the delivered code.
  const left={...claimed[1],compared:false,gpus:0,uncompared:"no_gpu_available"};delete left.outcome;
  const frozen="benchmark frozen on GPU (timed on the original when the contract was frozen); the delivered code was not measured against it";
  const said=report.claimResultText;
  assert.equal(said(left),frozen+": no GPU could be had");
  // Without a reason; with another reason of the list, in its words; with one the page has no words for; with none that is a code.
  assert.equal(said({...left,uncompared:undefined}),frozen);
  assert.equal(said({...left,uncompared:"export_unavailable"}),frozen+": a tree could not be exported to measure it");
  assert.equal(said({...left,uncompared:"a_reason_of_tomorrow"}),frozen+": a reason of tomorrow");
  for(const none of [null,7,"Not A Code","pkg/secret.py"])assert.equal(said({...left,uncompared:none}),frozen,JSON.stringify(none));
  assert.equal(said({...left,device:"cpu",uncompared:undefined}),frozen.replace("GPU","CPU"));
  // One without a criterion decides nothing either way, and says why.
  assert.equal(said({...claimed[2],compared:false,uncompared:"budget_exhausted"}),
    frozen.replace("GPU","CPU")+": the job's time ran out before it was measured; decides nothing: its benchmark did not get slower when its capability was made slower");
  // A row from before rows said whether they were compared: measured where it has an outcome, else not compared.
  const {compared:first,...older}=claimed[1],{outcome,...silent}=older,{compared:second,...idle}=claimed[2];
  assert.equal(said(older),"measured on GPU with 1 GPU — the project names 8: slower than allowed");
  assert.equal(said(silent),frozen);
  assert.equal(said(idle),frozen.replace("GPU","CPU")+"; decides nothing: its benchmark did not get slower when its capability was made slower");
  // A row that says it was not compared is not, whatever stands beside it; nor one whose `compared` is no true.
  for(const row of [{...claimed[1],compared:false},{...claimed[1],compared:"yes"},{...claimed[1],compared:1},{...claimed[1],compared:null}])
    assert.equal(said(row),frozen,JSON.stringify(row.compared));
  // Nothing of it says "measured on", a number of GPUs or the number the project names: none was used.
  for(const row of [left,silent,idle,{...left,claimed_gpus:8,gpus:1}])assert.doesNotMatch(said(row),/measured on|\d+ GPUs?|names \d|\d/);
  // The sentences count the three apart: measured on the delivered code, frozen and not measured on it, no benchmark.
  const mixed={...declared,claims:[claimed[0],left,claimed[2],claimed[3],silent]};
  assert.match(report.performanceText(mixed),/^The project declares 5 performance claims: 2 measured on the delivered code \(1 deciding nothing\), 2 with a frozen benchmark that was not measured on the delivered code and 1 with no benchmark\. /);
  assert.match(report.performanceText({...declared,claims:[left,silent]}),
    /^The project declares 2 performance claims: 0 measured on the delivered code and 2 with a frozen benchmark that was not measured on the delivered code\. /);
  // Where no comparison ran nothing was measured on the delivered code, whatever the rows say: only how many
  // claims have a frozen benchmark and how many have none.
  for(const status of ["not_measured","no_criteria"]) {
    const words=report.performanceText({...declared,status,reason:"no_contract",claims:[...claimed,left]});
    assert.match(words,/^The project declares 5 performance claims: 4 have a frozen benchmark and 1 has none\. /,status);
    assert.doesNotMatch(words.split(". ")[0],/measured|GPU|deciding/,status);
  }
  assert.match(report.performanceText({...declared,status:"not_measured",claims:[claimed[0]]}),/^The project declares 1 performance claim: 1 has a frozen benchmark and 0 have none\. /);
  // The table says the same of each row.
  const rows=report.performanceClaimsBlock(element,mixed).children[1].children.map(row=>row.children[3].text);
  assert.deepEqual(rows,["measured on CPU with 0 GPUs: held its performance",frozen+": no GPU could be had",
    "measured on CPU with 0 GPUs, decides nothing: its benchmark did not get slower when its capability was made slower",
    "not measured: it runs on a GPU and none could be had",frozen]);
});

test("a report says the language of the benchmark files that are not Python's",()=>{
  // The counts by language among the sentences of a comparison, and a claim's language after how it ended.
  const words=report.performanceText({...measured,languages:{node:3,cpp:1}});
  assert.match(words,/ Benchmarks written in JavaScript or TypeScript \(3\), C or C\+\+ \(1\)\./);
  for(const languages of [undefined,null,{},"node",["node"],{klingon:2},{node:0},{node:"3"},{constructor:1}])
    assert.equal(report.performanceText({...measured,languages}),report.performanceText(measured),JSON.stringify(languages));
  const said=report.claimResultText;
  const timed={id:"claim-1",device:"cpu",status:"measured",compared:true,gpus:0,criteria:1,outcome:"passed"};
  assert.equal(said({...timed,language:"node"}),"measured on CPU with 0 GPUs: held its performance; benchmark in JavaScript or TypeScript");
  assert.equal(said({...timed,language:"rust"}),"measured on CPU with 0 GPUs: held its performance; benchmark in Rust");
  for(const language of [undefined,null,7,"klingon","toString",["node"]])
    assert.equal(said({...timed,language}),"measured on CPU with 0 GPUs: held its performance",JSON.stringify(language));
  // A claim that has no benchmark names no language, whatever its row holds.
  assert.equal(said({id:"claim-1",status:"not_measured",reason:"no_node_test_runner",language:"node"}),
    "not measured: the job has no vitest or Jest command to run a benchmark of its capability");
  assert.deepEqual(Object.keys(report.benchmarkLanguages),["python","node","cpp","rust","go"]);
});

test("every way a claim of the project can end has its words",()=>{
  const said=report.claimResultText;
  const timed={id:"claim-1",device:"gpu",status:"measured",compared:true,gpus:1,criteria:1,claimed_gpus:8};
  // Measured: the device, the GPUs the measurement used (one at most) against the number the project names, and the outcome.
  assert.deepEqual(["passed","slower","error","timed_out","inconclusive"].map(outcome=>said({...timed,outcome})),[
    "measured on GPU with 1 GPU — the project names 8: held its performance",
    "measured on GPU with 1 GPU — the project names 8: slower than allowed",
    "measured on GPU with 1 GPU — the project names 8: raised an error on the delivered code",
    "measured on GPU with 1 GPU — the project names 8: did not finish within the time limit",
    "measured on GPU with 1 GPU — the project names 8: no conclusive measurement"]);
  assert.equal(said({id:"claim-1",device:"cpu",status:"measured",compared:true,gpus:0,criteria:1,outcome:"passed"}),"measured on CPU with 0 GPUs: held its performance");
  // A claim without a criterion was measured and decides nothing.
  assert.equal(said({...timed,criteria:0,reason:"too_noisy"}),
    "measured on GPU with 1 GPU — the project names 8, decides nothing: two runs of the original differed too much on its benchmark");
  assert.equal(said({...timed,criteria:0}),"measured on GPU with 1 GPU — the project names 8, decides nothing");
  // Not measured, with why; a reason the page has no words for is shown with spaces, and one that is no code is not shown.
  assert.equal(said({id:"claim-1",device:"gpu",status:"not_measured",gpus:0,reason:"beyond_max_benchmarks",claimed_gpus:8}),
    "not measured: the job already had as many benchmarks as its owner allows");
  assert.equal(said({id:"claim-1",status:"not_measured",reason:"a_reason_of_tomorrow"}),"not measured: a reason of tomorrow");
  for(const reason of [undefined,null,7,"Not A Code","pkg/secret.py","<b>bold</b>"])
    assert.equal(said({id:"claim-1",status:"not_measured",reason}),"not measured",JSON.stringify(reason));
  // An outcome that is none, or beside a claim that was not measured, is not read; nor a number of GPUs that is none.
  assert.equal(said({...timed,outcome:"faster"}),"measured on GPU with 1 GPU — the project names 8");
  assert.equal(said({id:"claim-1",status:"not_measured",outcome:"passed",reason:"too_slow"}),"not measured: its benchmark takes too long on the original");
  assert.equal(said({...timed,gpus:8,claimed_gpus:"8",outcome:"passed"}),"measured on GPU with 0 GPUs: held its performance");
  // Every code has words of its own, a few and plain: none is the code read aloud.
  for(const [code,words] of Object.entries(report.claimReasons)) {
    assert.equal(report.claimReasonText(code),words,code);
    assert.notEqual(words,code.replaceAll("_"," "),code);
    assert.match(words,/^[a-z][A-Za-z ]{10,80}$/,code);
  }
  // Where a claim stands: the quoted words with the file and the line, or what there is of them.
  const source=report.claimSourceText;
  assert.equal(source(claimed[0]),"“Parses a million rows in under a second” (README.md, line 21)");
  assert.equal(source({source:{quote:"It is fast"}}),"“It is fast”");
  assert.equal(source({source:{file:"README.md"}}),"README.md");
  assert.equal(source({source:{file:"README.md",line:"21",quote:7}}),"README.md");
  for(const none of [{},{source:null},{source:"README.md"},undefined])assert.equal(source(none),"",JSON.stringify(none));
});

/* What a delivery's summary says of its gap of performance (``gap``: null, or the name of one of the two gaps;
   performance_evidence.gap), and what each claim's row says of how the job measures it (``way``, with the ``command``
   claim it names) and of whether it was owed no measurement (``excused``: the plan said before the job was submitted
   that it would not be measured, for a reason that excuses it). A summary from before has none of these keys. */
const unmeasuredClaims=[
  {id:"declined-claim",device:"cpu",status:"not_measured",way:"designed",gpus:0,reason:"designer_declined",capability:"core",kind:"statement",
    source:{file:"README.md",line:14,quote:"It is fast"},measures:"One step."},
  {id:"kept-claim",device:"cpu",status:"not_measured",way:"none",excused:true,gpus:0,reason:"kept_as_original",capability:"kept",kind:"statement",
    source:{file:"README.md",line:11,quote:"It stays fast"},measures:"Another step."}];
const unmeasured={status:"no_criteria",gap:"performance_not_measured",scope:"declared",claims:unmeasuredClaims,tolerance_percent:20,repetitions:5,
  benchmarks:0,criteria:0,not_criteria:{total:0,by_reason:{}},leaves:{measured:0,without_criteria:0},repairs:{used:0,max:2},rolled_back_optimizations:0};

test("a report says of a delivery whose gap is what was not measured that it is a gap of the delivery, where it is",()=>{
  /* Before, such a report ended "Nothing was measured, so this report claims nothing about performance" and never
     said that the delivery has a gap for it: the words of a delivery that owed nothing and those of one that owes
     a measurement differed in nothing. */
  assert.equal(report.performanceText(unmeasured),
    "The project declares 2 performance claims: 0 have a frozen benchmark and 2 have none. No benchmark designed for them was accepted. "
    +"Nothing was measured, so this report claims nothing about performance. "+notMeasuredGap);
  // So whichever way nothing decided: no record bound, a design that stopped, a comparison that was inconclusive,
  // and one of the project's commands alone on code whose behavior has gaps.
  const ran={...declared,status:"inconclusive",passed:2,slower:0,inconclusive:1,largest_slower_percent:null,gap:"performance_not_measured"};
  for(const [summary,before] of [
    [{...unmeasured,status:"not_measured"},"No comparison with the original is bound to the delivered code, so this report claims nothing about performance. "],
    [{...unmeasured,status:"not_measured",reason:"design_not_run"},"Nothing was measured, so this report claims nothing about performance. "],
    [ran,"The measurement decided nothing for the inconclusive benchmarks, so this report does not claim that performance is preserved. "],
    [{...labelled,gap:"performance_not_measured"},"their figures are information, and this report does not claim that performance is preserved. "]])
    assert.ok(report.performanceText(summary).endsWith(before+notMeasuredGap),JSON.stringify([summary.status,summary.reason]));
  // What the job spent follows it, as it follows every other sentence.
  assert.ok(report.performanceText({...unmeasured,repairs:{used:1,max:2}}).endsWith(notMeasuredGap+" 1 of 2 allowed performance repairs were used."));
  // Said once, and only of that gap: not of a delivery that owed nothing, of one that is slower, of one that passed,
  // nor of a summary that names no gap or something that is none.
  assert.equal(report.performanceText(unmeasured).split("a gap of this delivery").length,2);
  for(const summary of [{...unmeasured,gap:null},{...unmeasured,gap:undefined},{...unmeasured,gap:"performance_not_preserved"},
    {...unmeasured,gap:true},{...unmeasured,gap:"Performance not measured"},{...declared,gap:"performance_not_preserved"},
    {...declared,status:"passed",passed:3,slower:0,gap:null}])
    assert.doesNotMatch(report.performanceText(summary),/performance_not_measured|was to be measured against the delivered code was not/,JSON.stringify(summary.gap));
  // The gap of criteria that failed keeps its own sentence, alone.
  assert.match(report.performanceText({...declared,gap:"performance_not_preserved"}),/a gap of this delivery \(performance_not_preserved\), not a failure of the job\.$/);
});

test("a claim's row says how the job measures it, and tells a claim that was owed no measurement from one the delivery owes",()=>{
  /* Before, a claim measured by the project's own command read exactly like one measured by a designed benchmark,
     a claim whose command was not measured did not name the command, and two claims with one reason, one the plan
     left before the job was submitted and one the delivery owes, read the same. */
  const said=report.claimResultText;
  const timed={id:"claim-1",device:"cpu",status:"measured",compared:true,gpus:0,criteria:1,outcome:"passed"};
  // Measured on the delivered code: by a designed benchmark, or by the command claim the row names.
  assert.equal(said({...timed,way:"designed"}),"measured by a designed benchmark on CPU with 0 GPUs: held its performance");
  assert.equal(said({...timed,way:"command",command:"llama-bench"}),"measured by the project's command llama-bench on CPU with 0 GPUs: held its performance");
  assert.equal(said({...timed,device:"gpu",gpus:1,claimed_gpus:8,way:"designed",outcome:"slower"}),
    "measured by a designed benchmark on GPU with 1 GPU — the project names 8: slower than allowed");
  assert.equal(said({...timed,way:"command",command:"llama-bench",criteria:0,outcome:undefined,reason:"command_without_criterion"}),
    "measured by the project's command llama-bench on CPU with 0 GPUs, decides nothing: no number of the command claim it names is a criterion");
  // A benchmark is frozen and the delivered code was not measured against it: what is frozen is named the same way.
  const {outcome,...silent}=timed,left={...silent,compared:false,uncompared:"no_gpu_available"};
  const against=" frozen on CPU (timed on the original when the contract was frozen); the delivered code was not measured against it: no GPU could be had";
  assert.equal(said({...left,way:"designed"}),"designed benchmark"+against);
  assert.equal(said({...left,way:"command",command:"llama-bench"}),"the project's command llama-bench"+against);
  // Not measured. Owed nothing: the plan said so before the job was submitted (the row's ``excused``).
  const none={id:"claim-1",device:"cpu",status:"not_measured",gpus:0,reason:"capability_not_selected"};
  const why=": its capability is not a selected leaf of this job";
  assert.equal(said({...none,way:"none",excused:true}),"not measured, said before the job was submitted"+why);
  // Owed: it was to be measured, by what its way names. The same reason, another claim.
  assert.equal(said({...none,way:"designed"}),"not measured, though it was to be measured by a designed benchmark"+why);
  // A claim whose command was not measured names the command.
  assert.equal(said({...none,way:"command",command:"llama-bench",reason:"command_not_measured"}),
    "not measured, though it was to be measured by the project's command llama-bench: the command claim it names was not measured on the original");
  // One the plan left for a reason that excuses nothing is owed as well, and names no way to measure it.
  assert.equal(said({...none,way:"none",reason:"internal_capability"}),
    "not measured, though it was to be measured: its capability is internal and reached only through others");
  assert.equal(said({...none,way:"none",reason:"capability_questioned"}),
    "not measured, though it was to be measured: the capability it names is not the one its own source reaches");
  // Without a reason each says its clause alone.
  assert.equal(said({...none,way:"none",excused:true,reason:undefined}),"not measured, said before the job was submitted");
  assert.equal(said({...none,way:"designed",reason:undefined}),"not measured, though it was to be measured by a designed benchmark");
  // Only the row's own ``excused`` excuses, and only true: the page judges no reason by itself.
  for(const excused of [undefined,false,"yes",1,null])
    assert.equal(said({...none,way:"none",excused}),"not measured, though it was to be measured"+why,String(excused));
  assert.equal(said({...none,way:"designed",excused:true}),"not measured, said before the job was submitted"+why);
  // A way that is none of the three is not read, nor a command that has not a claim's id: the words it always had,
  // and for a claim that is not measured and says the way "command", that it was to be measured, naming nothing.
  for(const row of [{way:"elsewhere"},{way:"command"},{way:"command",command:"Not An Id"},{way:"command",command:7},{way:"none"},{command:"llama-bench"}])
    assert.equal(said({...timed,...row}),"measured on CPU with 0 GPUs: held its performance",JSON.stringify(row));
  assert.equal(said({...left,way:"command",command:"<b>bold</b>"}),"benchmark"+against);
  assert.equal(said({...none,way:"command",command:"pkg/secret.py"}),"not measured, though it was to be measured"+why);
  assert.equal(said({...none,way:"elsewhere"}),"not measured"+why);
  // The table has those words in its last column, row by row.
  const table=report.performanceClaimsBlock(element,unmeasured);
  assert.deepEqual(table.children[1].children.map(row=>row.children[3].text),[
    "not measured, though it was to be measured by a designed benchmark: the designer wrote no benchmark for it",
    "not measured, said before the job was submitted: the job keeps the code of its capability as the original has it"]);
});

test("a report says nothing of designed benchmarks where none was to be designed",()=>{
  /* Before, a report of claims that are measured by the project's own commands, or not at all, said "No benchmark
     designed for them was accepted": none was designed, so none was refused. */
  const excused=unmeasuredClaims[1],byCommand={...unmeasuredClaims[0],way:"command",command:"llama-bench",reason:"command_not_measured"};
  const unowed="None of the project's performance claims was to be measured against the delivered code (each is listed with its reason): "
    +"no gap of this delivery, and this report claims nothing about performance.";
  // Every claim excused: the claims in numbers, then that nothing was owed.
  assert.equal(report.performanceText({...unmeasured,gap:null,claims:[excused,{...excused,id:"left-out-claim",reason:"capability_not_selected"}]}),
    "The project declares 2 performance claims: 0 have a frozen benchmark and 2 have none. "+unowed);
  // Every claim by a command, or by nothing.
  for(const claims of [[byCommand],[byCommand,excused],[excused,{...excused,id:"internal-claim",excused:undefined,reason:"internal_capability"}]])
    assert.doesNotMatch(report.performanceText({...unmeasured,claims}),/designed/,JSON.stringify(claims.map(claim=>claim.way)));
  // One claim was to have a designed benchmark, or a row does not say its way (a job from before rows said it): said, as it was.
  const {way,...silent}=unmeasuredClaims[0];
  for(const claims of [unmeasuredClaims,[unmeasuredClaims[0]],[excused,silent],[byCommand,{...silent,way:"elsewhere"}],[silent]])
    assert.match(report.performanceText({...unmeasured,claims}),/ none\. No benchmark designed for them was accepted\. Nothing was measured/,JSON.stringify(claims.map(claim=>claim.way)));
  // Where benchmarks were designed they are counted, and where the design stopped that is said, whatever the ways.
  assert.match(report.performanceText({...unmeasured,benchmarks:2,claims:[byCommand]}),/ none\. 0 of 2 benchmarks designed for them were criteria /);
  assert.match(report.performanceText({...unmeasured,claims:[{...excused,reason:"design_not_run"}]}),/ none\. The design of the job's benchmarks did not run to its end\. /);
});

test("a report of a job from before summaries said their gap, a claim's way or what was owed reads as it always did",()=>{
  // The summary and the rows above as a job of an older version wrote them: without ``gap``, ``way``, ``command`` and
  // ``excused``. Every word is the one the report said before there were those keys.
  const older={...unmeasured,claims:unmeasuredClaims.map(({way,excused,...row})=>row)};
  delete older.gap;
  assert.equal(report.performanceText(older),
    "The project declares 2 performance claims: 0 have a frozen benchmark and 2 have none. No benchmark designed for them was accepted. "
    +"Nothing was measured, so this report claims nothing about performance.");
  assert.deepEqual(report.performanceClaimsBlock(element,older).children[1].children.map(row=>row.children.map(cell=>cell.text)),[
    ["declined-claim","“It is fast” (README.md, line 14)","One step.","not measured: the designer wrote no benchmark for it"],
    ["kept-claim","“It stays fast” (README.md, line 11)","Another step.","not measured: the job keeps the code of its capability as the original has it"]]);
  // So for claims that were measured, frozen or not measured (the rows of ``claimed``, which say no way): no word of a way.
  const rows=report.performanceClaimsBlock(element,declared).children[1].children.map(row=>row.children[3].text);
  assert.deepEqual(rows,["measured on CPU with 0 GPUs: held its performance","measured on GPU with 1 GPU — the project names 8: slower than allowed",
    "measured on CPU with 0 GPUs, decides nothing: its benchmark did not get slower when its capability was made slower",
    "not measured: it runs on a GPU and none could be had"]);
  for(const text of [...rows,report.performanceText(older),report.performanceText(declared)])
    assert.doesNotMatch(text,/designed benchmark|the project's command|said before|was to be|performance_not_measured/);
});

test("a project that declares no performance is told so in one sentence, never as a gap and never as preserved",()=>{
  const sentence="The project declares no performance, so none was held.";
  assert.equal(report.performanceText(undeclared),sentence);
  // Whatever numbers the summary holds beside the status (the owner's settings, repairs, a record another job left).
  assert.equal(report.performanceText({...measured,status:"not_declared",repairs:{used:2,max:2},rolled_back_optimizations:1}),sentence);
  assert.doesNotMatch(sentence,/\d|gap|preserved|failure|benchmark|repair/);
  assert.equal(report.performanceLabels.not_declared,"none declared");
  assert.equal(report.performanceAcceptance.not_declared,"No performance declared");
  for(const label of [report.performanceLabels.not_declared,report.performanceAcceptance.not_declared])
    assert.doesNotMatch(label,/preserved|gap|established|measured|failed/);
  // The other outcomes keep their labels, and the page's headline reads this list.
  assert.deepEqual([report.performanceAcceptance.passed,report.performanceAcceptance.not_preserved,report.performanceAcceptance.not_established],
    ["Performance preserved","Performance not preserved","Performance not established"]);
  const source=require("node:fs").readFileSync(require.resolve("../src/nanolize/assets/report.js"),"utf8");
  assert.equal(source.split("const speed=performanceAcceptance[progress.performance_acceptance];").length,2);
  // No table of claims, and no performance repair counted in the history: nothing was to be repaired.
  assert.equal(report.performanceClaimsBlock(element,undeclared),null);
  assert.equal(report.performanceClaimsBlock(element,{...undeclared,claims:claimed}),null);
  const progress={repair_attempts:1,optimization_attempts:0,restorations:1,rejected_attempts:0,failed_optimizations:0,stop_reason:null};
  assert.equal(report.repairHistory({...progress,performance_acceptance:"not_declared",performance_repair_attempts:0,max_performance_repairs:2}),
    report.repairHistory(progress));
});

test("a report of a job that measures its leaves, or from before there were scopes, reads as it always did",()=>{
  // Before there were scopes a summary named none; a job whose owner chose "leaves" names it and lists no claim.
  const before=report.performanceText(measured);
  assert.match(before,/^7 of 9 designed performance benchmarks were criteria \(a timed one only after it noticed an artificial slowdown of its leaf\)\. Not criteria: 1 slowdown not detected, 1 too noisy\. 4 selected leaves have a criterion and 2 have none/);
  assert.equal(report.performanceText({...measured,scope:"leaves"}),before);
  for(const summary of [measured,{...measured,scope:"leaves"},{...measured,scope:"leaves",claims:claimed},{...measured,claims:"claim-1"},
    {...measured,scope:"declared",claims:[]},{...measured,scope:"declared",claims:[null,"claim-1",{status:"measured"},{id:7}]},undefined,null])
    assert.equal(report.performanceClaimsBlock(element,summary),null,JSON.stringify(summary));
  // Claims beside a scope that is not "declared" are not counted in the sentences either, nor is a list that names
  // none; and no GPU model is said where no claim is.
  assert.equal(report.performanceText({...measured,scope:"leaves",claims:claimed,gpu_models:["Model A 80GB"]}),before);
  assert.equal(report.performanceText({...measured,scope:"declared",claims:[],gpu_models:["Model A 80GB"]}),before);
});

test("what a claim says reaches the page as text",()=>{
  // The words are the project's own documents': the page's factory sets them as a node's text, and nothing here builds markup.
  const markup="<img src=x onerror=alert(1)>";
  const table=report.performanceClaimsBlock(element,{...declared,claims:[{...claimed[0],source:{file:"README.md",line:1,quote:markup},measures:markup}]});
  assert.deepEqual(table.children[1].children[0].children.map(cell=>cell.text).slice(1,3),["“"+markup+"” (README.md, line 1)",markup]);
  const source=require("node:fs").readFileSync(require.resolve("../src/nanolize/assets/report.js"),"utf8");
  assert.doesNotMatch(source,/innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
});

test("the repair history counts performance repairs apart, for a job that has them",()=>{
  const progress={repair_attempts:1,optimization_attempts:0,restorations:1,rejected_attempts:0,failed_optimizations:0,stop_reason:null};
  assert.equal(report.repairHistory({...progress,performance_acceptance:"not_preserved",performance_repair_attempts:2,max_performance_repairs:2}),
    "1 repair rounds · 2 of 2 performance repairs · 0 optimization rounds · 1 accepted-candidate restorations · 0 rejected attempts · 0 reverted optimizations.");
});

test("the repair history of a job without performance acceptance reads as it always did",()=>{
  const progress={repair_attempts:1,optimization_attempts:0,restorations:1,rejected_attempts:0,failed_optimizations:0,stop_reason:null};
  assert.equal(report.repairHistory(progress),"1 repair rounds · 0 optimization rounds · 1 accepted-candidate restorations · 0 rejected attempts · 0 reverted optimizations.");
});

test("a report without a performance summary says nothing of performance, and no benchmark's file or sentence can reach its words",()=>{
  for(const absent of [undefined,null])assert.equal(report.performanceText(absent),"");
  // The owner's record of a comparison in the summary's place: its counts are not the summary's, and nothing of a benchmark is read.
  const record={status:"failed",tolerance_percent:20,repetitions:5,place:{kind:"slurm",node:{cpu:"PRIVATE-CPU"}},
    benchmarks:[{id:"perf-1",file:"tests/nanolize_contracts/core/bench_parse.py",function:"bench_parse_large",measures:"SENTENCE-OF-THE-DESIGNER",
      samples:{original:[0.017125]}}],summary:{criteria:3,passed:0,slower:2}};
  const words=report.performanceText(record);
  for(const hidden of ["bench_parse","nanolize_contracts","SENTENCE-OF-THE-DESIGNER","PRIVATE-CPU","0.017125"])assert.equal(words.includes(hidden),false,hidden);
});

test("the block that says what the author read of the original is built without a browser",()=>{
  // The page's element factory, as plain objects: what the block holds and in which order.
  const make=(tag,text,className)=>({tag,text:text??null,className:className??null,children:[],dataset:{},append(...nodes){this.children.push(...nodes);}});
  const texts=node=>[node.text,...node.children.flatMap(texts)].filter(text=>text!=null);
  const plain=report.consultedBlock(make,{});
  assert.equal(plain.id,"report-source-consulted");
  assert.deepEqual(plain.children.map(node=>node.tag),["strong","p"]);  // the statement alone: said for every delivery
  assert.match(plain.children[1].text,/^The author could read the original's source of every checked capability\./);
  assert.equal(plain.children[0].text,"What the author could read of the original");  // no claim that it did, where nothing recorded it
  assert.deepEqual(report.consultedBlock(make,undefined).children.map(node=>node.tag),["strong","p"]);
  const summary={source_consulted:{author_calls:2,files:3,draft_files:8,calls:[
      {job:"draft",mode:"initial",files:8,omitted:1,opened:null,overlap_percent:22},{job:"main",mode:"repair",files:3,omitted:0,opened:2,overlap_percent:null}]},
    original_overlap:{percent:47,compared_lines:300,mark_percent:40,mark_function_percent:60,function_lines:8,functions_marked:1,refused_saves:false,
      marked_functions:[{path:"pkg/core.py",function:"Reader.load",lines:12,percent:92}]}};
  const block=report.consultedBlock(make,summary);
  assert.deepEqual(block.children.map(node=>node.tag),["strong","p","p","details","strong","p","details"]);
  const table=block.children[3].children[1];
  assert.deepEqual(table.children[0].children[0].children.map(cell=>cell.text),["Call","Job","Kind","Files lent","Cut by a limit","Opened","Overlap after the call"]);
  assert.deepEqual(table.children[1].children.map(row=>row.children.map(cell=>cell.text)),
    [["1","Draft job","First implementation","8","1","Not available","22%"],["2","This job","Repair","3","0","2","Not measured"]]);
  assert.deepEqual(table.children[1].children.map(row=>row.dataset.lentCall),["1","2"]);
  assert.equal(table.children[1].children[0].children[5].dataset.label,"Opened");
  assert.deepEqual(texts(block.children[6]),["Show 1 function over the mark for one function","pkg/core.py · Reader.load: 92% of 12 compared lines"]);
  // Without a draft job's calls the table has no column for the job.
  const own=report.consultedBlock(make,{source_consulted:{author_calls:1,files:3,calls:[{job:"main",mode:"repair",files:3,omitted:0,opened:2}]}});
  assert.deepEqual(own.children[3].children[1].children[0].children[0].children.map(cell=>cell.text),["Call","Kind","Files lent","Cut by a limit","Opened","Overlap after the call"]);
  // No sentence of the block calls the author source-free or speaks of facts.
  assert.doesNotMatch(texts(block).join(" "),/source-free|facts/);
});

test("a report says in one sentence that its job went without a structure index, or unbound, and nothing of a bound job",()=>{
  // The record is two words the delivery read from the job's own files (report_site passes them on): a state and a reason's code.
  const none=report.structureIndexText({state:"none",reason:null});
  assert.match(none,/^This job ran without a structure index: its scope check was made from the import table alone/);
  assert.match(report.structureIndexText({state:"none",reason:"index_not_current"}),/without a structure index \(the index its review had read could no longer be used: index not current\):/);
  const skipped=report.structureIndexText({state:"unbound",reason:"bind_missing"});
  assert.match(skipped,/^The capability manifest of this job was not bound to the structure index, although it could have been:/);
  assert.match(report.structureIndexText({state:"unbound",reason:"source_untracked"}),/not bound to the structure index \(a bind refuses it: source untracked\):/);
  // One sentence each: one full stop, at the end.
  for(const text of [none,skipped])assert.equal(text.indexOf("."),text.length-1,text);
  // A bound job, a job that does not know, and a report made without the record say nothing.
  for(const quiet of [{state:"bound",reason:null},{state:"unknown",reason:null},{state:"unknown",reason:"scope_check_unavailable"},{},null,undefined,"none"])
    assert.equal(report.structureIndexText(quiet),"",JSON.stringify(quiet));
  // A reason that is no code is not shown: nothing but a code's words can reach the page.
  for(const reason of ["/srv/owner/project/pkg/secret.py","pkg/core.py","Index Not Current","index-not-current",42,{code:"x"}]) {
    const text=report.structureIndexText({state:"none",reason});
    assert.equal(text,none,JSON.stringify(reason));
    assert.equal(report.structureIndexText({state:"unbound",reason}),report.structureIndexText({state:"unbound",reason:null}),JSON.stringify(reason));
  }
  // A job without an index also names what that cost its scope check (without_index, the names of the check's
  // classes): what was not checked, and what was checked from the import table alone. Still one sentence.
  const cost={missing:["runs_at_import","interface_gaps","hints"],reduced:["kept_uses_removed","init_imports_removed_module","init_reexports_removed","undeclared_dependencies"]};
  const costly=report.structureIndexText({state:"none",reason:null,without_index:cost});
  assert.equal(costly,none.slice(0,-1)+"; not checked for want of an index: code that runs at import, symbols outside the declared interface, hints"
    +"; checked from the import table alone, which finds less: kept files that use left-out files, whole-module imports of what is left out, "
    +"re-exports of what is left out, undeclared dependencies among kept capabilities.");
  assert.equal(costly.indexOf("."),costly.length-1,costly);
  assert.match(report.structureIndexText({state:"none",reason:"index_not_current",without_index:{missing:["hints"]}}),
    /index not current\): its scope check was made from the import table alone, and its authors and its controller were told nothing from an index; not checked for want of an index: hints\.$/);
  assert.match(report.structureIndexText({state:"none",reason:null,without_index:{reduced:["kept_uses_removed"]}}),
    /from an index; checked from the import table alone, which finds less: kept files that use left-out files\.$/);
  // Only a class's name is said, each once: a path, a sentence, a name twice or a value that is no list adds nothing.
  assert.equal(report.structureIndexText({state:"none",reason:null,without_index:{missing:["hints","pkg/secret.py","hints",{name:"hints"},7,"constructor"],reduced:"kept_uses_removed"}}),
    none.slice(0,-1)+"; not checked for want of an index: hints.");
  for(const nothing of [{missing:[],reduced:[]},{missing:["pkg/secret.py"]},{},null,"hints",["hints"]])
    assert.equal(report.structureIndexText({state:"none",reason:null,without_index:nothing}),none,JSON.stringify(nothing));
  // An unbound job's check read the index and lost nothing: its sentence does not change.
  assert.equal(report.structureIndexText({state:"unbound",reason:"bind_missing",without_index:cost}),skipped);
  // The classes are named as the selection page names them.
  const graph=require("../src/nanolize/assets/understanding-graph.js");
  assert.deepEqual(report.scopeClassLabels,Object.fromEntries(Object.entries(graph.SCOPE_LABELS).map(([name,label])=>[name,label.toLowerCase()])));
  assert.deepEqual(Object.keys(report.scopeClassLabels),graph.SCOPE_CLASSES);
  // The note the page puts above the graph: one paragraph with an id of its own, and none where there is nothing to say.
  const make=(tag,text,className)=>({tag,text:text??null,className:className??null,children:[],dataset:{},append(...nodes){this.children.push(...nodes);}});
  const note=report.structureIndexNote(make,{structure_index:{state:"none",reason:null}});
  assert.deepEqual([note.tag,note.id,note.className,note.text],["p","report-structure-index","report-note",none]);
  for(const summary of [{structure_index:{state:"bound",reason:null}},{},undefined])assert.equal(report.structureIndexNote(make,summary),null);
});

test("a report says in one line that the delivered code holds files of left-out capabilities again",()=>{
  // The record is two counts the delivery found (report_site passes them on): files, and the capabilities they belong to.
  const line=report.scopeDriftText({files:3,capabilities:2});
  assert.equal(line,"The delivered code holds again 3 files of 2 capabilities that the selection left out: this delivery is wider than the scope that was chosen.");
  assert.equal(report.scopeDriftText({files:1,capabilities:1}),"The delivered code holds again 1 file of 1 capability that the selection left out: this delivery is wider than the scope that was chosen.");
  assert.equal(line.indexOf("."),line.length-1,line);
  // Nothing but the two counts is read: a path or a capability's name beside them never reaches the line.
  assert.equal(report.scopeDriftText({files:3,capabilities:2,paths:["pkg/secret.py"],names:{secret:3}}),line);
  // Anything that is not two counts above zero says nothing: no delivery without such files gets the line.
  for(const quiet of [{files:0,capabilities:0},{files:3,capabilities:0},{files:0,capabilities:2},{files:"3",capabilities:2},{files:3,capabilities:{extra:3}},
    {files:3.5,capabilities:1},{files:-1,capabilities:1},{files:3},{},null,undefined,"3 files",[3,2]])
    assert.equal(report.scopeDriftText(quiet),"",JSON.stringify(quiet));
  // The note the page puts above the graph, after the one on the structure index: a paragraph with an id of its own.
  const make=(tag,text,className)=>({tag,text:text??null,className:className??null,children:[],dataset:{},append(...nodes){this.children.push(...nodes);}});
  const note=report.scopeDriftNote(make,{scope_drift:{files:3,capabilities:2}});
  assert.deepEqual([note.tag,note.id,note.className,note.text],["p","report-scope-drift","report-note",line]);
  for(const summary of [{scope_drift:{files:0,capabilities:0}},{structure_index:{state:"none",reason:null}},{},undefined])assert.equal(report.scopeDriftNote(make,summary),null);
  // The notes between the outcomes and the graph, in their order: the structure index, then the drift; only the
  // ones that have something to say. The page puts exactly this list after its outcomes.
  const ids=summary=>report.summaryNotes(make,summary).map(node=>node.id);
  assert.deepEqual(ids({structure_index:{state:"none",reason:null},scope_drift:{files:3,capabilities:2}}),["report-structure-index","report-scope-drift"]);
  assert.deepEqual(ids({scope_drift:{files:3,capabilities:2}}),["report-scope-drift"]);
  assert.deepEqual(ids({structure_index:{state:"unbound",reason:"bind_missing"}}),["report-structure-index"]);
  assert.deepEqual([ids({structure_index:{state:"bound",reason:null}}),ids({}),ids(undefined)],[[],[],[]]);
  const source=require("node:fs").readFileSync(require.resolve("../src/nanolize/assets/report.js"),"utf8");
  assert.equal(source.split("overview.after(...summaryNotes(make,report.summary));").length,2);
  assert.doesNotMatch(source,/overview\.after\(indexNote\)|editor\.before\(driftNote\)/);
});
