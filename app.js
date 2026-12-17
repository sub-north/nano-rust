'use strict';
const $ = id => document.getElementById(id);
const key = location.hash.slice(1) || sessionStorage.getItem("session");
if (key) sessionStorage.setItem("session", key);
history.replaceState(null, "", "/");
let repo, analysis, manifest, planner, tab, limit, active = false;
async function api(action, data={}) {
  const response = await fetch('/'+action, {method:"POST", headers:{"X-Session":key,"Content-Type":"application/json"},
    body:JSON.stringify(data), keepalive:action==="close"});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "Session expired. Reopen Nanolize.");
  return result;
}
function heartbeat(){
  api("ping").then(()=>{ $("status").className="live"; $("status").textContent="Local"; })
    .catch(()=>{ $("status").className=""; $("status").textContent="Disconnected"; });
}
heartbeat();
setInterval(heartbeat, 3000);
addEventListener("pagehide",()=>api("close").catch(()=>{}));
function alertError(err){
  $("error").firstElementChild.textContent=err.message;
  $("error").hidden=false;
}
$("error").lastElementChild.onclick=()=>$("error").hidden=true;
function show(id){
  for (const page of ["home","scan","viewer"]) $(page).hidden=page!==id;
  $("error").hidden=true;
  scrollTo(0,0);
}
async function task(message,fn){
  if(active) return;
  active=true;
  $("error").hidden=true;
  $("busy").hidden=false;
  $("message").textContent=message;
  try {await fn()} catch(e){alertError(e)}
  finally {active=false;$("busy").hidden=true}
}
function download(name,data){
  const link=document.createElement("a");
  const html=typeof data==="string";
  link.href=URL.createObjectURL(new Blob([html?data:JSON.stringify(data,null,2)],{type:html?"text/html":"application/json"}));
  link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000);
}
function showMap(){
  $("mapnote").textContent=manifest ? "Map loaded · "+manifest.name : "Start with a file-based draft or load a capability map (.json).";
  $("plan").textContent=planner?"Resume planner →":"Open planner →";
}
function clearPlan(){
  planner=null;
  $("frame").replaceWith(emptyFrame());
  showMap();
}
function emptyFrame(){
  const frame=$("frame").cloneNode(false);
  frame.removeAttribute("srcdoc");
  return frame;
}
async function scan(path,map=null){
  $("message").textContent="Inspecting source and dependencies…";
  const result=await api("scan",{path});
  const {inspection:i,discovery:d}=result;
  analysis=result;repo=i.root;manifest=map;
  clearPlan();
  $("current").textContent=$("location").textContent=repo;
  $("recent").hidden=false;
  $("name").textContent=repo.split(/[\\/]/).pop();
  $("stats").replaceChildren();
  const hasPython=i.source_extensions[".py"] || i.source_extensions[".pyi"];
  const stats=[["Source files",i.metrics.source_files],["Source lines",i.metrics.source_lines]];
  if(hasPython) stats.push(["Python functions",i.metrics.function_count],["Review candidates",i.candidate_count]);
  else stats.push(["File types",Object.keys(i.source_extensions).length],["Test files",d.test_files.length]);
  for (const [title,count] of stats){
    const item=document.createElement("div"), value=document.createElement("b");
    value.textContent=count.toLocaleString();item.append(value,title);$("stats").append(item);
  }
  const warnings=[...new Set([...i.warnings,...d.warnings])];
  $("warning").hidden=i.complete && d.complete && !warnings.length;
  $("warning").textContent="Review scan coverage. "+warnings.slice(0,3).map(x=>typeof x==="string"?x:JSON.stringify(x)).join(" ");
  if(!hasPython && i.metrics.source_files){
    $("warning").hidden=false;
    $("warning").textContent="File inventory and planning are available. Function analysis requires Python source."+
      (warnings.length ? " "+$("warning").textContent : "");
  }
  selectTab("files");show("scan");
}
function selectTab(id){
  tab=id;limit=100;$("search").value="";
  for(const name of ["files","tests","review"]) $(name).setAttribute("aria-pressed",name===tab);
  renderList();
}
function renderList(){
  const {discovery:d,inspection:i}=analysis, query=$("search").value.trim().toLowerCase();
  const list=$("list");list.replaceChildren();
  if(tab==="review" && i.candidates_truncated){
    const note=document.createElement("p");
    note.textContent="Showing the top "+i.candidates.length+" of "+i.candidate_count.toLocaleString()+" candidates by priority.";
    list.append(note);
  }
  let rows;
  if(tab==="review") rows=i.candidates.map(c=>[c.locations.map(t=>t.symbol?t.path+":"+t.line+" "+t.symbol:t.path).join(" · "),c.kind.replaceAll("_"," "),c.reasons.join(". ")+" · "+c.review_hint]);
  if(tab==="tests") rows=d.test_files.map(f=>[f,"Test file"]);
  if(tab==="files") rows=Object.entries(d.inventory).sort((a,b)=>b[1].lines-a[1].lines).map(([path,file])=>[path,file.lines.toLocaleString()+" lines"]);
  rows=rows.filter(([path])=>path.toLowerCase().includes(query));
  for(const [name,detail,desc] of rows.slice(0,limit)){
    const row=document.createElement("div"), label=document.createElement("code"), tag=document.createElement("em");
    label.textContent=name;tag.textContent=detail;row.append(tag,label);
    if(desc){const text=document.createElement("p");text.textContent=desc;row.append(text)}
    list.append(row);
  }
  if(!rows.length){
    const note=document.createElement("div");
    note.textContent=query?"No paths match this filter.":tab==="review"?"No candidates flagged by static inspection.":tab==="tests"?"No test files detected.":"No source files detected.";
    list.append(note);
  }
  $("more").hidden=rows.length<=limit;
}
async function openPlan(map=manifest){
  if(!planner || map!==manifest){
    $("message").textContent="Building the capability planner…";
    const next=await api("plan",{path:repo,manifest:map});
    manifest=map;planner=next;
    $("mode").textContent=map?"Capability map":"File-based draft · No behavior checks";
    show("viewer");
    const frame=emptyFrame();
    frame.srcdoc=planner.html;
    $("frame").replaceWith(frame);
    showMap();
    return;
  }
  show("viewer");
}
$("file").onchange=()=>task("Reading map…",async()=>{
  const file=$("file").files[0];$("file").value="";
  if(!file) return;
  if(file.size>15500000) throw Error("Choose a JSON file smaller than 15.5 MB.");
  let map;
  try{map=JSON.parse(await file.text())}catch{throw Error("The capability map must be valid JSON.")}
  if(!map || !Array.isArray(map.capabilities)) throw Error("This file has no capability list. Select a Nanolize map.");
  await openPlan(map);
});
$("browse").onclick=()=>task("Choose a repository…",async()=>{const {path}=await api("browse");if(path)await scan(path)});
$("paste").onclick=()=>{$("pathForm").hidden=!$("pathForm").hidden;$("path").focus()};
$("pathForm").onsubmit=event=>{event.preventDefault();task("Opening repository…",()=>scan($("path").value))};
$("example").onclick=()=>task("Opening example…",async()=>{const ex=await api("example");await scan(ex.path,ex.manifest);await openPlan()});
$("self").onclick=()=>task("Opening Sub Nano Rust…",async()=>{const ex=await api("self");await scan(ex.path,ex.manifest)});
$("refresh").onclick=()=>task("Refreshing…",()=>scan(repo,manifest));
$("import").onclick=()=>$("file").click();
$("plan").onclick=()=>task("Opening planner…",()=>openPlan());
$("back").onclick=$("resume").onclick=()=>show("scan");
$("change").onclick=()=>show("home");
$("save").onclick=()=>download("nanolize-analysis.json",analysis);
$("savemap").onclick=()=>download("capabilities.json",planner.manifest);
$("savehtml").onclick=()=>download("nanolize-planner.html",planner.html);
$("search").oninput=()=>{limit=100;renderList()};
$("more").onclick=()=>{limit+=100;renderList()};
for (const id of ["files","tests","review"]) $(id).onclick=()=>selectTab(id);

// A strand of points narrows into a smaller, ordered set of paths.
const ctx=$("art").getContext("2d");
ctx.scale(2,2);
let seed=805;
const rand=()=>((seed=seed*16807%2147483647)/2147483647);
const glow=ctx.createRadialGradient(322,145,0,322,145,186);
glow.addColorStop(0,"#81c6351e");glow.addColorStop(1,"#81c63500");
ctx.fillStyle=glow;ctx.fillRect(0,0,540,295);
for(let i=0;i<39;i++){
  const n=(i-19)/19;
  for(let j=0;j<95;j++){
    const t=j/94, s=Math.sin(Math.PI*t), spread=(1-t)**3;
    const x=4+t*529+(rand()-.5)*70*spread;
    const y=144+Math.sin(t*7+.8)*34*s+n*(92*(1-t)+31)*Math.cos(4*t+.2)
         +Math.sin(n*4+t*8)*s*21+(rand()-.5)*90*spread;
    const pulse=rand()>.986;
    ctx.globalAlpha=Math.min(1,t*6,(1-t)*6)*(.28+rand()*.7);
    ctx.fillStyle=pulse?"#eeffc4":i%4?"#9cd747":"#699936";
    ctx.beginPath();ctx.arc(x,y,pulse?2.1:.55+rand()*.7,0,Math.PI*2);ctx.fill();
  }
}
