// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const assert=require("node:assert/strict"),{test}=require("node:test");
const zoom=require("../src/nanolize/assets/semantic-zoom.js");
const near=(actual,expected,message)=>assert(Math.abs(actual-expected)<1e-9,message||`${actual} != ${expected}`);

test("zoom keeps the world point beneath the pointer through scale changes",()=>{
  const before={x:-147,y:38,zoom:.72},point={x:731,y:219};
  for(const value of [.005,.1,1,1.8,3,300]){
    const after=zoom.anchoredCamera(before,value,point);
    near((point.x-before.x)/before.zoom,(point.x-after.x)/after.zoom);
    near((point.y-before.y)/before.zoom,(point.y-after.y)/after.zoom);
    assert(after.zoom>=.005&&after.zoom<=3);
    const restored=zoom.anchoredCamera(after,before.zoom,point);
    near(restored.x,before.x);near(restored.y,before.y);near(restored.zoom,before.zoom);
  }
});

test("ordinary wheel and trackpad pinch zoom in the same direction with bounded steps",()=>{
  const wheel=zoom.wheelIntent({deltaY:-120,deltaX:0}),pinch=zoom.wheelIntent({deltaY:-120,ctrlKey:true});
  assert.equal(wheel.kind,"zoom");assert.equal(pinch.kind,"zoom");
  assert(wheel.logScale>0);assert(pinch.logScale>wheel.logScale);
  near(zoom.wheelIntent({deltaY:120}).logScale,-wheel.logScale);
  assert.equal(zoom.wheelIntent({deltaY:-100000}).logScale,zoom.wheelIntent({deltaY:-220}).logScale);
  near(zoom.wheelIntent({deltaY:0}).logScale,0);
});

test("wheel units normalize line and page devices without changing pan gestures",()=>{
  assert.deepEqual(zoom.wheelIntent({deltaY:3,deltaMode:1}),zoom.wheelIntent({deltaY:48}));
  assert.deepEqual(zoom.wheelIntent({deltaY:.2,deltaMode:2},{height:400}),zoom.wheelIntent({deltaY:80}));
  assert.deepEqual(zoom.wheelIntent({deltaX:1,deltaY:0,deltaMode:2},{width:900,height:500}),{kind:"pan",x:900,y:0});
  assert.deepEqual(zoom.wheelIntent({deltaY:40,shiftKey:true}),{kind:"pan",x:40,y:0});
  assert.deepEqual(zoom.wheelIntent({deltaX:40,deltaY:12}),{kind:"pan",x:40,y:12});
  assert.deepEqual(zoom.wheelIntent({deltaX:3,deltaY:40,altKey:true}),{kind:"pan",x:3,y:40});
});

test("semantic depth uses distinct entry and exit thresholds relative to the level",()=>{
  const state={baseZoom:.8,canEnter:true,canExit:true};
  assert.equal(zoom.depthIntent({...state,zoom:.8*zoom.ENTER_RATIO,direction:1}),"in");
  assert.equal(zoom.depthIntent({...state,zoom:.8*(zoom.ENTER_RATIO-.01),direction:1}),null);
  assert.equal(zoom.depthIntent({...state,zoom:.8*zoom.EXIT_RATIO,direction:-1}),"out");
  assert.equal(zoom.depthIntent({...state,zoom:.8*(zoom.EXIT_RATIO+.01),direction:-1}),null);
  for(const direction of [-1,0,1])assert.equal(zoom.depthIntent({...state,zoom:.8,direction}),null);
  assert.equal(zoom.depthIntent({...state,zoom:2,direction:-1}),null);
  assert.equal(zoom.depthIntent({...state,zoom:.2,direction:1}),null);
});

test("overview and terminal function details cannot invent another hierarchy level",()=>{
  assert.equal(zoom.depthIntent({zoom:3,baseZoom:1,direction:1,canEnter:false,canExit:true}),null);
  assert.equal(zoom.depthIntent({zoom:.1,baseZoom:1,direction:-1,canEnter:true,canExit:false}),null);
  for(const baseZoom of [0,-1,NaN,Infinity])assert.equal(zoom.depthIntent({zoom:3,baseZoom,direction:1,canEnter:true}),null);
});

test("camera interpolation has exact ends, bounded easing and continuous positive scale",()=>{
  const from={x:200,y:-50,zoom:.1},to={x:-80,y:200,zoom:2};
  for(const t of [-1,0]){const result=zoom.interpolateCamera(from,to,t);near(result.x,from.x);near(result.y,from.y);near(result.zoom,from.zoom);}
  for(const t of [1,2]){const result=zoom.interpolateCamera(from,to,t);near(result.x,to.x);near(result.y,to.y);near(result.zoom,to.zoom);}
  let previous=from.zoom;
  for(let step=1;step<=20;step++){
    const result=zoom.interpolateCamera(from,to,step/20);
    assert(result.zoom>=previous&&result.zoom<=to.zoom+1e-9);previous=result.zoom;
    assert(result.x>=to.x&&result.x<=from.x);assert(result.y>=from.y&&result.y<=to.y);
  }
});

// The whole frame as viewer.js fits it (Fit frame), and the opening camera with the viewer's two zooms.
const fitted=(frame,viewport)=>{
  const value=Math.max(.005,Math.min(1,(viewport.width-40)/frame.width,(viewport.height-40)/frame.height));
  return {zoom:value,x:(viewport.width-frame.width*value)/2,y:20};
};
const READABLE=.65,LEGIBLE=READABLE*14/20;
const opening=(frame,viewport,first=frame.nodes[0])=>zoom.openingCamera(fitted(frame,viewport),{frame,viewport,first,legible:LEGIBLE,readable:READABLE});
const branching=(children,options={nodeWidth:254,nodeHeight:220})=>require("../src/nanolize/assets/tree-layout.js").layoutBranchingTree(
  [{id:"root",parent:null},...Array.from({length:children},(_,index)=>({id:"group-"+index,parent:"root"}))],options);

test("a frame too wide to be read whole opens on its root at a zoom that can be read",()=>{
  // Field: a real report's first frame (a root over ten groups, 3312 x 604) was fitted whole: 28% on a
  // 1440 px desktop and 9.7% on a 390 px phone, where a label was 7 and 2 px high.
  const frame=branching(10),root=frame.nodes[0];
  assert.deepEqual([frame.width,frame.height,root.id],[3312,604,"root"]);
  for(const [viewport,whole] of [[{width:961,height:592},.2781],[{width:360,height:478},.0966]]){
    near(Math.round(fitted(frame,viewport).zoom*1e4)/1e4,whole);
    const camera=opening(frame,viewport);
    assert.equal(camera.zoom,READABLE);
    near(camera.x+(root.x+root.width/2)*camera.zoom,viewport.width/2,"the root is in the middle of the viewport");
    assert.equal(camera.y,20,"at the top, where Fit frame puts the frame");
    assert(camera.y+(root.y+root.height)*camera.zoom<=viewport.height,"the whole root card is on screen");
  }
});

test("a frame that can be read whole opens as Fit frame shows it",()=>{
  // Five groups in 911 px fit at 52%: the overview form's label (20 px) is 10 px high there.
  const frame=branching(5,{nodeWidth:254,nodeHeight:176}),viewport={width:911,height:592},whole=fitted(frame,viewport);
  assert(whole.zoom<READABLE&&whole.zoom>LEGIBLE);
  assert.equal(zoom.openingCamera(whole,{frame,viewport,first:frame.nodes[0],legible:LEGIBLE,readable:READABLE}),whole);
  const small=branching(2,{nodeWidth:254,nodeHeight:176}),all=fitted(small,viewport);
  assert.equal(all.zoom,1);assert.deepEqual(opening(small,viewport),all);
  // The bound is the zoom itself: at it the frame is shown whole, just below it the frame opens on the root.
  const at={zoom:LEGIBLE,x:7,y:20},below={zoom:LEGIBLE-1e-6,x:7,y:20},rest={frame,viewport,first:frame.nodes[0],legible:LEGIBLE,readable:READABLE};
  assert.equal(zoom.openingCamera(at,rest),at);assert.equal(zoom.openingCamera(below,rest).zoom,READABLE);
});

test("an opening frame fills the viewport from its own edge, and lies as Fit frame puts it where it fits",()=>{
  const viewport={width:961,height:592},card={width:254,height:220};
  // Several roots in a row: the first is at the left edge. Its centre in the middle would leave half the viewport empty.
  const row={width:6000,height:308,nodes:[{x:44,y:44,...card}]};
  assert.deepEqual(opening(row,viewport),{zoom:READABLE,x:20,y:20});
  const last={x:6000-44-254,y:44,...card};
  near(opening(row,viewport,last).x+row.width*READABLE,viewport.width-20,"no further than the frame's right edge");
  // A narrow, tall frame (the relationship graph has three columns): in the middle of the width, as fitted, from its top.
  const tall={width:1018,height:9000,nodes:[{x:382,y:64,...card}]},camera=opening(tall,viewport);
  assert.deepEqual(camera,{zoom:READABLE,x:(viewport.width-tall.width*READABLE)/2,y:20});
  // A first node far down a tall frame is brought to the middle, and never past the frame's bottom edge.
  near(opening(tall,viewport,{x:382,y:4000,...card}).y+(4000+110)*READABLE,viewport.height/2);
  near(opening(tall,viewport,{x:382,y:8900,...card}).y+tall.height*READABLE,viewport.height-20);
  // A map that is not on screen (a hidden frame has no size) still gets a camera of finite numbers.
  for(const value of Object.values(opening(row,{width:0,height:0})))assert(Number.isFinite(value));
});
