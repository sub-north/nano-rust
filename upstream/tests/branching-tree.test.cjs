// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use strict";
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {layoutBranchingTree} = require('../src/nanolize/assets/tree-layout.js');
const {createIndex, expandedFrame} = require('../src/nanolize/assets/progressive-graph.js');
const nodes = [
  {id:'project',parent:null}, {id:'a',parent:'project'}, {id:'b',parent:'project'},
  {id:'a1',parent:'a'}, {id:'a2',parent:'a'}, {id:'b1',parent:'b'},
  {id:'step',label:'Specific operation',parent:'a1',detail:true,owner:'a1'},
  {id:'deep',parent:'step'}
];
test('branch columns reserve space for details and reports without overlaps', () => {
  for (const nodeHeight of [176,220]) {
    const layout = layoutBranchingTree(nodes,{nodeWidth:254,nodeHeight});
    const byId = new Map(layout.nodes.map(node=>[node.id,node]));
    assert.equal(byId.get('a').y,byId.get('b').y);
    assert(byId.get('a').y > byId.get('project').y + nodeHeight);
    assert.equal(byId.get('a1').x,byId.get('a').x);
    assert(byId.get('a2').y > byId.get('a1').y + nodeHeight);
    assert(byId.get('step').x > byId.get('a1').x + 254);
    assert(byId.get('b').x > byId.get('deep').x + 254);
    for (const [i,a] of layout.nodes.entries()) {
      assert(a.x>=0 && a.y>=0 && a.x+a.width<=layout.width && a.y+a.height<=layout.height);
      for (const b of layout.nodes.slice(i+1))
        assert(a.x+a.width<=b.x || b.x+b.width<=a.x || a.y+a.height<=b.y || b.y+b.height<=a.y, `${a.id} overlaps ${b.id}`);
    }
    assert.equal(layout.links.length,nodes.length-1);
    assert(layout.links.every(edge=>!edge.path.includes('NaN')));
  }
});
test('persistent expansion and temporary search preserve neighbouring branches and choices', () => {
  const index=createIndex(nodes),expanded=new Set(['project','a','a1','b']),kept=['a1'];
  const frame=()=>expandedFrame(index,{expanded,kept});
  assert.deepEqual(frame().ids,['project','a','b','a1','a2','b1','step']);
  expanded.delete('a');
  assert.deepEqual(frame().ids,['project','a','b','b1']);
  const result=expandedFrame(index,{expanded,search:'Specific operation',kept});
  assert(result.ids.includes('a1') && result.ids.includes('step') && result.ids.includes('b1'));
  assert.deepEqual(result.levelIds,['step']);
  assert.deepEqual([...expanded],['project','a1','b']);
  expanded.add('a');
  assert(frame().ids.includes('step'),'Reopening restores previously open descendants');
  assert.deepEqual(kept,['a1']);
});
test('branch layout handles empty forests, multiple roots and long chains iteratively', () => {
  assert.deepEqual(layoutBranchingTree([]).nodes,[]);
  assert.equal(layoutBranchingTree([{id:'one'},{id:'two'}]).nodes.length,2);
  const chain=Array.from({length:1500},(_,i)=>({id:String(i),parent:i?String(i-1):null}));
  assert.equal(layoutBranchingTree(chain).nodes.length,chain.length);
  assert.throws(()=>layoutBranchingTree([{id:'a',parent:'a'}]),/cycle/);
});
