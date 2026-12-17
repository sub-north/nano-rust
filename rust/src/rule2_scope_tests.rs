use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_RULE2_SCOPE_ORACLE") else{return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

#[test]
fn rule2_scope_independent_public_graph_and_prior_receipts()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["cases"].as_array().context("Missing actual original rule-2 receipts")?;
    ensure!(rows.len()==13,"Expected ten carried cases and three selections on one independent public two-owner manifest");
    let mut errors=Vec::new();
    for row in rows{
        match crate::selected_carry_budget_tests::projection(row,&data["rules"]).and_then(|out|{
            crate::selected_carry_budget_tests::matches_receipt(&out,row)?;
            Ok(out)
        }){
            Ok(out)=>println!("PASS exact original rule-2 graph, scope files and warnings: {}; scopes={}; circles={}; warnings={}",
                row["case"],out["scope_partition"]["public"].as_array().map_or(0,Vec::len),
                out["scope_partition"]["circles"],out["warnings"]),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn rule2_scope_exact_original_graph_refusals()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["graph_refusals"].as_array().context("Missing actual original graph refusals")?;
    ensure!(rows.len()==3,"Expected unknown reference, self dependency, and protected removal");
    let mut errors=Vec::new();
    for row in rows{
        let got=crate::selected_carry_budget_tests::projection(row,&data["rules"]).err().map(|err|err.to_string());
        if got.as_deref()==row["upstream_error"].as_str(){
            println!("PASS exact original graph refusal: {}",row["case"]);
        }else{errors.push(format!("{}: {got:?}",row["case"]));}
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

use serde_json::json;
use std::collections::{BTreeMap,BTreeSet};

// Bounded rule-2 lab based directly on NVlabs Nanolize scopes.py at 749b983b05.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
const MAX_LAB_GRAPH:usize=512;
const MAX_RULE2_TOKENS:u64=72_000;
const SMALL:u64=4;

fn names(value:&Value)->Result<Vec<String>>{
    value.as_array().context("Expected a graph list")?.iter()
        .map(|item|item.as_str().map(str::to_owned).context("Expected a graph name")).collect()
}
pub(crate) fn validate_raw_graph(manifest:&Value)->Result<()>{
    let nodes=manifest["capabilities"].as_array().context("Missing plain graph nodes")?;
    let known=nodes.iter().filter_map(|entry|entry["id"].as_str()).collect::<BTreeSet<_>>();
    for entry in nodes{
        let id=entry["id"].as_str().context("Missing graph node identity")?;
        let dependencies=entry["depends_on"].as_array().into_iter().flatten().filter_map(Value::as_str);
        let refs=dependencies.chain(entry["parent"].as_str());
        let found=refs.collect::<Vec<_>>();
        ensure!(found.iter().all(|name|known.contains(name)),"Unknown capability dependency or parent for {id}");
        ensure!(!entry["depends_on"].as_array().into_iter().flatten().any(|dep|dep==id),
            "A capability cannot depend on itself");
    }
    Ok(())
}

type Links=BTreeMap<String,BTreeSet<String>>;

#[derive(Default)]
struct Group{
    caps:Vec<String>,
    files:BTreeSet<String>,
    after:BTreeSet<String>,
}
fn find(parents:&[usize],mut pos:usize)->usize{
    while pos!=parents[pos]{pos=parents[pos];}
    pos
}
fn groups(rows:&[Value],result:&Value)->Result<(BTreeMap<String,Group>,Vec<String>)>{
    let kept=names(&result["selection"]["kept"])?.into_iter().collect::<BTreeSet<_>>();
    let carry=names(&result["carried_paths"])?.into_iter().collect::<BTreeSet<_>>();
    let mut authors=Vec::new();
    for node in rows{
        let id=node["id"].as_str().context("Missing fresh graph node id")?.to_owned();
        if !kept.contains(&id){continue;}
        let files=names(&node["files"])?.into_iter().filter(|path|!carry.contains(path)).collect::<Vec<_>>();
        if files.is_empty(){continue;}
        let mut after=names(&node["depends_on"])?;
        if let Some(parent)=node["parent"].as_str(){after.insert(0,parent.into());}
        authors.push((id,files,after));
    }
    let by_name=authors.iter().enumerate().map(|(i,row)|(row.0.as_str(),i)).collect::<BTreeMap<_,_>>();
    let mut parent=(0..authors.len()).collect::<Vec<_>>();
    let mut owner=BTreeMap::new();
    for (index,(_,files,_)) in authors.iter().enumerate(){
        for name in files{
            if let Some(&before)=owner.get(name){
                let node=find(&parent,index);
                parent[node]=find(&parent,before);
            }else{owner.insert(name,index);}
        }
    }
    let mut grouped=BTreeMap::new();
    let mut order=Vec::new();
    for (index,(id,files,after)) in authors.iter().enumerate(){
        let root=find(&parent,index);
        let name=&authors[root].0;
        let group=grouped.entry(name.clone()).or_insert_with(||{order.push(name.clone());Group::default()});
        group.caps.push(id.clone());
        group.files.extend(files.iter().cloned());
        for need in after{
            if let Some(&index)=by_name.get(need.as_str()){
                let used=find(&parent,index);
                if used!=root{group.after.insert(authors[used].0.clone());}
            }
        }
    }
    Ok((grouped,order))
}

// Tarjan's deterministic finish order, as in the pin. This lab rejects beyond
// MAX_LAB_GRAPH; recursion is intentionally bounded and not used in runtime.
fn components(names:&BTreeSet<String>,edges:&Links)->Vec<Vec<String>>{
    struct Search<'a>{
        index:BTreeMap<String,usize>,low:BTreeMap<String,usize>,stack:Vec<String>,
        active:BTreeSet<String>,groups:Vec<Vec<String>>,names:&'a BTreeSet<String>,edges:&'a Links,
    }
    fn search(name:&str,state:&mut Search<'_>){
        let idx=state.index.len();
        state.index.insert(name.into(),idx);
        state.low.insert(name.into(),idx);
        state.stack.push(name.into());
        state.active.insert(name.into());
        let links=state.edges.get(name).cloned().unwrap_or_default();
        for other in links.iter().filter(|other|other.as_str()!=name&&state.names.contains(*other)){
            if !state.index.contains_key(other){
                search(other,state);
                let low=state.low[name].min(state.low[other]);
                state.low.insert(name.into(),low);
            }else if state.active.contains(other){
                let low=state.low[name].min(state.index[other]);
                state.low.insert(name.into(),low);
            }
        }
        if state.low[name]==idx{
            let mut group=Vec::new();
            loop{
                let item=state.stack.pop().expect("Tarjan stack owns current node");
                state.active.remove(&item);
                let done=item==name;
                group.push(item);
                if done{break;}
            }
            group.sort();
            state.groups.push(group);
        }
    }
    let mut state=Search{index:BTreeMap::new(),low:BTreeMap::new(),stack:Vec::new(),active:BTreeSet::new(),
        groups:Vec::new(),names,edges};
    for name in names{
        if !state.index.contains_key(name){search(name,&mut state);}
    }
    state.groups
}

#[derive(Default)]
struct Scope{
    caps:Vec<String>,files:Vec<String>,tokens:u64,needs:BTreeSet<usize>,
    layer:usize,cut:Option<String>,part:Option<(usize,usize)>,
}
fn layer(scopes:&[Scope],needs:&BTreeSet<usize>)->usize{
    1+needs.iter().map(|&id|scopes[id].layer).max().unwrap_or(0)
}
fn dot_layer(scope:&Scope)->usize{scope.layer}
fn file_tokens(table:&Value,path:&str)->u64{table[path]["tokens"].as_u64().unwrap_or(0)}
fn tabled(path:&str)->bool{
    let file=path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    [".py",".pyi",".c",".cc",".cpp",".cxx",".c++",".cu",".h",".hh",".hpp",".hxx",".h++",".inl",".ipp",".tcc",".cuh"]
        .iter().any(|suffix|file.ends_with(*suffix))
}
fn target_known(path:&str,edges:&Links)->bool{tabled(path)||edges.contains_key(path)}
fn fits(after:&[BTreeSet<usize>],slot:usize,wanted:&BTreeSet<usize>)->bool{
    let mut reached=BTreeSet::from([slot]);
    let mut stack=vec![slot];
    while let Some(next)=stack.pop(){for &dep in &after[next]{if reached.insert(dep){stack.push(dep);}}}
    wanted.is_subset(&reached)
}
fn group_parts(group:&Group,root:&str,edges:&Links,table:&Value,limit:u64)->Vec<Scope>{
    let mut circles=components(&group.files,edges);
    let mut used=BTreeSet::new();
    for circle in &circles{
        for path in circle{
            for target in edges.get(path).into_iter().flatten(){
                if group.files.contains(target)&&!circle.contains(target){used.insert(target.clone());}
            }
        }
    }
    circles.sort_by_key(|circle|!circle.iter().any(|path|used.contains(path)));
    let mut parts=Vec::<Scope>::new();
    let mut at=BTreeMap::<String,usize>::new();
    let mut after=Vec::<BTreeSet<usize>>::new();
    for circle in circles{
        let together=circle.iter().map(|path|file_tokens(table,path)).sum::<u64>();
        let mut fill=parts.len().checked_sub(1);
        if together<=limit&&circle.iter().all(|p|target_known(p,edges)){
            let wanted=circle.iter().flat_map(|p|edges.get(p).into_iter().flatten()).filter_map(|p|at.get(p).copied())
                .collect::<BTreeSet<_>>();
            fill=(0..parts.len()).find(|&slot|parts[slot].tokens+together<=limit&&fits(&after,slot,&wanted));
        }else if fill.is_some_and(|slot|parts[slot].tokens+together>limit&&limit>=together){fill=None;}
        for path in circle{
            let tokens=file_tokens(table,&path);
            if fill.is_none_or(|slot|parts[slot].tokens+tokens>limit){
                fill=Some(parts.len());
                parts.push(Scope{caps:group.caps.clone(),cut:Some(root.into()),..Default::default()});
                after.push(BTreeSet::new());
            }
            let slot=fill.unwrap();
            parts[slot].files.push(path.clone());
            parts[slot].tokens+=tokens;
            at.insert(path.clone(),slot);
            if !target_known(&path,edges){
                after[slot].extend(0..slot);
            }else{
                after[slot].extend(edges.get(&path).into_iter().flatten().filter_map(|p|at.get(p).copied()).filter(|&n|n<slot));
            }
        }
    }
    parts
}
fn relayer(scopes:&mut [Scope],active:&[usize])->Result<()>{
    let mut pending=active.to_vec();
    let mut assigned=BTreeSet::new();
    while !pending.is_empty(){
        let pos=pending.iter().position(|&id|scopes[id].needs.is_subset(&assigned))
            .context("Rule-2 merged scope dependencies did not form an acyclic placement")?;
        let id=pending.remove(pos);
        scopes[id].layer=layer(scopes,&scopes[id].needs);
        assigned.insert(id);
    }
    Ok(())
}
fn append_unique(target:&mut Vec<String>, extra:Vec<String>){
    for name in extra{if !target.contains(&name){target.push(name);}}
}
fn join_small(scopes:&mut [Scope],active:&mut Vec<usize>,limit:u64)->Result<()>{
    for small in active.clone(){
        if scopes[small].tokens*SMALL>=limit{continue;}
        let low=scopes[small].layer;
        let stands=|host:usize|scopes[host].layer.max(1+scopes[small].needs.iter().filter(|&&other|other!=host)
            .map(|&id|scopes[id].layer).max().unwrap_or(0));
        let mut by_layer=active.clone();
        by_layer.sort_by_key(|&id|scopes[id].layer);
        let mut earlier=by_layer.clone();
        earlier.sort_by_key(|&id|(stands(id), scopes[id].tokens));
        let same=|a:usize,b:usize| if scopes[a].cut==scopes[b].cut{Some(true)}
            else if scopes[a].cut.is_none()||scopes[b].cut.is_none(){Some(false)}else{None};
        let mut chosen=None;
        'pick:for alike in [true,false]{
            for (is_earlier,eligible) in [(false,&by_layer),(true,&earlier)]{
                for &host in eligible{
                    if host==small||scopes[host].tokens+scopes[small].tokens>limit||same(small,host)!=Some(alike){continue;}
                    let high=scopes[host].layer;
                    let fits=if !is_earlier {
                        high>=low&&active.iter().copied().filter(|&id|scopes[id].needs.contains(&small))
                            .all(|id|id==host||scopes[id].layer>high)
                    }else{
                        high<low&&(scopes[small].needs.contains(&host)||(scopes[small].cut.is_some()&&scopes[small].cut==scopes[host].cut))
                            &&active.iter().copied().filter(|&id|scopes[id].needs.contains(&host))
                                .all(|id|id==small||scopes[id].layer>stands(host))
                    };
                    if fits{chosen=Some(host);break 'pick;}
                }
            }
        }
        let Some(host)=chosen else{continue;};
        let merged=std::mem::take(&mut scopes[small]);
        append_unique(&mut scopes[host].caps,merged.caps);
        append_unique(&mut scopes[host].files,merged.files);
        scopes[host].tokens+=merged.tokens;
        if merged.cut.is_some(){scopes[host].cut=merged.cut;}
        active.retain(|&id|id!=small);
        for &id in active.iter(){
            if scopes[id].needs.remove(&small)&&id!=host{scopes[id].needs.insert(host);}
            if id==host{
                scopes[id].needs.extend(merged.needs.iter().copied().filter(|other|*other!=host&&*other!=small));
            }
        }
        relayer(scopes,active)?;
    }
    Ok(())
}
pub(crate) fn projection(
    rows:&[Value], measured:&Value, source:&Value, plan:&Value, limit_override:&Value
)->Result<Value>{
    ensure!(rows.len()<=MAX_LAB_GRAPH && source.as_object().is_some_and(|table|table.len()<=MAX_LAB_GRAPH),
        "The test-only rule-2 graph exceeds its bounded fixture size");
    ensure!(plan["scopes"]["rule"].as_u64()==Some(2),"Only current rule-2 source cuts are supported by this audit");
    let limit=if limit_override.is_null(){plan["scopes"]["max_tokens"].as_u64().unwrap_or(0).min(MAX_RULE2_TOKENS)}
        else{limit_override.as_u64().unwrap_or(0)};
    ensure!((1..=MAX_RULE2_TOKENS).contains(&limit),"Missing or unreasonable test rule-2 scope limit");
    let table=&measured["inventory"];
    let mut edges=Links::new();
    for table in [&plan["file_imports"],&plan["scopes"]["includes"]]{
        if let Some(rows)=table.as_object(){
            for (file,targets) in rows{edges.insert(file.clone(),names(targets)?.into_iter().collect());}
        }
    }

    let (groups,mut pending)=groups(rows,plan)?;
    let graph=groups.iter().map(|(root,group)|(root.clone(),group.after.clone())).collect::<Links>();
    let graph_names=graph.keys().cloned().collect::<BTreeSet<_>>();
    let circles=components(&graph_names,&graph).into_iter().filter(|circle|circle.len()>1)
        .map(|circle|circle.iter().flat_map(|root|groups[root].caps.iter().cloned()).collect::<BTreeSet<_>>())
        .collect::<Vec<_>>();
    let mut order=Vec::new();
    let mut placed=BTreeSet::new();
    while !pending.is_empty(){
        let index=pending.iter().position(|root|groups[root].after.is_subset(&placed)).unwrap_or(0);
        let root=pending.remove(index);
        placed.insert(root.clone());
        order.push(root);
    }
    let mut scopes=Vec::<Scope>::new();
    let mut active=Vec::<usize>::new();
    let mut held=BTreeMap::<String,Vec<usize>>::new();
    for root in order{
        let group=&groups[&root];
        let tokens=group.files.iter().map(|path|file_tokens(table,path)).sum::<u64>();
        let needed=group.after.iter().flat_map(|id|held.get(id).into_iter().flatten().copied()).collect::<BTreeSet<_>>();
        if tokens>limit&&group.files.len()>1 {
            let parts=group_parts(group,&root,&edges,table,limit);
            let mut previous=Vec::<usize>::new();
            for mut new in parts{
                let mut own=needed.clone();
                if new.files.iter().all(|path|target_known(path,&edges)){
                    let targets=new.files.iter().flat_map(|path|edges.get(path).into_iter().flatten()).collect::<BTreeSet<_>>();
                    own.extend(previous.iter().copied().filter(|&id|scopes[id].files.iter().any(|file|targets.contains(file))));
                }else{own.extend(previous.iter().copied());}
                new.layer=layer(&scopes,&own);
                new.needs=own;
                let id=scopes.len();
                active.push(id);
                previous.push(id);
                scopes.push(new);
            }
            held.insert(root,previous);
            continue;
        }
        let top=layer(&scopes,&needed);
        let mut by_layer=active.clone();
        by_layer.sort_by_key(|&id|dot_layer(&scopes[id]));
        let suitable=by_layer.iter().copied().find(|&id|{
            let possible=&scopes[id];
            possible.cut.is_none()&&possible.tokens+tokens<=limit&&possible.layer<=top
                &&needed.iter().all(|&need|need==id||scopes[need].layer<possible.layer)
        });
        let id=suitable.unwrap_or_else(||{
            let next=scopes.len();scopes.push(Scope{layer:1,..Default::default()});active.push(next);next
        });
        held.insert(root,vec![id]);
        scopes[id].caps.extend(group.caps.iter().cloned());
        scopes[id].files.extend(group.files.iter().cloned());
        scopes[id].tokens+=tokens;
        scopes[id].needs.extend(needed.into_iter().filter(|&other|other!=id));
        scopes[id].layer=scopes[id].layer.max(layer(&scopes,&scopes[id].needs));
    }
    join_small(&mut scopes,&mut active,limit)?;
    active.sort_by_key(|&id|scopes[id].layer);
    let mut cuts=BTreeMap::<String,Vec<usize>>::new();
    for &id in &active{if let Some(root)=scopes[id].cut.as_ref(){cuts.entry(root.clone()).or_default().push(id);}}
    for parts in cuts.values(){
        for (index,&id) in parts.iter().enumerate(){scopes[id].part=Some((index+1,parts.len()));}
    }
    let index=active.iter().enumerate().map(|(n,&id)|(id,n)).collect::<BTreeMap<_,_>>();
    let mut internal=Vec::new();
    let mut public=Vec::new();
    for (number,id) in active.into_iter().enumerate(){
        let scope=&scopes[id];
        let after=scope.needs.iter().filter_map(|need|index.get(need).copied()).filter(|other|*other<number)
            .collect::<BTreeSet<_>>().into_iter().map(|n|format!("scope-{}",n+1)).collect::<Vec<_>>();
        let mut row=json!({"id":format!("scope-{}",number+1),"capabilities":scope.caps,"tokens":scope.tokens,"after":after});
        if let Some((part,parts))=scope.part{row["part"]=part.into();row["parts"]=parts.into();}
        public.push(row.clone());
        row["files"]=json!(scope.files);
        internal.push(row);
    }
    Ok(json!({"internal":internal,"public":public,"circles":circles}))
}
pub(crate) fn warnings(base:&Value, projected:&Value)->Result<Value>{
    let mut found=names(base)?;
    for circle in projected["circles"].as_array().context("Missing graph circles")?{
        let text=format!("These capabilities build on each other in a circle (parent, depends_on; capabilities that share a file count as one), so the manifest's order decides which of them is written first: {}",names(circle)?.join(", "));
        if !found.contains(&text){found.push(text);}
    }
    Ok(json!(found))
}


// Original pre-rule packing, for the uncut historical receipts verified by
// this lab. No modern SCC placement, layer merging, or fabricated cut key.
pub(crate) fn historical_unsplit(rows:&[Value],measured:&Value,replayed:&Value,projection:&Value)->Result<Value>{
    ensure!(replayed.get("scopes").is_none(),"Expected actual pre-rule plan for historical placement");
    let limit=if replayed.get("file_imports").is_some(){MAX_RULE2_TOKENS}else{45_000};
    let (groups,mut pending)=groups(rows,projection)?;
    let mut placed=BTreeSet::new();
    let mut scopes=Vec::<(Scope,Vec<String>)>::new();
    let mut held=BTreeMap::new();
    while !pending.is_empty(){
        let index=pending.iter().position(|root|groups[root].after.is_subset(&placed)).unwrap_or(0);
        let root=pending.remove(index);
        placed.insert(root.clone());
        let group=&groups[&root];
        let tokens=group.files.iter().map(|file|file_tokens(&measured["inventory"],file)).sum::<u64>();
        ensure!(tokens<=limit||group.files.len()<=1,"Historical file-group splits are outside the approved replay fixture scope");
        if scopes.last().is_none_or(|(s,_)|s.tokens+tokens>limit){
            scopes.push((Scope::default(),Vec::new()));
        }
        held.insert(root.clone(),scopes.len()-1);
        let (scope,owned)=scopes.last_mut().expect("A group always has an active scope");
        scope.tokens+=tokens;
        scope.files.extend(group.files.iter().cloned());
        scope.caps.extend(group.caps.iter().cloned());
        owned.push(root);
    }
    Ok(json!(scopes.into_iter().enumerate().map(|(index,(scope,owned))|{
        let after=owned.iter().flat_map(|root|groups[root].after.iter()).filter_map(|dep|held.get(dep).copied())
            .filter(|&earlier|earlier<index).collect::<BTreeSet<_>>().into_iter()
            .map(|n|format!("scope-{}",n+1)).collect::<Vec<_>>();
        json!({"id":format!("scope-{}",index+1),"capabilities":scope.caps,"tokens":scope.tokens,"files":scope.files,"after":after})
    }).collect::<Vec<_>>()))
}
