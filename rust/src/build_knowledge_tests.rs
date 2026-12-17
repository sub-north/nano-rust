use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_BUILD_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}


use serde_json::{json,Map};
use std::{collections::BTreeSet,sync::LazyLock};

// Native test-only port of NVIDIA Nanolize knowledge.py:build_knowledge,
// normalize_knowledge and their canonical binding at 749b983b05.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
const LIBRARY:&[&str]=&["schema_version","overview","source_binding","capabilities_sha256","contracts","relations","evidence"];
const BINDING:&[&str]=&["graph_sha256","content_sha256","git_head"];
const EVIDENCE_KINDS:&[&str]=&["graph","review","observation","documentation"];
const RELATION_KINDS:&[&str]=&["required","related","hierarchy","tested_by"];
const RECORDS:[(&str,usize);3]=[("contracts",10_000),("relations",50_000),("evidence",50_000)];
const GRAPH_ENRICHMENT:&str="A graph-contract manifest takes no enrichment: its knowledge is what its graph states, and planning refuses a library with anything else. State what an author needs in the capabilities' descriptions, features and interface entries, and build without an enrichment.";
const STALE:&str="Knowledge capability semantics are stale. Remove the old knowledge field, review independent enrichment, and rebuild the library explicitly.";
const EARLIER:&str="This was written by an earlier version of nanolize: the knowledge holds test facts. This version writes no test facts and lends the original's source to every author call, and it reads no plan, job, bundle or report of the earlier kind. Use the version that wrote it, or start a new run with this one.";
static PUBLIC_PROMPTS:LazyLock<Value>=LazyLock::new(||serde_json::from_str(include_str!(
    "../../verification/fixtures/prompts/prompts.json")).expect("embedded pinned public knowledge catalog"));
pub(super) fn prompt(key:&str)->Result<String>{
    let lines=PUBLIC_PROMPTS["prompts"][key]["text"].as_array().context("Missing pinned knowledge prompt")?;
    lines.iter().map(|line|{
        if let Some(text)=line.as_str(){return Ok(text.to_owned());}
        line.as_array().context("Invalid pinned knowledge prompt")?.iter()
            .map(|part|part.as_str().context("Invalid pinned prompt sentence"))
            .collect::<Result<Vec<_>>>().map(|p|p.join(" "))
    }).collect::<Result<Vec<_>>>().map(|p|p.join("\n"))
}
fn bounded(value:&Value)->Result<()>{
    ensure!(super::bytes(value)?.len()<=super::MAX_PACKAGE,"Knowledge exceeds the size limit");
    Ok(())
}
fn identity(value:&Value)->Result<String>{Ok(crate::snapshot::sha(&super::bytes(value)?))}
pub(super) fn opaque(prefix:&str,fields:Value)->Result<String>{Ok(format!("{prefix}-{}",&identity(&fields)?[..24]))}
fn default_array<'a>(row:&'a Value,key:&str,limit:usize)->Result<&'a [Value]>{
    match row.get(key){Some(value)=>super::array(value,limit,key),None=>Ok(&[])}
}
fn validation_binding(value:&Value)->Result<Value>{
    let object=super::fields(value,&[],BINDING,"source binding")?;
    if object.is_empty(){return Ok(json!({}));}
    ensure!(object.len()==3,"Knowledge source binding must be complete");
    ensure!(super::hash(&value["graph_sha256"],64,64) && super::hash(&value["content_sha256"],64,64)
        && super::hash(&value["git_head"],40,64),"Invalid knowledge source digest");
    Ok(value.clone())
}
fn source_binding(understanding:&Value)->Result<Value>{
    if understanding.is_null(){return Ok(json!({}));}
    ensure!(understanding.is_object()&&understanding["source"].is_object(),"Invalid knowledge source binding");
    validation_binding(&json!({"graph_sha256":understanding["graph_sha256"],
        "content_sha256":understanding["source"]["content_sha256"],"git_head":understanding["source"]["git_head"]}))
}
fn semantic_digest(manifest:&Value,nodes:&[Value])->Result<String>{
    let mut clean=Vec::new();
    let empty=json!("");
    let no=json!(false);
    for node in nodes{
        let mut depends=default_array(node,"depends_on",500)?.iter()
            .map(|value|value.as_str().context("Invalid semantic dependency")).collect::<Result<Vec<_>>>()?;
        depends.sort();
        let features=default_array(node,"features",500)?.iter().map(|f|json!({"id":f["id"],"label":f["label"],
            "description":f.get("description").unwrap_or(&empty)})).collect::<Vec<_>>();
        clean.push(json!({"id":node["id"],"label":node.get("label").unwrap_or(&node["id"]),
            "description":node.get("description").unwrap_or(&empty),"parent":node["parent"],
            "required":node.get("required").unwrap_or(&no),"depends_on":depends,"features":features}));
    }
    clean.sort_by(|a,b|a["id"].as_str().cmp(&b["id"].as_str()));
    identity(&json!({"name":manifest.get("name").unwrap_or(&empty),
        "goal":manifest.get("goal").unwrap_or(&empty),"capabilities":clean}))
}
fn normalized(library:&Value, ids:&[&Value],understanding:&Value)->Result<Value>{
    bounded(library)?;
    let known=ids.iter().map(|value|super::identifier(value)).collect::<Result<BTreeSet<_>>>()?;
    ensure!(!known.is_empty()&&known.len()<=500,"Invalid capability identifiers for knowledge");
    super::fields(library,LIBRARY,&[],"knowledge")?;
    ensure!(library["schema_version"].as_u64()==Some(1),"Unsupported knowledge schema_version");
    let digest=&library["capabilities_sha256"];
    ensure!(super::hash(digest,64,64),"Invalid capability semantics digest");
    let binding=validation_binding(&library["source_binding"])?;
    ensure!(binding==source_binding(understanding)?,"Knowledge source binding differs from understanding");

    let mut evidence_ids=BTreeSet::new();
    let mut evidence=Vec::new();
    for item in super::array(&library["evidence"],50_000,"evidence")?{
        super::fields(item,&["id","kind","description"],&[],"evidence")?;
        let id=super::identifier(&item["id"])?;
        ensure!(evidence_ids.insert(id)&&item["kind"].as_str().is_some_and(|v|EVIDENCE_KINDS.contains(&v)),
            "Duplicate evidence or invalid evidence kind");
        let description=super::text(&item["description"],8000,&format!("evidence {id} description"))?;
        crate::knowledge_privacy::check_evidence_description(description)?;
        evidence.push(json!({"id":id,"kind":item["kind"],"description":description}));
    }

    let mut contracts=Vec::new();
    let mut contract_ids=BTreeSet::new();
    let empty=json!({});
    let mut globals=0usize;
    let mut global_bytes=0usize;
    for entry in super::array(&library["contracts"],10_000,"contracts")?{
        ensure!(entry.get("tested_by").is_none()&&entry.get("cases").is_none(),"{EARLIER}");
        super::fields(entry,&["id","capabilities","kind","statement","status","evidence_ids"],&["details"],"contract")?;
        let id=super::identifier(&entry["id"])?;
        ensure!(contract_ids.insert(id),"Duplicate contract identifier");
        let kind=entry["kind"].as_str().filter(|v|super::KINDS.contains(v)).context("Invalid contract kind or status")?;
        let status=entry["status"].as_str().filter(|v|super::STATUS.contains(v)).context("Invalid contract kind or status")?;
        ensure!(kind!="unknown"||status=="unknown","Unknown contracts must have unknown status");
        let caps=super::refs(&entry["capabilities"],&known,"contract capabilities")?;
        let statement=super::text(&entry["statement"],8000,&format!("contract {id} statement"))?;
        ensure!(!statement.trim().is_empty(),"Contract statement cannot be empty");
        let fields=super::fields(entry.get("details").unwrap_or(&empty),&[],super::DETAIL_FIELDS,"contract details")?;
        let mut details=Map::new();
        for (kind,entries) in fields{
            let values=super::array(entries,32,"contract details")?.iter().enumerate()
                .map(|(n,value)|super::text(value,2000,&format!("contract {id} details.{kind}[{n}]")))
                .collect::<Result<Vec<_>>>()?;
            details.insert(kind.clone(),json!(values));
        }
        let related=super::refs(&entry["evidence_ids"],&evidence_ids,"contract evidence")?;
        ensure!(!matches!(status,"observed"|"extracted")||!related.is_empty(),
            "Observed/extracted contracts need provenance evidence");
        let item=json!({"id":id,"capabilities":caps,"kind":kind,"statement":statement,"status":status,
            "evidence_ids":related,"details":details});
        let bytes=super::bytes(&item)?.len();
        ensure!(bytes<=16384,"Contract exceeds the per-record context budget");
        if caps.is_empty(){globals+=1;global_bytes+=bytes;}
        contracts.push(item);
    }
    ensure!(globals<=128&&global_bytes<=65536,"Global requirements exceed the always-included context budget");

    let mut relations=Vec::new();
    let mut relation_ids=BTreeSet::new();
    for item in super::array(&library["relations"],50_000,"relations")?{
        super::fields(item,&["id","source","target","kind","status","evidence_ids"],&[],"relation")?;
        let id=super::identifier(&item["id"])?;
        ensure!(relation_ids.insert(id),"Duplicate relation identifier");
        let source=item["source"].as_str().filter(|v|known.contains(v)).context("Unknown or identical relation endpoints")?;
        let target=item["target"].as_str().filter(|v|*v!=source&&known.contains(v)).context("Unknown or identical relation endpoints")?;
        let kind=item["kind"].as_str().filter(|v|RELATION_KINDS.contains(v)).context("Invalid relation kind or status")?;
        let status=item["status"].as_str().filter(|v|super::STATUS.contains(v)).context("Invalid relation kind or status")?;
        ensure!(kind!="required"||status=="reviewed","Required knowledge relationships need explicit review");
        relations.push(json!({"id":id,"source":source,"target":target,"kind":kind,"status":status,
            "evidence_ids":super::refs(&item["evidence_ids"],&evidence_ids,"relation evidence")?}));
    }
    for list in [&mut contracts,&mut relations,&mut evidence]{
        list.sort_by(|a,b|a["id"].as_str().cmp(&b["id"].as_str()));
    }
    let output=json!({"schema_version":1,"overview":super::text(&library["overview"],8000,"overview")?,
        "source_binding":binding,"capabilities_sha256":digest,"contracts":contracts,"relations":relations,"evidence":evidence});
    bounded(&output)?;
    Ok(output)
}

pub(super) fn build(manifest:&Value,enrichment:Option<&Value>)->Result<Value>{
    bounded(manifest)?;
    let nodes=super::array(&manifest["capabilities"],500,"capabilities")?;
    let graph=nodes.iter().any(|node|node.get("surface").is_some());
    ensure!(!graph||enrichment.is_none(),"{GRAPH_ENRICHMENT}");
    ensure!(!graph,"Graph-contract generation is outside the bounded plain knowledge producer");
    let ids=nodes.iter().map(|node|&node["id"]).collect::<Vec<_>>();
    let empty=json!("");
    for node in nodes{
        let id=node["id"].as_str().context("Invalid knowledge identifier")?;
        super::text(node.get("label").unwrap_or(&node["id"]),8000,&format!("capability {id} label"))?;
        super::text(node.get("description").unwrap_or(&empty),8000,&format!("capability {id} description"))?;
        for (index,feature) in default_array(node,"features",500)?.iter().enumerate(){
            super::text(&feature["label"],8000,&format!("capability {id} features[{index}].label"))?;
            super::text(feature.get("description").unwrap_or(&empty),8000,&format!("capability {id} features[{index}].description"))?;
        }
    }
    let understanding=&manifest["understanding"];
    let digest=semantic_digest(manifest,nodes)?;
    let mut library=if !manifest["knowledge"].is_null(){
        let reused=normalized(&manifest["knowledge"],&ids,understanding)?;
        ensure!(reused["capabilities_sha256"].as_str()==Some(digest.as_str()),"{STALE}");
        reused
    }else{
        let default_goal=json!("Implement the selected semantic requirements.");
        let overview=super::text(manifest.get("goal").unwrap_or(&default_goal),8000,"overview")?;
        let review=opaque("e",json!(["manifest-semantic-review"]))?;
        let mut evidence=vec![json!({"id":review,"kind":"review",
            "description":"Host-authored capability summaries; no behavior execution is implied."})];
        let mut contracts=Vec::new();
        let mut relations=Vec::new();
        let unknown=prompt("shared.knowledge.statement.unestablished")?;
        for node in nodes{
            let id=node["id"].as_str().context("Invalid knowledge identifier")?;
            let mut statements=vec![node["description"].as_str().filter(|v|!v.is_empty())
                .or_else(||node["label"].as_str()).unwrap_or(id)];
            statements.extend(default_array(node,"features",500)?.iter().map(|f|
                f["description"].as_str().filter(|v|!v.is_empty()).or_else(||f["label"].as_str()).unwrap_or("")));
            for (index,statement) in statements.into_iter().enumerate(){
                let v=json!(statement);
                contracts.push(json!({"id":opaque("c",json!([id,index]))?,"capabilities":[id],
                    "kind":"behavior","statement":super::text(&v,8000,"knowledge text")?,"status":"reviewed",
                    "evidence_ids":[review],"details":{}}));
            }
            contracts.push(json!({"id":opaque("u",json!([id]))?,"capabilities":[id],"kind":"unknown",
                "statement":unknown,"status":"unknown","evidence_ids":[],"details":{}}));
        }
        for node in nodes{
            let id=&node["id"];
            for to in default_array(node,"depends_on",500)?{
                relations.push(json!({"id":opaque("r",json!([id,to,"required"]))?,
                    "source":id,"target":to,"kind":"required","status":"reviewed","evidence_ids":[review]}));
            }
        }
        for edge in default_array(understanding,"relations",50_000)?{
            if edge["kind"]!="related"{continue;}
            let from=edge["source"].as_str().context("Unknown or identical relation endpoints")?;
            let to=edge["target"].as_str().context("Unknown or identical relation endpoints")?;
            let code=opaque("e",json!([from,to,"related","extracted"]))?;
            let mut counts=edge["counts"].as_object().into_iter().flatten().map(|(kind,n)|{
                let number=n.as_u64().context("Invalid bound reference count")?;
                Ok((kind,number))
            }).collect::<Result<Vec<_>>>()?;
            counts.sort_by(|a,b|a.0.cmp(b.0));
            let counted=counts.into_iter().map(|(kind,n)|format!("{kind} {n}")).collect::<Vec<_>>().join(", ");
            let slot=if counted.is_empty(){String::new()}else{format!(": {counted}")};
            let text=prompt("shared.knowledge.statement.related_references")?.replacen("${counted}",&slot,1);
            evidence.push(json!({"id":code,"kind":"graph","description":text}));
            relations.push(json!({"id":opaque("r",json!([from,to,"related"]))?,"source":from,"target":to,
                "kind":"related","status":"extracted","evidence_ids":[code]}));
        }
        json!({"schema_version":1,"overview":overview,"source_binding":source_binding(understanding)?,
            "capabilities_sha256":digest,"contracts":contracts,"relations":relations,"evidence":evidence})
    };

    if let Some(enrichment)=enrichment{
        bounded(enrichment)?;
        super::fields(enrichment,&["schema_version"],&["overview","source_binding","contracts","relations","evidence"],"knowledge enrichment")?;
        ensure!(enrichment["schema_version"].as_u64()==Some(1),"Unsupported enrichment schema_version");
        if let Some(binding)=enrichment.get("source_binding"){
            ensure!(*binding==library["source_binding"],"Enrichment source binding differs from the selected graph");
        }
        if let Some(overview)=enrichment.get("overview"){library["overview"]=overview.clone();}
        for (key,limit) in RECORDS{
            let rows=default_array(enrichment,key,limit)?;
            library[key].as_array_mut().context("Missing native library record set")?.extend(rows.iter().cloned());
        }
    }
    normalized(&library,&ids,understanding)
}

#[test]
fn native_build_knowledge_original_canonical_libraries()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["cases"].as_array().context("Missing original knowledge compiler inputs")?;
    ensure!(rows.len()==8,"Expected eight original scenarios");
    let mut errors=Vec::new();
    for row in rows{
        let output=build(&row["manifest"],row.get("enrichment").filter(|v|!v.is_null())).and_then(|actual|{
            ensure!(actual==row["expected"],"Original library differs from independently built native records");
            let bytes=super::bytes(&actual)?;
            ensure!(Some(bytes.as_slice())==row["canonical"].as_str().map(str::as_bytes),"Canonical UTF-8 output differs");
            ensure!(Some(crate::snapshot::sha(&bytes).as_str())==row["sha256"].as_str(),"Canonical library SHA-256 differs");
            Ok(actual)
        });
        match output{
            Ok(actual)=>println!("PASS native canonical knowledge library: {}; contracts={}; relations={}; evidence={}",
                row["case"],actual["contracts"].as_array().map_or(0,Vec::len),actual["relations"].as_array().map_or(0,Vec::len),
                actual["evidence"].as_array().map_or(0,Vec::len)),
            Err(error)=>errors.push(format!("{}: {error}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn native_build_knowledge_original_privacy_binding_schema_refusals()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["negatives"].as_array().context("Missing original semantic refusal controls")?;
    ensure!(rows.len()==20,"Expected all twenty original schema/provenance/graph refusals");
    let mut errors=Vec::new();
    for row in rows{
        let error=build(&row["manifest"],row.get("enrichment").filter(|v|!v.is_null())).err().map(|err|err.to_string());
        if error.as_deref()==row["error"].as_str(){
            println!("PASS native exact original knowledge refusal: {}",row["case"]);
        }else{errors.push(format!("{}: {:?}; original={}",row["case"],error,row["error"]));}
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}
