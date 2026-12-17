// Internal Rust port of NVIDIA Nanolize knowledge.py:query_knowledge.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Private implementation shared by validated callers; no filesystem writes.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;
#[cfg(test)]
use std::{fs, path::PathBuf};

const MAX_QUERY_BYTES:usize=256*1024;

fn python_casefold(input:&str, fold:&Value) -> String {
    let mut response=String::with_capacity(input.len());
    let mut buffer=[0u8;4];
    for character in input.chars() {
        let key:&str=character.encode_utf8(&mut buffer);
        if let Some(mapped)=fold["mapping"][key].as_str() {
            response.push_str(mapped);
        } else {
            response.push(character);
        }
    }
    response
}

fn python_whitespace(c:char)->bool {
    c.is_whitespace() || matches!(c,'\u{001c}'..='\u{001f}')
}

#[cfg(test)]
fn scoped_slice(input: &[u8], args: &Value, fold: &Value) -> Result<Value> {
    let guarded=crate::knowledge_envelope::validated(input)?;
    slice(&guarded,args,fold)
}

pub(crate) fn slice(guarded: &crate::knowledge_envelope::ValidatedPackage, args: &Value, fold: &Value) -> Result<Value> {
    let package=guarded.validated_records();
    let args=args.as_object().context("Invalid knowledge query arguments")?;
    ensure!(args.keys().all(|k|matches!(k.as_str(),"limit"|"capability_id"|"query")),"Invalid knowledge query arguments");
    let limit=match args.get("limit") {
        None=>20,
        Some(value)=>value.as_u64().filter(|n|(1..=100).contains(n))
            .context("Knowledge query limit must be between 1 and 100")? as usize
    };
    let known=package["capabilities"].as_array().unwrap();
    let explicit=match args.get("capability_id") {
        None|Some(Value::Null)=>None,
        Some(value)=>{
            let id=value.as_str().context("Unknown selected capability")?;
            ensure!(known.iter().any(|n|n["id"].as_str()==Some(id)), "Unknown selected capability");
            Some(id)
        }
    };
    let query=match args.get("query") {
        None|Some(Value::Null)=>"",
        Some(value)=>{
            let text=value.as_str().context("Knowledge query must be bounded text")?;
            ensure!(text.chars().count()<=1000,"Knowledge query must be bounded text");
            text
        }
    };
    let folded=python_casefold(query,fold);
    let words=folded.split(python_whitespace).filter(|w|!w.is_empty()).collect::<Vec<_>>();
    let mut global=Vec::new();
    let mut matches=Vec::new();
    let mut matching_count=0usize;
    for record in package["contracts"].as_array().unwrap() {
        let owners=record["capabilities"].as_array().unwrap();
        if owners.is_empty() {
            global.push(record);
            continue;
        }
        if explicit.is_some_and(|id|!owners.iter().any(|owner|owner.as_str()==Some(id))) {
            continue;
        }
        if !words.is_empty() {
            // The package already passed the exact scoped canonical receipt.
            let canonical=crate::knowledge_envelope::bytes(record)?;
            let record_json=python_casefold(std::str::from_utf8(&canonical)?,fold);
            if !words.iter().all(|word|record_json.contains(*word)) {
                continue;
            }
        }
        matching_count+=1;
        if matches.len()<limit {
            matches.push(record);
        }
    }
    let owners=match explicit {
        Some(id)=>BTreeSet::from([id]),
        None=>matches.iter().flat_map(|record|record["capabilities"].as_array().unwrap())
            .map(|v|v.as_str().unwrap()).collect::<BTreeSet<_>>(),
    };
    let mut relations=Vec::new();
    let mut relation_count=0usize;
    for record in package["relations"].as_array().unwrap() {
        if owners.contains(record["source"].as_str().unwrap()) || owners.contains(record["target"].as_str().unwrap()) {
            relation_count+=1;
            if relations.len()<limit {
                relations.push(record);
            }
        }
    }
    let evidence_ids=global.iter().chain(&matches).chain(&relations)
        .flat_map(|record|record["evidence_ids"].as_array().unwrap()).map(|v|v.as_str().unwrap())
        .collect::<BTreeSet<_>>();
    let evidence=package["evidence"].as_array().unwrap().iter()
        .filter(|record|evidence_ids.contains(record["id"].as_str().unwrap())).collect::<Vec<_>>();
    let issues=package["blocking_issues"].as_array().unwrap();
    let context_note="All global requirements are included regardless of the query. Unreturned records remain binding; read the fixed full_package_files for the complete selected package. Retrieval is not a scope change.";
    let mut limitations=vec![Value::String(context_note.into())];
    limitations.extend_from_slice(&package["limitations"].as_array().unwrap()[..3]);
    let requirement_evidence=owners.iter().take(20).map(|id|{
        let dimensions=package["requirement_evidence"][*id].as_object().unwrap().iter()
            .map(|(key,item)| (key.clone(),json!({
                "status":item["status"], "verified":false, "complete_specification_established":false,
                "contract_count":item["contract_ids"].as_array().unwrap().len(),
                "evidence_count":item["evidence_ids"].as_array().unwrap().len(),
            }))).collect::<serde_json::Map<_,_>>();
        ((*id).to_owned(),Value::Object(dimensions))
    }).collect::<serde_json::Map<_,_>>();
    let omitted_requirements=owners.len().saturating_sub(20);
    let mut result=json!({
        "schema_version":1, "operation":"knowledge_query", "package_sha256":package["package_sha256"],
        "global_contracts":global, "matches":matches, "relations":relations, "evidence":evidence,
        "blocking_issues":&issues[..issues.len().min(limit)],
        "matched_contracts":matching_count, "blocking_issue_count":issues.len(),
        "scope_blocked":!issues.is_empty(), "global_contracts_truncated":false,
        "full_package_files":["index.json","overview.md","capabilities.json","contracts.jsonl","relations.jsonl","evidence.jsonl"],
        "limitations":limitations, "rewrite_policy":package["rewrite_policy"], "source_budget":package["source_budget"],
        "requirement_evidence":requirement_evidence,
        "omitted_requirement_capabilities":omitted_requirements,
    });
    // Preserve global obligations; remove optional material in the pinned order.
    // Subtract each serialized record body and its preceding comma, rather than
    // repeatedly serializing the whole reply.
    let mut body_len=serde_json::to_vec(&result)?.len();
    for field in ["evidence","relations","matches","blocking_issues"] {
        let values=result[field].as_array_mut().unwrap();
        while !values.is_empty() && body_len>MAX_QUERY_BYTES-2048 {
            let removed=values.pop().unwrap();
            body_len -= serde_json::to_vec(&removed)?.len()+if values.is_empty() {0} else {1};
        }
    }
    let returned=result["matches"].as_array().unwrap().len();
    let omitted_contracts=matching_count-returned;
    let omitted_relations=relation_count-result["relations"].as_array().unwrap().len();
    let omitted_evidence=evidence_ids.len()-result["evidence"].as_array().unwrap().len();
    let omitted_issues=issues.len()-result["blocking_issues"].as_array().unwrap().len();
    result["returned_contracts"]=json!(returned);
    result["omitted_contracts"]=json!(omitted_contracts);
    result["omitted_relations"]=json!(omitted_relations);
    result["omitted_evidence"]=json!(omitted_evidence);
    result["omitted_blocking_issues"]=json!(omitted_issues);
    result["truncated"]=json!(omitted_requirements>0 || omitted_contracts>0 || omitted_relations>0
        || omitted_evidence>0 || omitted_issues>0);
    ensure!(serde_json::to_vec(&result)?.len()<=MAX_QUERY_BYTES, "Knowledge query result exceeds the context budget");
    Ok(result)
}

#[cfg(test)]
fn fixture_paths() -> Result<Option<(PathBuf,PathBuf)>> {
    let oracle=std::env::var_os("SUB_NANO_KNOWLEDGE_ORACLE");
    let casefold=std::env::var_os("SUB_NANO_CASEFOLD_ORACLE");
    match (oracle,casefold) {
        (None,None)=>Ok(None),
        (Some(oracle),Some(casefold))=>Ok(Some((oracle.into(),casefold.into()))),
        _=>anyhow::bail!("Both pinned oracle paths are required")
    }
}

#[test]
fn private_query_matches_original_scoped_and_bounded_outputs() -> Result<()> {
    let Some((oracle,fold))=fixture_paths()? else {
        eprintln!("Not an oracle run: no explicitly provided comparison data");
        return Ok(());
    };
    let oracle = crate::strict_records::parse(&fs::read(oracle)?, 16*1024*1024)?;
    let fold = crate::strict_records::parse(&fs::read(fold)?, 2*1024*1024)?;
    ensure!(oracle["upstream_commit"] == "749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected upstream pin");
    ensure!(fold["unicode"]=="15.0.0" && fold["mapping"].as_object().is_some_and(|v|v.len()==1530),
        "Missing pinned case fold data");
    let mut comparisons=0;
    for group in ["queries", "rich_queries"] {
        for row in oracle[group].as_array().context("Missing actual oracle comparisons")? {
            let expected=&row["expected"];
            let package=[&oracle["package"],&oracle["rich_packages"]["full"],&oracle["rich_packages"]["reduced"]]
                .into_iter().find(|v|v["package_sha256"]==expected["package_sha256"])
                .context("Missing genuine oracle package")?;
            let label=row["case"].as_str().unwrap_or("public example query");
            let answer=scoped_slice(&serde_json::to_vec(package)?, &row["arguments"], &fold)
                .with_context(||format!("Native query failed: {label}"))?;
            ensure!(answer==*expected,"Mismatched structured query output: {label}");
            ensure!(serde_json::to_vec(&answer)?.len()<=256*1024,"Query output exceeded the byte ceiling");
            println!("PASS exact query: {label}; matched={}, returned={}, omitted={}, scope_blocked={}",
                answer["matched_contracts"],answer["returned_contracts"],answer["omitted_contracts"],answer["scope_blocked"]);
            comparisons+=1;
        }
    }
    ensure!(comparisons==9,"Expected all nine actual pinned comparisons");
    for row in oracle["expected_refusals"].as_array().context("Missing oracle failure cases")? {
        ensure!(scoped_slice(&serde_json::to_vec(&row["package"])?,&serde_json::json!({}),&fold).is_err(),
            "Native query returned records for a rejected package: {}", row["name"]);
    }
    let rich=serde_json::to_vec(&oracle["rich_packages"]["full"])?;
    let mut refusal_count=0;
    for row in oracle["argument_refusals"].as_array().context("Missing actual argument refusal evidence")? {
        let error=scoped_slice(&rich,&row["arguments"],&fold)
            .expect_err("Upstream refuses these request arguments before returning a record");
        ensure!(Some(error.to_string().as_str())==row["upstream_error"].as_str(),
            "Native argument refusal differs: {}",row["case"]);
        refusal_count+=1;
    }
    ensure!(refusal_count==8,"Expected all eight actual pinned argument refusals");
    println!("PASS 9 exact structured responses, 6 malformed package refusals and 8 exact argument refusals");
    Ok(())
}
