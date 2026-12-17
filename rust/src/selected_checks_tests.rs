use anyhow::{Context,Result,ensure};
use serde_json::{Value,json};
use std::{collections::{BTreeMap,BTreeSet},fs,path::Path};


// Derived from NVIDIA Nanolize capabilities.py:classify_checks and
// recovered_tests.py:is_recovered_check, pinned at 749b983b05.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
const RECOVERED_TEST_PREFIX:&str="test_nanolize_recovered_";

fn string_list<'a>(owner:&'a Value,key:&str,label:&str)->Result<Vec<&'a str>>{
    let mut distinct=BTreeSet::new();
    let message=||format!("{label} must be a list of nonempty strings");
    let Some(raw)=owner.get(key) else {return Ok(Vec::new());};
    let mut found=Vec::new();
    for value in raw.as_array().with_context(||message())?{
        let part=value.as_str().filter(|v|!v.is_empty()).with_context(||message())?;
        ensure!(distinct.insert(part),"{label} cannot contain duplicates");
        found.push(part);
    }
    Ok(found)
}

pub(crate) fn validate_scope_declarations(root:&Path,raw:&Value)->Result<()>{
    let known=raw["capabilities"].as_array().context("Missing plain capability graph")?.iter()
        .filter_map(|node|node["id"].as_str()).collect::<BTreeSet<_>>();
    let Some(checks)=raw.get("checks") else {return Ok(());};
    let checks=checks.as_array().context("checks must be a list with at most 1000 entries")?;
    ensure!(checks.len()<=1000,"checks must be a list with at most 1000 entries");
    for check in checks {
        ensure!(check.is_object(),"Each check must be an object");
        let caps=string_list(check,"capabilities","check capabilities")?;
        ensure!(caps.iter().all(|id|known.contains(*id)),"Check references an unknown capability");
        let role=match check.get("role"){None=>"original",Some(value)=>value.as_str().context("Check role must be original, adapted or contract")?};
        ensure!(matches!(role,"original"|"adapted"|"contract"),"Check role must be original, adapted or contract");
        let nodes=string_list(check,"test_nodes","test_nodes")?;
        for node in &nodes{
            let file=node.split_once("::").map_or(*node,|(name,_)|name);
            crate::live_ownership_tests::live_relative(root,file)?;
        }
        if let Some(value)=check.get("pinned"){
            ensure!(*value==true&&role=="contract"&&!nodes.is_empty()&&!caps.is_empty(),
                "pinned is true on a contract check with its test file and its leaf, or absent");
        }
        if let Some(value)=check.get("count"){
            ensure!(*value==true&&role=="contract"&&!nodes.is_empty()&&caps.len()==1&&check.get("pinned").is_none(),
                "count is true on a contract check with its test file and its one leaf that is not pinned, or absent");
        }
    }
    Ok(())
}

pub(crate) fn scope_checks(manifest:&Value,ownership:&[Value],selected:&Value)->Result<(Value,Value)>{
    let kept=selected.as_array().context("Missing retained capability ids")?.iter()
        .map(|id|id.as_str().context("Invalid retained capability id")).collect::<Result<BTreeSet<_>>>()?;
    let checks=manifest["checks"].as_array().context("Missing normalized original checks")?;
    let mut grouped=BTreeMap::from([("retained",Vec::new()),("retired",Vec::new()),("needs_adaptation",Vec::new())]);
    let mut covered=BTreeSet::new();
    for check in checks {
        let caps=string_list(check,"capabilities","check capabilities")?.into_iter().collect::<BTreeSet<_>>();
        let nodes=string_list(check,"test_nodes","test_nodes")?;
        let recovered=check["role"]=="contract"&&!nodes.is_empty()&&nodes.iter().all(|node|{
            let file=node.split_once("::").map_or(*node,|(name,_)|name);
            file.rsplit('/').next().is_some_and(|name|name.starts_with(RECOVERED_TEST_PREFIX))
        });
        let group=if caps.is_subset(&kept){
            if check["count"]==true {"count"} else {"retained"}
        }else if caps.is_disjoint(&kept)||recovered{"retired"}else{"needs_adaptation"};
        if group=="retained"&&check["pinned"]!=true{covered.extend(caps);}
        grouped.entry(group).or_default().push(check);
    }
    let unverified=ownership.iter().filter(|node|{
        node["id"].as_str().is_some_and(|id|kept.contains(id)&&!covered.contains(id))
            &&node["surface"]!="internal"
            &&node["files"].as_array().is_some_and(|files|!files.is_empty())
    }).filter_map(|node|node["id"].as_str()).collect::<BTreeSet<_>>();
    Ok((json!(grouped),json!(unverified)))
}

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_SELECTED_CHECKS_ORACLE") else {return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

#[test]
fn selected_checks_actual_scope_and_coverage_match_original()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut errors=Vec::new();
    let rows=data["cases"].as_array().context("Missing actual original scopes")?;
    ensure!(rows.len()==8,"Expected seven unchanged fixture inputs plus one explicit probe");
    for row in rows{
        match crate::selected_carry_budget_tests::projection(row,&data["rules"]).and_then(|out|{
            crate::selected_carry_budget_tests::matches_receipt(&out,row)?;
            Ok(out)
        }){
            Ok(out)=>println!("PASS saved inputs and exact selected check buckets: {}; unverified={}",row["case"],out["unverified_capabilities"]),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn selected_checks_exact_malformed_original_refusals()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut errors=Vec::new();
    for row in data["invalid_checks"].as_array().context("Missing original malformed check fixtures")? {
        let result=crate::selected_carry_budget_tests::projection(row,&data["rules"]);
        match result{
            Err(err) if row["upstream_error"].as_str()==Some(err.to_string().as_str())=>
                println!("PASS exact malformed check refusal: {}",row["case"]),
            other=>errors.push(format!("{}: {:?}",row["case"],other.err().map(|e|e.to_string()))),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn selected_checks_tampered_saved_check_projection_is_not_trusted()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let rows=data["cases"].as_array().context("Missing fixtures")?;
    let item=data["saved_refusals"].as_array().unwrap().iter()
        .find(|row|row["case"]=="saved selected check was moved to retained").context("Missing actual original refusal")?;
    let mut changed=rows[item["base_case"].as_u64().unwrap() as usize].clone();
    changed["saved_plan"]=item["saved_plan"].clone();
    let failure=crate::selected_carry_budget_tests::projection(&changed,&data["rules"])
        .expect_err("Native still trusts the tampered saved selected check bucket");
    ensure!(failure.to_string().contains("Saved selected check buckets"),"Refused at unrelated boundary: {failure}");
    println!("PASS saved check tampering is refused at the actual selected check boundary");
    Ok(())
}
