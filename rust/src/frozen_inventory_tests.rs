// Test-only differential of the live production inventory and a limited subset
// of the pinned frozen selection projection. No planner/export CLI changes.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{collections::BTreeSet,fs,path::Path};

fn inventory(repo:&crate::snapshot::Repo,_rules:&Value)->Result<Value>{
    Ok(repo.inventory())
}
fn selection(_plan:&Value,_explicit:Option<&Value>)->Result<Value>{
    anyhow::bail!("Native frozen selection projection is not implemented")
}
fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_FROZEN_ORACLE") else {return Ok(None);};
    let record=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(record["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected original pin");
    Ok(Some(record))
}
#[test]
fn frozen_inventory_matches_pinned_live_projects()->Result<()>{
    let Some(reference)=oracle()? else {eprintln!("Not an oracle run: explicit inputs not present");return Ok(());};
    let mut mismatches=Vec::new();
    for row in reference["rows"].as_array().context("Missing pinned inventory rows")? {
        let repo=crate::snapshot::read(Path::new(row["root"].as_str().context("Invalid controlled path")? ),".")?;
        let actual=inventory(&repo,&reference["rules"])?;
        let expected=row["inventory"].as_object().context("Expected actual upstream inventory")?;
        let actual=actual.as_object().context("Expected native inventory")?;
        let left=actual.keys().map(String::as_str).collect::<BTreeSet<_>>();
        let right=expected.keys().map(String::as_str).collect::<BTreeSet<_>>();
        let extra=left.difference(&right).collect::<Vec<_>>();
        let missing=right.difference(&left).collect::<Vec<_>>();
        let changed=left.intersection(&right).filter(|name|actual[**name]!=expected[**name]).collect::<Vec<_>>();
        if !extra.is_empty()||!missing.is_empty()||!changed.is_empty() {
            mismatches.push(format!("{} extra={extra:?} missing={missing:?} changed={changed:?}",row["case"]));
        } else {
            println!("PASS exact inventory {}: {} paths, line counts and SHA-256",row["case"],actual.len());
        }
        ensure!(repo.head.as_deref()==row["git_head"].as_str(),"Native git binding differs for {}",row["case"]);
    }
    ensure!(mismatches.is_empty(),"{}",mismatches.join("\n"));
    Ok(())
}
#[test]
fn frozen_inventory_public_plan_selection_projection_matches_pinned_replan()->Result<()> {
    let Some(reference)=oracle()? else {eprintln!("Not an oracle run: explicit inputs not present");return Ok(());};
    let rows=reference["plans"].as_array().context("Missing actual frozen plans")?;
    for row in rows {
        let result=selection(&row["plan"],None)?;
        ensure!(result==row["expected"],"Frozen selection projection differs for {}",row["case"]);
        println!("PASS exact protected/kept/removed/file/line projection: {}",row["case"]);
    }
    for row in reference["denied"].as_array().context("Missing actual invalid plan projections")? {
        let error=selection(&rows[0]["plan"],Some(&row["excluded"])).expect_err("Native accepted upstream-invalid frozen selection");
        ensure!(error.to_string()==row["upstream_error"].as_str().context("Invalid expected error")?,
            "Unexpected error for frozen selection: {}",row["excluded"]);
    }
    println!("PASS required dependency removal and unknown capability refusals");
    Ok(())
}
