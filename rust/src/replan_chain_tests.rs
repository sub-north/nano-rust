// Frozen-input prefix audit only. No Rust CLI or worker loads external plans through this test.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_REPLAN_CHAIN_ORACLE") else {return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

fn chain(row:&Value,rules:&Value)->Result<Value>{
    // Behavior-red baseline: the already verified raw fixture chain is
    // good, but there is no linkage to the newly furnished saved plan.
    crate::selected_carry_budget_tests::projection(row,rules)
}

#[test]
fn replan_chain_native_positive_projection_vs_original()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut mismatches=Vec::new();
    for row in data["cases"].as_array().context("Missing actual saved cases")? {
        match chain(row,&data["rules"]).and_then(|out|crate::selected_carry_budget_tests::matches_receipt(&out,row)){
            Ok(())=>println!("PASS original selected projection from fresh raw inputs: {}",row["case"]),
            Err(error)=>mismatches.push(format!("{}: {error:#}",row["case"])),
        }
    }
    ensure!(mismatches.is_empty(),"{}",mismatches.join("\n"));
    Ok(())
}

#[test]
fn replan_chain_refuses_tampered_saved_input()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let saved=data["cases"].as_array().context("Missing frozen cases")?;
    let mut accepted=Vec::new();
    for row in data["saved_refusals"].as_array().context("Missing pinned frozen refusals")?{
        let n=row["base_case"].as_u64().context("Missing original case")? as usize;
        let mut bad=saved[n].clone();
        bad["saved_plan"]=row["saved_plan"].clone();
        match chain(&bad,&data["rules"]){
            Ok(_)=>accepted.push(format!("{} was not rejected",row["case"])),
            Err(problem)=>{
                let field=match row["case"].as_str().context("Missing mutation case")? {
                    "manifest hash no longer matches the raw reviewed input"=>"Saved manifest SHA-256 differs",
                    "frozen complete measurement totals silently altered"=>"Saved token measurement differs",
                    "modern carry-left-out list does not match the original"=>"Saved explicit carried-file exclusions differ",
                    "schema bool cannot be a version"=>"supported frozen capability plan schema",
                    _=>anyhow::bail!("Unknown saved-field mutation"),
                };
                ensure!(problem.to_string().contains(field),"Rejected wrong boundary for {}: {problem}",row["case"]);
                println!("PASS refused changed saved input at its actual boundary: {}; {problem}",row["case"]);
            },
        }
    }
    ensure!(accepted.is_empty(),"{}",accepted.join("\n"));
    Ok(())
}
