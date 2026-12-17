use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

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
