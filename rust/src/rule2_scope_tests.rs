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
