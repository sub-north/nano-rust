use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_STATIC_ES_IMPORTS_ORACLE") else {return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

#[test]
fn static_es_imports_integrated_original_scope_receipts()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let rows=data["cases"].as_array().context("Missing actual static ES cases")?;
    ensure!(rows.len()==10,"Expected all nine previous inputs and one explicitly authored ES import case");
    let mut errors=Vec::new();
    for row in rows {
        match crate::selected_carry_budget_tests::projection(row,&data["rules"]).and_then(|out|{
            crate::selected_carry_budget_tests::matches_receipt(&out,row)?;
            Ok(out)
        }){
            Ok(out)=>println!("PASS exact fresh saved-plan chain including independent source imports: {}; rows={}",
                row["case"],out["file_imports"].as_object().map_or(0,|x|x.len())),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn static_es_imports_saved_duplicate_edge_matches_original_refusal()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let item=data["saved_refusals"].as_array().context("Missing refusals")?.iter()
        .find(|row|row["case"]=="saved ES import cannot repeat a source target")
        .context("Missing actual upstream duplicate-edge refusal")?;
    let index=item["base_case"].as_u64().context("Missing refusal input id")? as usize;
    let mut row=data["cases"][index].clone();
    row["saved_plan"]=item["saved_plan"].clone();
    let failure=crate::selected_carry_budget_tests::projection(&row,&data["rules"])
        .err().map(|error|error.to_string());
    ensure!(failure.as_deref()==item["upstream_error"].as_str(),
        "Expected exact source-inventory refusal from original, got {failure:?}");
    println!("PASS exact saved static-cut duplicate-edge refusal");
    Ok(())
}
