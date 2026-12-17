use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_COMPILE_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}

fn compile(row:&Value,rules:&Value)->Result<(Value,Value)>{
    let original=crate::selected_carry_budget_tests::projection(row,rules)?;
    let mut plan=original["replayed_plan"].clone();
    let library=super::build_knowledge_tests::build(&plan["manifest"],row.get("enrichment").filter(|extra|!extra.is_null()))?;
    if !row["enrichment"].is_null(){
        plan["manifest"]["knowledge"]=library.clone();
        let digest=crate::snapshot::sha(&super::bytes(&plan["manifest"])?);
        plan["manifest_sha256"]=digest.into();
    }
    // The old native output is the library, not a compiled package.
    Ok((plan,library))
}

fn exact_frozen_plan(plan:&Value,row:&Value)->Result<()>{
    let mut want=row["compiled_plan"].clone();
    let mut got=plan.clone();
    for (pointer,bits) in row["compiled_plan_float_bits"].as_object().context("Missing exact original plan float bits")?{
        let slot=got.pointer_mut(pointer).context("Native compiler input is missing a float field")?;
        let native=format!("{:016x}",slot.as_f64().context("Invalid compiled input float")?.to_bits());
        ensure!(bits.as_str()==Some(native.as_str()),"Original compiler input float bits differ at {pointer}");
        *slot=bits.clone();
        *want.pointer_mut(pointer).context("Pinned original plan shape changed")?=bits.clone();
    }
    ensure!(got==want,"Complete frozen compiler inputs differ before package projection");
    Ok(())
}

#[test]
fn native_compile_knowledge_original_scoped_package_bytes_and_digest()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["compile_cases"].as_array().context("Missing original scoped compiler cases")?;
    ensure!(rows.len()==4,"Expected four original scope cases");
    let mut errors=Vec::new();
    for row in rows{
        let got=compile(row,&data["rules"]).and_then(|(plan,package)|{
            exact_frozen_plan(&plan,row)?;
            ensure!(crate::strict_records::parse(&super::bytes(&package)?,super::MAX_PACKAGE)?==row["expected_compiled"],
                "Native compiled package differs from actual NVlabs original scoped package");
            let bytes=super::bytes(&package)?;
            ensure!(Some(bytes.as_slice())==row["compiled_canonical"].as_str().map(str::as_bytes),"Exact canonical scoped package bytes differ");
            ensure!(Some(crate::snapshot::sha(&bytes).as_str())==row["compiled_sha"].as_str(),"Exact canonical scoped package SHA differs");
            super::verify(&bytes)?;
            Ok(package)
        });
        match got{
            Ok(package)=>println!("PASS native canonical compiled package: {}; digest={}; blockers={}",
                row["case"],package["package_sha256"],package["blocking_issues"].as_array().map_or(0,Vec::len)),
            Err(error)=>errors.push(format!("{}: {error:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}", errors.join("\n"));
    Ok(())
}

#[test]
fn native_compile_knowledge_actual_pre_compilation_refusals()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["compile_refusals"].as_array().context("Missing original compiler refusals")?;
    ensure!(rows.len()==2,"Expected two original refusals");
    for row in rows{
        let error=compile(row,&data["rules"]).err().context("Native compiler accepted altered raw input")?;
        ensure!(Some(error.to_string().as_str())==row["upstream_error"].as_str(),"Native refused at an unexpected boundary: {error}");
        println!("PASS exact original pre-compilation refusal: {}",row["case"]);
    }
    Ok(())
}
