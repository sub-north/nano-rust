use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_BUILD_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}

fn build(manifest:&Value,_enrichment:Option<&Value>)->Result<Value>{
    // Before an independent producer the only implementation here is a
    // consumer of already-completed packages, not a library generator.
    let consumed=super::validated(&super::bytes(manifest)?)?;
    Ok(consumed.validated_records().clone())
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
