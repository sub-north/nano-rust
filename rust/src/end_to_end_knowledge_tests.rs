use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_END_TO_END_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}

#[test]
fn end_to_end_knowledge_actual_source_to_compiled_artifact_and_queries()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let cases=data["compile_cases"].as_array().context("Missing original compiler/artifact outputs")?;
    ensure!(cases.len()==4,"Expected fully original four scope cases");
    let mut fail=Vec::new();
    for case in cases{
        let result:Result<()>=super::compile_knowledge_tests::compile(case,&data["rules"]).and_then(|(_fresh,package)|{
            ensure!(package==case["expected_compiled"],"Fresh compiler digest disagrees with original");
            let valid=super::validated(&super::bytes(&package)?)?;
            ensure!(valid.validated_records()["package_sha256"]==case["expected_compiled"]["package_sha256"],
                "Fresh guarded package differs");
            anyhow::bail!("Fresh compiler is not yet connected to a six-file runner artifact")
        });
        if let Err(error)=result{fail.push(format!("{}: {error:#}",case["case"]));}
    }
    ensure!(fail.is_empty(),"{}",fail.join("\n"));
    Ok(())
}
