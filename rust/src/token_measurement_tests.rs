use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{fs,path::Path};

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_TOKEN_MEASUREMENT_ORACLE") else {return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected source pin");
    Ok(Some(data))
}

fn measure_initial(_rules:&Value,row:&Value)->Result<Value>{
    let path=Path::new(row["root"].as_str().context("Expected controlled runner path")?);
    let repo=crate::snapshot::read(path,".")?;
    let html=crate::planner::render(&repo,&row["raw"])?;
    let (_,tail)=html.split_once(r#"<script id="nanolize-data" type="application/json">"#).context("Missing desktop plan")?;
    let (payload,_)=tail.split_once("</script>").context("Missing envelope close")?;
    let plan=crate::strict_records::parse(payload.as_bytes(),16*1024*1024)?;
    Ok(plan["plan"]["size_measurement"].clone())
}

fn compare(left:&Value,right:&Value)->Result<()>{
    let fields=["schema_version","metric","tokenizer","source_tokens","configuration_tokens","total_tokens",
        "complete","warnings","incomplete_counts_are_observed_subtotals"];
    let mismatch=fields.into_iter().filter(|field|left[*field]!=right[*field]).collect::<Vec<_>>();
    let mut rows=Vec::new();
    for k in ["inventory","excluded_files"]{
        let a=left[k].as_object().context("Missing native measurement map")?;
        let b=right[k].as_object().context("Missing original measurement map")?;
        let names=a.keys().chain(b.keys()).collect::<std::collections::BTreeSet<_>>();
        for name in names{
            if a.get(name)!=b.get(name){rows.push(format!("{k}: {name}"));}
        }
    }
    ensure!(left==right,"Measurement differs: fields={mismatch:?}, rows={rows:?}");
    Ok(())
}

#[test]
fn token_measurement_actual_original_baselines_match()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let cases=data["cases"].as_array().context("Missing real original measurements")?;
    let mut failures=Vec::new();
    for row in cases{
        match measure_initial(&data["rules"],row).and_then(|a|compare(&a,&row["expected"])){
            Ok(())=>println!("PASS exact original receipt: {}",row["case"]),
            Err(err)=>failures.push(format!("{} {err}",row["case"])),
        }
    }
    ensure!(failures.is_empty(),"{}",failures.join("\n"));
    Ok(())
}

#[test]
fn token_measurement_original_exclusions_and_changed_fingerprint_are_not_zero()->Result<()>{
    let Some(_data)=oracle()? else {return Ok(());};
    anyhow::bail!("Frozen candidate and late snapshot mismatch measurement are not yet native")
}
