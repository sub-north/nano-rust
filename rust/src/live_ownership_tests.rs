// Differential of the current desktop planner's live manifest ownership.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{fs,path::Path};

fn oracle()->Result<Option<Value>> {
    let Some(path)=std::env::var_os("SUB_NANO_LIVE_OWNERSHIP_ORACLE") else {return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}

fn desktop_value(root:&Path,raw:&Value)->Result<Value> {
    let repo=crate::snapshot::read(root,".")?;
    let html=crate::planner::render(&repo,raw)?;
    let (_,tail)=html.split_once(r#"<script id="nanolize-data" type="application/json">"#).context("Missing desktop plan")?;
    let (payload,_)=tail.split_once("</script>").context("Unclosed desktop plan")?;
    let view:Value=crate::strict_records::parse(payload.as_bytes(),16*1024*1024)?;
    Ok(view["plan"].clone())
}

#[test]
fn live_ownership_original_manifests_exact_plain_projection()->Result<()> {
    let Some(data)=oracle()? else {eprintln!("No explicit live original oracle provided");return Ok(());};
    let mut mismatches=Vec::new();
    for row in data["cases"].as_array().context("Missing actual live cases")? {
        let path=Path::new(row["root"].as_str().context("Invalid runner root")?);
        let actual=match desktop_value(path,&row["raw"]){
            Ok(value)=>value,
            Err(err)=>{mismatches.push(format!("{} native rejected: {err}",row["case"]));continue;},
        };
        let mut owned=actual["capabilities"].as_array().context("Missing capability ownership")?.clone();
        for cap in &mut owned{cap.as_object_mut().unwrap().remove("own_tokens");}
        if actual["inventory"]!=row["inventory"] || Value::Array(owned)!=row["expected_ownership"]
            || actual["protected_files"]!=row["protected_files"] {
            mismatches.push(format!("{} production inventory/ownership differs",row["case"]));
        }else{
            println!("PASS live paths, normalized nodes, depth/ownership/file lines, protected paths: {}",row["case"]);
        }
    }
    ensure!(mismatches.is_empty(),"{}",mismatches.join("\n"));
    Ok(())
}

#[test]
fn live_ownership_selector_refusals_match_original_process()->Result<()> {
    let Some(data)=oracle()? else {return Ok(());};
    let mut failures=Vec::new();
    for row in data["denied"].as_array().context("Missing pinned refusals")?{
        let root=Path::new(row["root"].as_str().context("Invalid runner root")?);
        let outcome=desktop_value(root,&row["raw"]);
        match outcome{
            Err(error) if row["upstream_error"].as_str()==Some(error.to_string().as_str())=>{
                println!("PASS exact local refusal: {}",row["case"]);
            }
            other=>failures.push(format!("{}: {:?}",row["case"],other.err().map(|e|e.to_string()))),
        }
    }
    ensure!(failures.is_empty(),"{}",failures.join("\n"));
    Ok(())
}
