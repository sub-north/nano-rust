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

// This driver exercises live path normalization, then reuses the current
// native desktop normalization/ownership code. It is not a production route.
pub(crate) fn live_relative(root:&Path, raw:&str)->Result<String> {
    use std::os::windows::fs::MetadataExt;
    ensure!(!raw.is_empty()&&!raw.contains(['\0','\\']),
        "Capability paths must be nonempty repository-relative paths");
    ensure!(!raw.starts_with('/')&&!raw.contains(':')&&!raw.split('/').any(|p|p==".."),
        "Capability paths must remain inside the repository");
    let parts=raw.split('/').filter(|p|!p.is_empty()&&*p!=".").collect::<Vec<_>>();
    let mut cursor=root.to_path_buf();
    for name in &parts {
        // Avoid aliases which Windows could otherwise trim or reinterpret.
        ensure!(!name.ends_with(['.',' ']),"Capability paths must remain inside the repository");
        cursor.push(name);
        let info=fs::symlink_metadata(&cursor).with_context(||format!("Capability path does not exist in the repository: {raw}"))?;
        ensure!(info.file_attributes()&0x400==0,
            "Capability selectors cannot follow symbolic links: {raw}");
    }
    Ok(if parts.is_empty() {".".into()} else {parts.join("/")})
}
pub(crate) fn desktop_value(root:&Path,raw:&Value)->Result<Value> {
    let repo=crate::snapshot::read(root,".")?;
    let available=repo.inventory();
    let files=available.as_object().context("Missing live source inventory")?;
    let mut prepared=raw.clone();
    ensure!(prepared.as_object().context("Invalid manifest")?.keys().all(|key|
        matches!(key.as_str(),"schema_version"|"name"|"goal"|"capabilities"|"checks")),
        "The bounded audit only understands plain live manifests without extensions");
    for node in prepared["capabilities"].as_array_mut().context("Missing capability declarations")? {
        ensure!(!["features","surface","interface","interface_proposed"].iter().any(|key|node.get(key).is_some()),
            "Graph contracts and feature declarations are outside the live ownership projection");
        let Some(paths)=node.get_mut("paths") else {continue;};
        let mut distinct=std::collections::BTreeSet::new();
        for selector in paths.as_array_mut().context("paths must be a list of nonempty strings")?{
            let name=live_relative(root,selector.as_str().context("paths must be a list of nonempty strings")?)?;
            ensure!(distinct.insert(name.clone()),"Capability paths contain duplicates after normalization");
            ensure!(files.keys().any(|entry|name=="."||entry==&name||
                entry.strip_prefix(&name).is_some_and(|tail|tail.starts_with('/'))),
                "Capability path matches no production source: {name}");
            *selector=Value::String(name);
        }
    }

    // The desktop code owns plain normalization, file ownership, depth and
    // the safe embedded-plan boundary. Do not build a second plan renderer.
    let html=crate::planner::render(&repo,&prepared).map_err(|problem|{
        if problem.to_string()=="Capability parent cycle" {
            anyhow::anyhow!("Capability tree has a parent cycle")
        }else{problem}
    })?;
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
            let selection=crate::frozen_inventory_tests::selection(&actual,Some(&row["excluded"]))?;
            let mut expected=row["expected_selection"].clone();
            expected["protected_files"]=row["protected_files"].clone();
            ensure!(selection==expected,"Scope derived from native live ownership differs: {}",row["case"]);
            println!("PASS native scan -> live ownership -> selected/removed file projection: {}",row["case"]);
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
