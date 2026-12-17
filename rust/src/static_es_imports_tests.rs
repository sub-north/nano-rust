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

use serde_json::json;
use std::collections::{BTreeMap,BTreeSet};

// Relative path ordering from read-only NVlabs Nanolize es_modules.py and
// es_imports.py, pinned at 749b983b05. No module loads or project commands.
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
const TRIED:&[&str]=&[".ts",".tsx",".d.ts",".mts",".cts",".js",".jsx",".mjs",".cjs",".json"];
const SOURCES:&[&str]=&[".ts",".tsx",".js",".jsx",".mjs",".cjs"];
const RUNTIME_SIBLINGS:&[&str]=&[".js",".jsx",".mjs",".cjs"];
const MAX_ES_SOURCE:usize=2*1024*1024;

fn relative(spec:&str)->bool{matches!(spec,"."|"..")||spec.starts_with("./")||spec.starts_with("../")}
fn in_package(path:&str, files:&BTreeSet<&str>)->bool{
    files.contains("package.json")||path.match_indices('/').any(|(n,_)|
        files.contains(format!("{}/package.json",&path[..n]).as_str()))
}
fn written_suffix(base:&str)->(&str,&str){
    let name_index=base.rfind('/').map_or(0,|n|n+1);
    let name=&base[name_index..];
    let Some(dot)=name.rfind('.') else {return (base,"");};
    if !name.as_bytes()[..dot].iter().any(|byte|*byte!=b'.'){return (base,"");}
    base.split_at(name_index+dot)
}
fn relative_target<'a>(spec:&str,importer:&str,files:&BTreeSet<&'a str>)->Option<&'a str>{
    let spec=spec.split_once('?').map_or(spec,|(plain,_)|plain);
    if !relative(spec){return None;}
    let directory=importer.rsplit_once('/').map_or("",|(dir,_)|dir);
    let joined=if directory.is_empty(){spec.to_owned()}else{format!("{directory}/{spec}")};
    let clean=crate::static_cut_tests::posix_norm(&joined);
    let base=if clean=="."{""}else{clean.as_str()};
    if base==".."||base.starts_with("../"){return None;}
    if !base.is_empty()&&!spec.ends_with('/') {
        let (stem,suffix)=written_suffix(base);
        let mapped:&[&str]=match suffix {
            ".js"=>&[".ts",".tsx",".d.ts"],
            ".jsx"=>&[".tsx"],
            ".mjs"=>&[".mts",".d.mts"],
            ".cjs"=>&[".cts",".d.cts"],
            _=>&[],
        };
        if let Some(target)=mapped.iter().map(|other|format!("{stem}{other}"))
            .find_map(|candidate|files.get(candidate.as_str()).copied()){return Some(target);}
        if let Some(target)=files.get(base){return Some(*target);}
        if let Some(target)=TRIED.iter().map(|other|format!("{base}{other}"))
            .find_map(|candidate|files.get(candidate.as_str()).copied()){return Some(target);}
    }
    let prefix=if base.is_empty(){"".to_owned()}else{format!("{base}/")};
    TRIED.iter().map(|other|format!("{prefix}index{other}"))
        .find_map(|candidate|files.get(candidate.as_str()).copied())
}

pub(crate) fn fresh_imports(repo:&crate::snapshot::Repo, source:&Value)->Result<Value>{
    let inventory=source.as_object().context("Missing native source inventory for static imports")?;
    let files=repo.rows.iter().map(|row|row.path.as_str()).collect::<BTreeSet<_>>();
    for file in &repo.rows{
        let path=file.path.as_str();
        if !in_package(path,&files){continue;}
        ensure!(![".mts",".cts"].iter().any(|suffix|path.ends_with(*suffix)),
            "Module-specific TypeScript syntax is outside the tested plain ES projection: {path}");
        if inventory.contains_key(path)&&SOURCES.iter().any(|suffix|path.ends_with(*suffix)){
            ensure!(file.bytes<=MAX_ES_SOURCE&&file.text.is_some(),"Bounded ES source cannot be read: {path}");
        }
    }

    // Keep the native tree-sitter reader already used by discovery; only
    // recompute target selection for the admitted plain relative specifiers.
    let discovery=crate::discovery::discover(repo);
    if let Some(risks)=discovery["import_risks"].as_array() {
        for risk in risks{
            if risk["kind"]=="may_import_more"
                &&risk["path"].as_str().is_some_and(|path|inventory.contains_key(path)&&in_package(path,&files)){
                anyhow::bail!("Computed, unread or incomplete ES input is outside the tested plain projection");
            }
        }
    }
    let imports=discovery["static_evidence"]["imports"].as_array().context("Missing native parsed imports")?;
    let mut graph=BTreeMap::<String,BTreeSet<String>>::new();
    for row in imports {
        let path=row["path"].as_str().context("Missing import source")?;
        if !inventory.contains_key(path){continue;}
        let mut resolved=Vec::new();
        if row.get("how").is_some(){
            ensure!(in_package(path,&files),"Parsed ES source has no visible Node package above it: {path}");
            let spec=row["module"].as_str().context("Computed ES import is outside the tested plain projection")?;
            ensure!(relative(spec)&&!spec.contains('\\'),"Bare package names, aliases and escaped module specifiers are outside the tested plain ES projection");
            if let Some(target)=relative_target(spec,path,&files){
                resolved.push(target);
                if let Some((stem,_))=target.rsplit_once(".d.") {
                    if matches!(target.rsplit('.').next(),Some("ts"|"mts"|"cts")) {
                        resolved.extend(RUNTIME_SIBLINGS.iter().map(|suffix|format!("{stem}{suffix}"))
                            .filter_map(|s|files.get(s.as_str()).copied()));
                    }
                }
            }
        }else{
            // Existing verified native Python row, no ES re-interpretation.
            resolved.extend(row["local_targets"].as_array().context("Missing parsed source targets")?
                .iter().filter_map(Value::as_str));
        }
        for target in resolved{
            if target!=path&&inventory.contains_key(target){
                graph.entry(path.into()).or_default().insert(target.into());
            }
        }
    }
    Ok(json!(graph))
}
