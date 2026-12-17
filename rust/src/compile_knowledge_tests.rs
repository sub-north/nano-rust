use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_COMPILE_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}


use serde_json::{json,Map};
use std::collections::{BTreeMap,BTreeSet};

// Bounded native projection of NVIDIA Nanolize knowledge.py:_compile and
// carried_contracts at 749b983b05. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
fn text_row<'a>(row:&'a Value,key:&str)->Result<&'a str>{
    row[key].as_str().with_context(||format!("Missing knowledge field {key}"))
}
fn strings<'a>(value:&'a Value,label:&str)->Result<BTreeSet<&'a str>>{
    value.as_array().with_context(||format!("Missing {label}"))?.iter()
        .map(|entry|entry.as_str().with_context(||format!("Invalid {label} name"))).collect()
}
fn path_spellings(path:&str)->impl Iterator<Item=&str>{
    std::iter::once(path).chain(path.match_indices('/').map(|(i,_)|&path[i+1..]))
}
fn is_named_resource(text:&str)->bool{
    text.contains('/')||regex::Regex::new(r"[^.]\.[A-Za-z][A-Za-z0-9_]*$").expect("resource filename").is_match(text)
}
fn py_word(c:char)->bool{c=='_'||c.is_alphanumeric()}
fn names_file(text:&str,path:&str)->bool{
    text.match_indices(path).any(|(at,hit)|{
        let before=text[..at].chars().next_back();
        let next=text[at+hit.len()..].chars().next();
        !before.is_some_and(|c|py_word(c)||matches!(c,'.'|'/'|'-'))&&
            !next.is_some_and(|c|py_word(c)||matches!(c,'/'|'-'))
    })
}
fn describe_format(path:&str)->&'static str{
    let ext=path.rsplit('/').next().and_then(|name|name.rsplit_once('.')).map(|(_,suffix)|suffix.to_ascii_lowercase());
    match ext.as_deref(){
        Some("py")=>"Python module",Some("pyi")=>"Python stub",Some("json")=>"JSON",Some("yaml"|"yml")=>"YAML",
        Some("toml")=>"TOML",Some("ini")=>"INI",Some("cfg")=>"configuration text",Some("txt")=>"text",
        Some("csv")=>"CSV",Some("md")=>"Markdown",Some("rst")=>"reStructuredText",Some("xml")=>"XML",
        Some("html")=>"HTML",Some("c")=>"C source",Some("h")=>"C header",Some("cpp")=>"C++ source",
        Some("cu")=>"CUDA source",Some("so")=>"shared library",Some("pkl")=>"Python pickle",
        Some("pth")=>"PyTorch data",Some("npy")=>"NumPy array",Some("npz")=>"NumPy archive",
        Some("png")=>"PNG image",Some("jpg"|"jpeg")=>"JPEG image",Some("svg")=>"SVG image",
        _=>"data file",
    }
}
fn reduce_carry(rows:&[Value],plan:&Value)->Result<Vec<Value>>{
    let removed=plan["selection"].get("carry_left_out").map(|v|strings(v,"left-out carry"))
        .transpose()?.unwrap_or_default();
    let carried=plan["manifest"].get("carry").map(|v|strings(v,"frozen carry scope"))
        .transpose()?.unwrap_or_default().difference(&removed).copied().collect::<BTreeSet<_>>();
    if carried.is_empty(){return Ok(rows.to_vec());}
    let measured=&plan["size_measurement"];
    let others=measured["inventory"].as_object().context("Missing frozen measured paths")?.keys()
        .chain(measured["excluded_files"].as_object().context("Missing frozen excluded paths")?.keys())
        .map(String::as_str).filter(|path|!carried.contains(path)).collect::<BTreeSet<_>>();
    let tails=others.iter().flat_map(|path|path_spellings(path)).collect::<BTreeSet<_>>();
    let mut carry_counts=BTreeMap::<&str,usize>::new();
    for path in &carried{for spelling in path_spellings(path){*carry_counts.entry(spelling).or_default()+=1;}}
    let names=carried.iter().map(|&path|{
        let spellings=path_spellings(path).enumerate().filter_map(|(index,name)|
            (is_named_resource(name)&&(index==0||(!tails.contains(name)&&carry_counts.get(name)==Some(&1)))).then_some(name))
            .collect::<Vec<_>>();
        (path,spellings)
    }).collect::<Vec<_>>();
    let mut result=Vec::new();
    let mut dropped=BTreeMap::<(&str,BTreeSet<&str>),usize>::new();
    for row in rows{
        let mut writing=text_row(row,"statement")?.to_owned();
        writing.push(' ');
        let parts=row["details"].as_object().context("Missing validated contract details")?.values()
            .flat_map(|values|values.as_array().into_iter().flatten()).filter_map(Value::as_str)
            .collect::<Vec<_>>();
        writing.push_str(&parts.join(" "));
        let about=names.iter().filter_map(|(path,spellings)|spellings.iter().any(|name|names_file(&writing,name)).then_some(*path))
            .collect::<Vec<_>>();
        if about.len()!=1||row["kind"]=="interface"||others.iter().any(|path|names_file(&writing,path)){
            result.push(row.clone());
        }else{
            *dropped.entry((about[0],strings(&row["capabilities"],"carried contract owners")?)).or_default()+=1;
        }
    }
    let prompt=super::build_knowledge_tests::prompt("shared.knowledge.statement.carried_file")?;
    for ((path,owners),count) in dropped {
        let mut seed=vec!["carried",path];
        seed.extend(owners.iter().copied());
        let mut slots=BTreeMap::new();
        slots.insert("path",path.to_owned());
        slots.insert("format",describe_format(path).to_owned());
        slots.insert("records",format!("{count} record{}",if count==1{""}else{"s"}));
        slots.insert("verb",if count==1{"is".to_owned()}else{"are".to_owned()});
        // Substitute recognized slots once; inserted values are never parsed.
        let pattern=regex::Regex::new(r"\$\{([a-z]+)\}")?;
        let statement=pattern.replace_all(&prompt,|groups:&regex::Captures<'_>|slots[&groups[1]].clone());
        result.push(json!({"id":super::build_knowledge_tests::opaque("c",json!(seed))?,"kind":"data",
            "status":"reviewed","evidence_ids":[],"details":{},"capabilities":owners,"statement":statement.as_ref()}));
    }
    Ok(result)
}
fn verify_written_in(plan:&Value,library:&Value)->Result<()>{
    let root=text_row(plan,"root")?;
    let checked=|value:&Value,label:&str|->Result<()> {
        let text=value.as_str().with_context(||format!("Invalid bounded {label}"))?;
        ensure!(crate::knowledge_privacy::local_location(text,&[],&[root],false)?.is_none(),"{label} contains an absolute location");
        Ok(())
    };
    for node in plan["manifest"]["capabilities"].as_array().context("Missing frozen compiler capabilities")?{
        let id=text_row(node,"id")?;
        for label in ["label","description"]{checked(&node[label],&format!("capability {id} {label}"))?;}
        if let Some(features)=node["features"].as_array(){
            for (n,feature) in features.iter().enumerate(){
                let empty=json!("");
                for label in ["label","description"]{
                    checked(feature.get(label).unwrap_or(&empty),&format!("capability {id} features[{n}].{label}"))?;
                }
            }
        }
    }
    checked(&library["overview"],"overview")?;
    for row in library["contracts"].as_array().context("Missing built contracts")?{
        let id=text_row(row,"id")?;
        checked(&row["statement"],&format!("contract {id} statement"))?;
        for (kind,values) in row["details"].as_object().context("Missing validated details")?{
            for (n,value) in values.as_array().context("Missing validated detail list")?.iter().enumerate(){
                checked(value,&format!("contract {id} details.{kind}[{n}]"))?;
            }
        }
    }
    for row in library["evidence"].as_array().context("Missing built evidence")?{
        checked(&row["description"],&format!("evidence {} description",text_row(row,"id")?))?;
    }
    Ok(())
}
fn compile_plain(plan:&Value,author_budget:&Value)->Result<Value>{
    let manifest=&plan["manifest"];
    let library=super::build_knowledge_tests::build(manifest,None)?;
    verify_written_in(plan,&library)?;
    let kept=strings(&plan["selection"]["kept"],"frozen selected capabilities")?;
    let contract_rows=library["contracts"].as_array().context("Missing native-built contracts")?;
    let mut contracts=Vec::new();
    let mut relations=Vec::new();
    let mut blocking=Vec::new();
    let make_unknown=|branch:&str,id:&str,caps:&BTreeSet<&str>,key:&str|->Result<Value>{
        Ok(json!({"id":super::build_knowledge_tests::opaque("u",json!([branch,id]))?,
            "capabilities":caps,"kind":"unknown","status":"unknown",
            "statement":super::build_knowledge_tests::prompt(key)?,"evidence_ids":[],"details":{}}))
    };
    for row in reduce_carry(contract_rows,plan)?{
        let caps=strings(&row["capabilities"],"compiled contract owners")?;
        if caps.is_subset(&kept){contracts.push(row);}
        else if !caps.is_disjoint(&kept){
            let selected=caps.intersection(&kept).copied().collect::<BTreeSet<_>>();
            let id=text_row(&row,"id")?;
            contracts.push(make_unknown("mixed",id,&selected,"shared.knowledge.statement.mixed_scope")?);
            blocking.push(json!({"code":"mixed_scope_contract","record_id":id,"capabilities":selected,
                "excluded_count":caps.len()-selected.len()}));
        }
    }
    for row in library["relations"].as_array().context("Missing native-built relations")?{
        let from=text_row(row,"source")?;
        let to=text_row(row,"target")?;
        if kept.contains(from)&&kept.contains(to){relations.push(row.clone());}
        else if kept.contains(from)&&row["kind"]=="required"{
            let id=text_row(row,"id")?;
            let owners=BTreeSet::from([from]);
            blocking.push(json!({"code":"excluded_required_relationship","record_id":id,
                "capabilities":owners,"excluded_count":1}));
            contracts.push(make_unknown("relationship",id,&owners,"shared.knowledge.statement.excluded_prerequisite")?);
        }
    }
    let mut used=BTreeSet::new();
    for row in contracts.iter().chain(&relations){
        used.extend(strings(&row["evidence_ids"],"compiled evidence references")?.into_iter().map(str::to_owned));
    }
    let mut remap=BTreeMap::new();
    let mut evidence=Vec::new();
    for row in library["evidence"].as_array().context("Missing native-built evidence")?{
        let id=text_row(row,"id")?;
        if used.contains(id){
            let opaque=super::build_knowledge_tests::opaque("e",json!(["published",id]))?;
            remap.insert(id.to_owned(),opaque.clone());
            let mut new=row.clone();
            new["id"]=opaque.into();
            evidence.push(new);
        }
    }
    for row in contracts.iter_mut().chain(relations.iter_mut()){
        let mapped=row["evidence_ids"].as_array().context("Missing native references")?.iter().map(|id|{
            let id=id.as_str().context("Invalid published reference id")?;
            remap.get(id).context("Native published evidence has a dangling provenance edge")
        }).collect::<Result<Vec<_>>>()?;
        row["evidence_ids"]=json!(mapped);
    }
    let mut capabilities=Vec::new();
    for node in manifest["capabilities"].as_array().context("Missing frozen capabilities")?{
        if kept.contains(text_row(node,"id")?){
            capabilities.push(json!({"id":node["id"],"label":node["label"],"description":node["description"],
                "parent":node["parent"],"depends_on":node["depends_on"]}));
        }
    }
    let derived=super::derived_evidence(&kept,&contracts);
    let removed=plan["selection"]["removed"].as_array().context("Missing frozen excluded nodes")?.len();
    let (limits,policy)=crate::knowledge_directory::plain_package_controls_for_compile();
    let mut package=json!({"schema_version":1,"operation":"agent_knowledge_package",
        "overview":library["overview"],"behavior_verified":false,
        "bindings":{"manifest_sha256":plan["manifest_sha256"],"capabilities_sha256":library["capabilities_sha256"],
                    "source_binding":library["source_binding"]},
        "scope":{"kept":kept,"removed_count":removed,"mode":plan["mode"],"scope_policy":plan["scope_policy"]},
        "source_budget":author_budget,"capabilities":capabilities,"contracts":contracts,"relations":relations,"evidence":evidence,
        "blocking_issues":blocking,"limitations":limits,"rewrite_policy":policy,"requirement_evidence":derived});
    package["package_sha256"]=crate::snapshot::sha(&super::bytes(&package)?).into();
    // Reuse the active native envelope disclosure, policy and derived-evidence
    // gate. This call neither creates nor loads a target project or package.
    let verified=super::validated(&super::bytes(&package)?)?;
    Ok(verified.validated_records().clone())
}

pub(super) fn compile(row:&Value,rules:&Value)->Result<(Value,Value)>{
    compile_with_trace(row,rules,true)
}

pub(super) fn compile_with_trace(row:&Value,rules:&Value,trace:bool)->Result<(Value,Value)>{
    let original=crate::selected_carry_budget_tests::projection_with_trace(row,rules,trace)?;
    let mut plan=original["replayed_plan"].clone();
    let enrichment=row.get("enrichment").filter(|extra|!extra.is_null());
    if let Some(enrichment)=enrichment {
        let library=super::build_knowledge_tests::build(&plan["manifest"],Some(enrichment))?;
        plan["manifest"]["knowledge"]=library;
        let digest=crate::snapshot::sha(&super::bytes(&plan["manifest"])?);
        plan["manifest_sha256"]=digest.into();
    }
    let package=compile_plain(&plan,&original["author_budget"])?;
    Ok((plan,package))
}

pub(super) fn exact_frozen_plan(plan:&Value,row:&Value)->Result<()>{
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
