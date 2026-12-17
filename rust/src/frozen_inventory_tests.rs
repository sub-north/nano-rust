// Test-only differential of the live production inventory and a limited subset
// of the pinned frozen selection projection. No planner/export CLI changes.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{collections::BTreeSet,fs,path::Path};


pub(crate) fn listed(data:&Value,needle:&str)->bool{
    data.as_array().is_some_and(|array|array.iter().any(|entry|entry.as_str()==Some(needle)))
}
pub(crate) fn gate_patterns(name:&str, patterns:&Value)->Result<bool>{
    let names=patterns.as_array().context("Missing pinned file policy patterns")?;
    for pattern in names{
        let pattern=pattern.as_str().context("Invalid pinned pattern")?;
        ensure!(pattern.bytes().all(|b|!matches!(b,b'?'|b'['|b']')),
            "Frozen projection has an unsupported file pattern");
        // The pinned ecosystem manifest/verifier table uses only literal names
        // and *; compare bytes of those UTF-8 names without a shell or file glob.
        let bytes=name.as_bytes();
        let mut prior=vec![false;bytes.len()+1];
        prior[0]=true;
        for ch in pattern.bytes(){
            let mut next=vec![false;bytes.len()+1];
            if ch==b'*'{
                next[0]=prior[0];
                for (i,_) in bytes.iter().enumerate(){next[i+1]=prior[i+1]||next[i];}
            }else{
                for (i,b) in bytes.iter().enumerate(){next[i+1]=prior[i]&&ch==*b;}
            }
            prior=next;
        }
        if prior[bytes.len()]{return Ok(true);}
    }
    Ok(false)
}

pub(crate) fn basename(path:&str)->&str{path.rsplit('/').next().unwrap_or(path)}

pub(crate) fn ownership_context<'a>(repo:&'a crate::snapshot::Repo,rules:&'a Value)
    ->Result<(BTreeSet<&'a str>,BTreeSet<&'a str>)>{
    // The current snapshot lacks the exact configured Python test collector.
    // This auditable subset must not accept a scope using that discovery seam.
    ensure!(!repo.rows.iter().any(|row|matches!(basename(&row.path),
        "pytest.ini"|".pytest.ini"|"pytest.toml"|".pytest.toml"|"pyproject.toml"|"setup.cfg"|"tox.ini")),
        "Configured Python test collection is not supported by the frozen inventory projection");
    let tables=rules["ecosystems"].as_object().context("Missing pinned ownership table")?;
    let node_manifest=&rules["ecosystems"]["node"]["manifests"];
    let mut node_roots=BTreeSet::new();
    let mut manifests=BTreeSet::new();
    for row in &repo.rows{
        let name=basename(&row.path);
        for (ecosystem,table) in tables{
            if gate_patterns(name,&table["manifests"])?{manifests.insert(ecosystem.as_str());}
        }
        if name.ends_with(".json")&&gate_patterns(name,node_manifest)?{
            node_roots.insert(row.path.rsplit_once('/').map_or("",|(parent,_)|parent));
        }
    }
    let mut modules=BTreeSet::new();
    for row in &repo.rows{
        if listed(&rules["modules"],&row.ext) && node_roots.iter().any(|folder|
           folder.is_empty()||row.path.strip_prefix(folder).is_some_and(|tail|tail.starts_with('/'))) {
            // Snapshot's typed UTF-8 read remains mandatory for this narrow
            // audit. Non-text and NUL-bearing module-like files never become source.
            if row.text.as_deref().is_some_and(|s|!s.as_bytes().iter().take(8192).any(|b| *b==0))
                && !row.test {
                modules.insert(row.path.as_str());
            }
        }
    }
    let present=manifests.into_iter().filter(|owner|{
        let table=&tables[*owner];
        repo.rows.iter().any(|row|{
            let name=basename(&row.path);
            let any_ends=|field:&str|table[field].as_array().unwrap().iter()
                .filter_map(Value::as_str).any(|ext|name.len()>ext.len()&&name.ends_with(ext));
            any_ends("source")&&!any_ends("declarations")
                && (*owner!="node"||!listed(&rules["modules"],&row.ext)||modules.contains(row.path.as_str()))
        })
    }).collect::<BTreeSet<_>>();
    Ok((modules,present))
}

fn inventory(repo:&crate::snapshot::Repo,rules:&Value)->Result<Value>{
    let (modules,present)=ownership_context(repo,rules)?;
    let tables=rules["ecosystems"].as_object().context("Missing pinned ownership table")?;
    let mut out=serde_json::Map::new();
    for row in &repo.rows{
        if row.test||(!listed(&rules["source"],&row.ext)&&!modules.contains(row.path.as_str())) {continue;}
        let name=basename(&row.path);
        if listed(&rules["launchers"],name){continue;}
        let lower=row.path.to_lowercase();
        let pieces=lower.split('/').collect::<Vec<_>>();
        let last=pieces.len()-1;
        if listed(&rules["agent_files"],pieces[last])||
            pieces[..last].iter().any(|piece|listed(&rules["agents"],piece))||
            listed(&rules[if last==0 {"top_files"} else {"top_dirs"}],pieces[0]){continue;}
        let mut owned=false;
        for owner in &present{
            if gate_patterns(name,&tables[*owner]["verifier"])?{owned=true;break;}
        }
        if !owned{out.insert(row.path.clone(),serde_json::json!({"lines":row.lines,"sha256":row.sha}));}
    }
    Ok(Value::Object(out))
}

fn strings(values:&Value)->Result<BTreeSet<&str>>{
    let raw=values.as_array().context("Expected frozen list")?;
    let mut set=BTreeSet::new();
    for value in raw{
        let text=value.as_str().context("Expected frozen identifier")?;
        ensure!(set.insert(text),"Duplicate frozen identifier");
    }
    Ok(set)
}

pub(crate) fn selection(plan:&Value,explicit:Option<&Value>)->Result<Value>{
    // This projection intentionally consumes already frozen ownership arrays.
    // It is not the upstream's re-normalization or full frozen-plan validator.
    let manifest=plan["manifest"]["capabilities"].as_array().context("Missing frozen capability graph")?;
    let observed=plan["capabilities"].as_array().context("Missing frozen file ownership")?;
    let inventory=plan["inventory"].as_object().context("Missing frozen source inventory")?;
    let mut nodes=std::collections::BTreeMap::new();
    let mut order=Vec::new();
    let mut protected=BTreeSet::new();
    let mut graph_edges=std::collections::BTreeMap::new();
    for node in manifest{
        let id=node["id"].as_str().context("Missing frozen capability identifier")?;
        ensure!(nodes.insert(id,node).is_none(),"Duplicate frozen capability");
        order.push(id);
        if node["required"].as_bool().context("Invalid required capability")?{protected.insert(id);}
        let mut links=strings(&node["depends_on"])?;
        if !node["parent"].is_null(){links.insert(node["parent"].as_str().context("Invalid parent capability")?);}
        graph_edges.insert(id,links);
    }
    let owned=nodes.keys().copied().collect::<BTreeSet<_>>();
    ensure!(graph_edges.values().all(|edges|edges.is_subset(&owned)),"Frozen graph references unknown capability");
    let locked=strings(&plan["locked"])?;
    let mut removed=strings(explicit.unwrap_or(&plan["excluded"]))?;
    ensure!(locked.is_subset(&owned)&&removed.is_subset(&owned),"Unknown locked or excluded capability");
    protected.extend(locked);
    loop{
        let more=protected.iter().flat_map(|id|graph_edges[id].iter().copied())
            .filter(|id|!protected.contains(id)).collect::<BTreeSet<_>>();
        if more.is_empty(){break;}
        protected.extend(more);
    }
    loop{
        let more=owned.iter().filter(|id|!removed.contains(**id)&&!graph_edges[*id].is_disjoint(&removed))
            .copied().collect::<BTreeSet<_>>();
        if more.is_empty(){break;}
        removed.extend(more);
    }
    let conflicts=order.iter().filter(|id|removed.contains(**id)&&protected.contains(**id)).copied().collect::<Vec<_>>();
    if !conflicts.is_empty(){
        let mut detail=conflicts.iter().take(10).copied().collect::<Vec<_>>().join(", ");
        if conflicts.len()>10{detail.push_str(&format!(" and {} more",conflicts.len()-10));}
        anyhow::bail!("Exclusion conflicts with a core/locked capability or its dependency: {detail}");
    }
    let kept=owned.difference(&removed).copied().collect::<BTreeSet<_>>();
    let mut frozen_files=std::collections::BTreeMap::new();
    for node in observed{
        let id=node["id"].as_str().context("Missing frozen ownership identifier")?;
        let paths=strings(&node["files"])?;
        ensure!(owned.contains(id)&&frozen_files.insert(id,paths).is_none(),"Invalid frozen ownership identifier");
    }
    ensure!(frozen_files.len()==owned.len(),"Missing frozen ownership");
    let all_files=inventory.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let mapped=frozen_files.values().flat_map(|paths|paths.iter().copied()).collect::<BTreeSet<_>>();
    ensure!(mapped.is_subset(&all_files),"Frozen ownership references unknown source");
    let protected_files=all_files.difference(&mapped).copied().collect::<BTreeSet<_>>();
    let mut retained=protected_files.clone();
    for id in &kept{retained.extend(frozen_files[id].iter().copied());}
    let lines=retained.iter().try_fold(0u64,|sum,name| {
        sum.checked_add(inventory[*name]["lines"].as_u64().context("Invalid frozen lines")?)
           .context("Frozen line count overflow")
    })?;
    Ok(serde_json::json!({"kept":kept,"removed":removed,"retained_files":retained,"source_files":retained.len(),
        "source_lines":lines,"protected_files":protected_files}))
}
fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_FROZEN_ORACLE") else {return Ok(None);};
    let record=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(record["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected original pin");
    Ok(Some(record))
}
#[test]
fn frozen_inventory_matches_pinned_live_projects()->Result<()>{
    let Some(reference)=oracle()? else {eprintln!("Not an oracle run: explicit inputs not present");return Ok(());};
    let mut mismatches=Vec::new();
    for row in reference["rows"].as_array().context("Missing pinned inventory rows")? {
        let repo=crate::snapshot::read(Path::new(row["root"].as_str().context("Invalid controlled path")? ),".")?;
        let actual=inventory(&repo,&reference["rules"])?;
        let expected=row["inventory"].as_object().context("Expected actual upstream inventory")?;
        let actual=actual.as_object().context("Expected native inventory")?;
        let left=actual.keys().map(String::as_str).collect::<BTreeSet<_>>();
        let right=expected.keys().map(String::as_str).collect::<BTreeSet<_>>();
        let extra=left.difference(&right).collect::<Vec<_>>();
        let missing=right.difference(&left).collect::<Vec<_>>();
        let changed=left.intersection(&right).filter(|name|actual[**name]!=expected[**name]).collect::<Vec<_>>();
        if !extra.is_empty()||!missing.is_empty()||!changed.is_empty() {
            mismatches.push(format!("{} extra={extra:?} missing={missing:?} changed={changed:?}",row["case"]));
        } else {
            println!("PASS exact inventory {}: {} paths, line counts and SHA-256",row["case"],actual.len());
        }
        ensure!(repo.head.as_deref()==row["git_head"].as_str(),"Native git binding differs for {}",row["case"]);
    }
    ensure!(mismatches.is_empty(),"{}",mismatches.join("\n"));
    Ok(())
}
#[test]
fn frozen_inventory_public_plan_selection_projection_matches_pinned_replan()->Result<()> {
    let Some(reference)=oracle()? else {eprintln!("Not an oracle run: explicit inputs not present");return Ok(());};
    let rows=reference["plans"].as_array().context("Missing actual frozen plans")?;
    for row in rows {
        let result=selection(&row["plan"],None)?;
        ensure!(result==row["expected"],"Frozen selection projection differs for {}",row["case"]);
        println!("PASS exact protected/kept/removed/file/line projection: {}",row["case"]);
    }
    for row in reference["denied"].as_array().context("Missing actual invalid plan projections")? {
        let error=selection(&rows[0]["plan"],Some(&row["excluded"])).expect_err("Native accepted upstream-invalid frozen selection");
        ensure!(error.to_string()==row["upstream_error"].as_str().context("Invalid expected error")?,
            "Unexpected error for frozen selection: {}",row["excluded"]);
    }
    println!("PASS required dependency removal and unknown capability refusals");
    Ok(())
}

#[test]
fn frozen_inventory_explicitly_refuses_unported_pytest_collection_rule()->Result<()>{
    let Some(reference)=oracle()? else {return Ok(());};
    let configured=&reference["unsupported"];
    let root=Path::new(configured["root"].as_str().context("Missing scoped configuration fixture")?);
    let repo=crate::snapshot::read(root,".")?;
    ensure!(repo.rows.iter().any(|row|row.path=="behavior_sample.py"),"Fixture did not exercise the source-like test");
    ensure!(configured["original_inventory"].get("behavior_sample.py").is_none(),
        "Pinned original must exclude this configured pytest file from production");
    let error=inventory(&repo,&reference["rules"]).expect_err("Unsupported pytest-owned file was returned as known production");
    ensure!(error.to_string().contains("Configured Python test collection"),"Wrong refusal for unported capability");
    println!("PASS fails closed on actual configured pytest collection, no claim of parity");
    Ok(())
}
