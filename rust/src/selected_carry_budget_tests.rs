// Model pin: NVIDIA Nanolize 749b983b059d8ccc957b9e717709bb68a011b1b7.
// This stage remains test-only and cannot export any source or package.
use anyhow::{Context,Result,ensure};
use serde_json::{Value,json};
use std::{fs,path::Path};

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_SELECTED_BUDGET_ORACLE") else {return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}


// Test-only composition from fresh observations; not a replacement for the
// original planner's full graph/check, findings, import, or output contracts.
use std::{collections::{BTreeMap,BTreeSet},os::windows::fs::MetadataExt};

fn carry_input(root:&Path, raw:&Value, repo:&crate::snapshot::Repo, source:&Value)->Result<BTreeSet<String>>{
    let Some(list)=raw.get("carry") else {return Ok(BTreeSet::new());};
    if list.is_null(){return Ok(BTreeSet::new());}
    let plain_error="Manifest carry must list distinct relative file paths of the original";
    let list=list.as_array().context(plain_error)?;
    // The public reference's cap equals the snapshot count bound. This
    // particular projection does not advertise arbitrary giant manifests.
    ensure!(list.len()<=10000,plain_error);
    let mut unique=BTreeSet::new();
    for entry in list {
        let name=entry.as_str().context(plain_error)?;
        ensure!(!name.is_empty()&&!name.contains(['\0','\\',':'])&&
            (name=="."||!name.split('/').any(|part|matches!(part,""|"."|"..")))&&unique.insert(name.to_owned()),plain_error);
    }
    for entry in list {
        let name=entry.as_str().unwrap();
        let row=repo.rows.iter().find(|row|row.path==name);
        ensure!(!(source.get(name).is_none()&&row.is_some_and(|item|item.test)),
            "Manifest carry cannot name a test file (tests stay the verifier's): {name}");
        // The snapshot does not list either ignored or linked paths as
        // ordinary files. Use the pinned _carried_in refusal before rereading
        // a missing/reparse path under the live reviewed root.
        ensure!(row.is_some(),"Manifest carry names no ordinary file of the reviewed original (a file that is ignored, generated or reached through a symbolic link cannot be carried): {name}");
        let mut cursor=root.to_path_buf();
        let reject=||format!("Manifest carry names no ordinary file of the original: {name}");
        for part in name.split('/') {
            cursor.push(part);
            let info=fs::symlink_metadata(&cursor).with_context(||reject())?;
            ensure!(info.file_attributes()&0x400==0,"{}",reject());
        }
        ensure!(fs::symlink_metadata(&cursor).with_context(||reject())?.is_file(),"{}",reject());
    }
    Ok(unique)
}

fn coverage(selector:&str,name:&str)->bool {
    let selector=selector.strip_prefix("./").unwrap_or(selector).trim_end_matches('/');
    selector=="."||name==selector||name.strip_prefix(selector).is_some_and(|tail|!selector.is_empty()&&tail.starts_with('/'))
}


// An explicitly bounded saved-plan input check. Matching this plain prefix
// does not validate the complete plan, authenticate its provenance, or allow
// the runtime to execute, renew, or export it.
fn bind_saved_prefix(
    saved:&Value, case:&Value, live:&Value, source:&Value, measured:&Value,
    manifest_carry:&BTreeSet<String>,
)->Result<()>{
    ensure!(saved["schema_version"].as_u64()==Some(1)&&saved["operation"]=="capability_plan",
        "Saved input must be the supported frozen capability plan schema");
    ensure!(saved["mode"]=="rewrite"&&saved["scope_policy"]=="explicit"
        &&saved["source_budget"]["policy"]=="advisory","Saved input uses an unsupported replan policy");
    let saved_root=saved["root"].as_str().context("Saved root must be an explicit local path")?;
    let live_root=live["root"].as_str().context("Fresh root must be an explicit local path")?;
    // Windows runner temp may spell its path using an 8.3 alias. The original
    // stores its resolved form; only canonicalize the trusted root that was
    // just read. Never touch a path supplied by the unchecked saved plan.
    let canonical=fs::canonicalize(Path::new(live_root)).context("Cannot identify the trusted live source root")?;
    let canonical=canonical.to_str().context("Invalid UTF-8 in trusted root")?;
    let ordinary=canonical.strip_prefix(r"\\?\").unwrap_or(canonical);
    let local=|input:&str| {
        let clean=input.replace('\\',"/");
        if clean.as_bytes().get(1)==Some(&b':') && clean.as_bytes().get(2)==Some(&b'/') &&
            clean.as_bytes()[0].is_ascii_alphabetic() {
            Some(format!("{}{}",(clean.as_bytes()[0] as char).to_ascii_uppercase(),&clean[1..]))
        }else{None}
    };
    let old=local(saved_root).context("Saved root must be an explicit local path")?;
    ensure!(local(live_root).as_deref()==Some(old.as_str())||local(ordinary).as_deref()==Some(old.as_str()),
        "Saved source root differs from the spelling or canonical path of the fresh native snapshot");
    ensure!(saved["git_head"]==live["git_head"],"Saved Git identity differs from the fresh native snapshot");
    ensure!(saved["inventory"]==*source,"Saved source inventory differs from the fresh native snapshot");
    ensure!(saved["size_measurement"]==*measured,"Saved token measurement differs from the fresh native measurement");
    ensure!(saved["retain_percent"]==case["rate"]&&saved["excluded"]==case["excluded"]&&saved["locked"]==json!([]),
        "Saved plan request differs from the supported raw scope inputs");
    ensure!((case["with_measured_findings"]==true||saved["complete"]==measured["complete"])&&(case["with_rule2_partition"]==true||saved["warnings"]==measured["warnings"]),
        "Saved completeness or warnings differ from the supported fresh reads");

    let mut manifest=live["manifest"].clone();
    if !manifest_carry.is_empty(){ manifest["carry"]=json!(manifest_carry); }
    let historic=case["with_saved_replay"]==true;
    let prior_manifest="Saved normalized plain manifest differs from the fresh native manifest";
    let prior_ownership="Saved capability ownership differs from the fresh native receipt";
    let historic_diff=crate::historic_replay_tests::DIFFERENT;
    ensure!(saved["manifest"]==manifest,"{}",if historic{historic_diff}else{prior_manifest});
    let digest=crate::snapshot::sha(&crate::knowledge_envelope::bytes(&manifest)?);
    ensure!(saved["manifest_sha256"].as_str()==Some(digest.as_str()),
        "Saved manifest SHA-256 differs from the fresh native normalized manifest");

    let caps=fresh_owned(live,measured)?;
    ensure!(saved["capabilities"]==caps,"{}",if historic{historic_diff}else{prior_ownership});
    Ok(())
}

fn fresh_owned(live:&Value,measured:&Value)->Result<Value>{
    let mut caps=live["capabilities"].clone();
    for row in caps.as_array_mut().context("Missing fresh ownership")? {
        let tokens=row["files"].as_array().context("Missing fresh owned files")?.iter().try_fold(0u64,|total,path|{
            let path=path.as_str().context("Invalid fresh ownership path")?;
            total.checked_add(measured["inventory"][path]["tokens"].as_u64().unwrap_or(0))
                .context("Frozen ownership token total overflow")
        })?;
        row["own_tokens"]=json!(tokens);
    }
    Ok(caps)
}

pub(crate) fn projection(case:&Value,rules:&Value)->Result<Value>{
    projection_with_trace(case,rules,true)
}

pub(crate) fn projection_with_trace(case:&Value,rules:&Value,trace:bool)->Result<Value>{
    let root=Path::new(case["root"].as_str().context("Invalid controlled folder")?);
    let raw=&case["raw"];
    let repo=crate::snapshot::read(root,".")?;
    let source=repo.inventory();
    let carry=carry_input(root,raw,&repo,&source)?;
    let rate=&case["rate"];
    let numeric=rate.as_f64().filter(|v|v.is_finite()&&(0.0..=100.0).contains(v))
        .context("retain_percent must be a finite number between 0 and 100")?;
    ensure!(numeric>0.0,"A rewrite source target must be greater than 0 percent");
    let mut ownership_manifest=raw.clone();
    ownership_manifest.as_object_mut().context("Missing ordinary manifest")?.shift_remove("carry");
    if case["with_rule2_partition"]==true {crate::rule2_scope_tests::validate_raw_graph(&ownership_manifest)?;}
    if case["with_check_scope"]==true {
        crate::selected_checks_tests::validate_scope_declarations(root,&ownership_manifest)?;
    }
    let live=crate::live_ownership_tests::desktop_value(root,&ownership_manifest)?;
    ensure!(live["inventory"]==source,"The plain live ownership report lost or changed a measured inventory path");

    // Reuse the exact native production-path snapshot and already tested token
    // receipt. Do not consult any original plan fields or desktop budget.
    let carry_refs=carry.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let fresh=if case["with_measured_findings"]==true {
        Some(crate::frozen_findings_tests::FreshFindings::inspect(&repo,&source)?)
    }else{None};
    let measured=if let Some(fresh)=fresh.as_ref(){
        crate::token_measurement_tests::measure_with_frozen_source_findings(root,&repo,rules,&carry_refs,fresh)?
    }else{crate::token_measurement_tests::measure(root,&repo,rules,&carry_refs,None)?};
    if let Some(expected)=case.get("expected_measurement") {
        ensure!(&measured==expected,"Fresh native measurement differs from the original receipt");
    }
    if let Some(expected)=case.get("expected_inventory"){
        ensure!(&source==expected,"Native live production source inventory differs from pinned output");
    }
    let rows=live["capabilities"].as_array().context("Missing native live ownership")?;
    if let Some(expected)=case.get("original_ownership") {
        let projection=rows.iter().map(|row|json!({"id":row["id"],"paths":row["paths"],"files":row["files"]})).collect::<Vec<_>>();
        ensure!(Value::Array(projection)==*expected,"Live Rust ownership differs from pinned output");
    }

    if let Some(saved)=case.get("saved_plan"){
        bind_saved_prefix(saved,case,&live,&source,&measured,&carry)?;
    }
    let mut selected=crate::frozen_inventory_tests::selection(&live,case.get("excluded"))?;
    let projected=selected.as_object_mut().context("Invalid selected projection")?;
    projected.shift_remove("protected_files");
    let list=|value:&Value|->Result<BTreeSet<String>>{
        value.as_array().context("Missing selected list")?.iter().map(|item|
            Ok(item.as_str().context("Invalid selected item")?.to_owned())).collect()
    };
    let removed=list(&projected["removed"])?;
    let retained=list(&projected["retained_files"])?;
    let mut owned=BTreeSet::new();
    let mut removed_owned=BTreeSet::new();
    let mut selectors=BTreeMap::new();
    for row in rows{
        let id=row["id"].as_str().context("Missing ownership identifier")?;
        let files=list(&row["files"])?;
        if removed.contains(id){removed_owned.extend(files.iter().cloned());}
        owned.extend(files);
        selectors.insert(id,list(&row["paths"])?);
    }
    let mut left_out=BTreeSet::new();
    for name in carry.iter(){
        if removed_owned.contains(name)&&!retained.contains(name){
            left_out.insert(name.clone());
        } else if !owned.contains(name) {
            let holders=selectors.iter().filter(|(_,paths)|paths.iter().any(|selector|coverage(selector,name)))
                .map(|(id,_)|*id).collect::<Vec<_>>();
            if !holders.is_empty()&&holders.iter().all(|holder|removed.contains(*holder)){
                left_out.insert(name.clone());
            }
        }
    }
    if let Some(saved)=case.get("saved_plan"){
        let before=saved["selection"].as_object().context("Missing saved selection")?;
        for key in ["kept","removed","retained_files","source_files","source_lines"] {
            ensure!(before.get(key)==projected.get(key),"Saved selection's {key} differs from fresh native scope");
        }
        if let Some(recorded)=before.get("carry_left_out"){
            ensure!(!left_out.is_empty()&&*recorded==json!(left_out),
                "Saved explicit carried-file exclusions differ from fresh native scope");
        }
        // With no mark and no possible exclusions the original considers a
        // plan modern. With no mark and possible exclusions, it is the
        // saved legacy form and must retain all carried files.
        let inferred_modern=before.contains_key("carry_left_out")||left_out.is_empty();
        if !inferred_modern{left_out.clear();}
        let trace_fields: &[&str] = if case["with_es_imports"] == true { &[] } else if case["with_static_cut"] == true { &["file_imports"] } else if case["with_check_scope"] == true { &["file_imports", "scopes"] } else { &["file_imports", "scopes", "checks"] };
        let earliest=trace_fields.iter().copied().find(|key|live[*key]!=saved[*key]);
        if trace {
            println!("TRACE {}: saved carry policy {}; first unchecked field difference in this invocation: {}",
                case["case"],if inferred_modern {"modern"}else{"legacy"},earliest.unwrap_or("none observed"));
        }
    } else if case["carry_follows_selection"].as_bool()==Some(false) {
        left_out.clear();
    }
    let carried=carry.difference(&left_out).cloned().collect::<BTreeSet<_>>();
    let omitted=measured["excluded_files"].as_object().context("Missing exclusion receipt")?;
    let with_measured=carried.iter().chain(omitted.iter().filter_map(|(path,item)|
        (item["category"]=="carried"&&!left_out.contains(path)).then_some(path))).cloned().collect::<BTreeSet<_>>();

    let measurement=measured["inventory"].as_object().context("Missing native file-token receipt")?;
    let listed=source.as_object().context("Missing live source paths")?;
    let original_lines=listed.values().try_fold(0u64,|total,row|{
        total.checked_add(row["lines"].as_u64().context("Invalid live line count")?).context("Live line total overflow")
    })?;
    let selected_lines=projected["source_lines"].as_u64().context("Invalid selected line count")?;
    let selected_source=retained.iter().try_fold(0u64,|total,path|{
        total.checked_add(measurement.get(path).and_then(|row|row["tokens"].as_u64()).unwrap_or(0))
            .context("Selected source token total overflow")
    })?;
    let config=measured["configuration_tokens"].as_u64().context("Invalid configuration totals")?;
    let selected_total=selected_source.checked_add(config).context("Selected token total overflow")?;
    let baseline_total=measured["total_tokens"].as_u64().context("Missing measured token baseline")?;
    projected.insert("step".into(),json!(0));
    projected.insert("retained_percent".into(),json!(if baseline_total==0{100.0}else{(100*selected_total) as f64/baseline_total as f64}));
    projected.insert("source_retained_percent".into(),json!(if original_lines==0{100.0}else{(100*selected_lines) as f64/original_lines as f64}));
    projected.insert("source_tokens".into(),json!(selected_source));
    projected.insert("configuration_tokens".into(),json!(config));
    projected.insert("total_tokens".into(),json!(selected_total));
    projected.insert("removed_now".into(),json!(removed));
    projected.insert("reason".into(),crate::discovery::WORDS["selection_reason"].clone());
    if !left_out.is_empty(){projected.insert("carry_left_out".into(),json!(left_out));}
    let author=json!({"metric":"tokens","baseline_tokens":baseline_total,
        "target_tokens":(baseline_total as f64*numeric/100.0).floor() as u64,
        "target_percent":rate,"tokenizer":measured["tokenizer"],"estimate_only":true,"policy":"advisory"});
    let mut budget=author.clone();
    budget["kind"]=json!("rewrite_target");
    budget["target_lines"]=json!(original_lines as f64*numeric/100.0);
    budget["actual_lines"]=Value::Null;
    let config_paths=measurement.iter().filter_map(|(path,item)|
        (item["category"]=="configuration").then_some(path)).collect::<BTreeSet<_>>();
    let baseline=json!({"source_files":listed.len(),"source_lines":original_lines,
        "source_tokens":measured["source_tokens"],"configuration_tokens":config,"total_tokens":baseline_total,
        "tokenizer":measured["tokenizer"],"metric":"tokens","complete":measured["complete"]});
    let mut result=json!({"selection":selected,"source_budget":budget,"baseline":baseline,
        "protected_configuration_files":config_paths,"complete":measured["complete"],"warnings":measured["warnings"],
        "author_budget":author,"carried_paths":carried,"carried_paths_measured":with_measured,"normalized_carry":carry});
    if case["with_check_scope"]==true {
        let (buckets,unverified)=crate::selected_checks_tests::scope_checks(
            &live["manifest"],rows,&result["selection"]["kept"])?;
        if let Some(saved)=case.get("saved_plan") {
            ensure!(saved["checks"]==buckets,"Saved selected check buckets differ from the native classified checks");
            ensure!(saved["unverified_capabilities"]==unverified,
                "Saved unverified capabilities differ from the native selected coverage");
        }
        result["checks"]=buckets;
        result["unverified_capabilities"]=unverified;
    }
    let replaying=case["with_saved_replay"]==true;
    if case["with_static_cut"]==true&&!replaying {
        let cut=crate::static_cut_tests::fresh_cut(&repo,&source)?;
        if let Some(saved)=case.get("saved_plan"){
            crate::static_cut_tests::validate_saved(&saved["scopes"],&source)?;
            ensure!(saved["scopes"]==cut,"Saved C/C++ include cut differs from the fresh native source");
        }
        result["scopes"]=cut;
    }
    if case["with_es_imports"]==true {
        let imports=crate::static_es_imports_tests::fresh_imports(&repo,&source)?;
        if let Some(saved)=case.get("saved_plan").filter(|_|!replaying){
            crate::static_cut_tests::validate_edges(&saved["file_imports"],&source)?;
            ensure!(saved["file_imports"]==imports,"Saved static import graph differs from the fresh native source");
        }
        result["file_imports"]=imports;
    }
    if case["with_rule2_partition"]==true&&!replaying {
        let partition=crate::rule2_scope_tests::projection(rows,&measured,&source,&result,&case["scope_limit"])?;
        let warnings=crate::rule2_scope_tests::warnings(&measured["warnings"],&partition)?;
        if let Some(saved)=case.get("saved_plan"){
            ensure!(saved["warnings"]==warnings,"Saved scope cycle warnings differ from the fresh native graph");
        }
        result["warnings"]=warnings;
        result["scope_partition"]=partition;
    }
    if replaying{
        let saved=case.get("saved_plan").context("Historical replay needs fresh-bound saved input")?;
        if let Some(fresh)=fresh.as_ref(){
            fresh.bind_snapshot(&measured,saved)?;
            fresh.apply(&mut result,&measured)?;
        }
        let mut manifest=live["manifest"].clone();
        if !carry.is_empty(){manifest["carry"]=json!(carry);}
        let owned=fresh_owned(&live,&measured)?;
        let envelope=crate::historic_replay_tests::rebuild(case,saved,&live,&source,&measured,manifest,owned,&result)?;
        result["legacy_partition"]=crate::rule2_scope_tests::historical_unsplit(rows,&measured,&envelope,&result)?;
        result["replayed_plan"]=envelope;
    }
    Ok(result)
}

pub(crate) fn matches_receipt(actual:&Value,row:&Value)->Result<()>{
    let mut got=actual.clone();
    let mut want=row["expected"].clone();
    let bits=row["budget_double_bits"].as_object().context("Missing original budget double bits")?;
    for (parent,field) in [("selection","retained_percent"),("selection","source_retained_percent"),("source_budget","target_lines")]{
        let key=format!("{parent}.{field}");
        let exact=bits.get(&key).and_then(Value::as_str).context("Missing pinned double")?;
        let number=got[parent].as_object_mut().and_then(|obj|obj.shift_remove(field))
            .and_then(|value|value.as_f64()).with_context(||format!("Missing native {key}"))?;
        let raw=format!("{:016x}",number.to_bits());
        ensure!(raw==exact,"IEEE-754 mismatch for {key}: native={raw}, original={exact}");
        ensure!(want[parent].as_object_mut().and_then(|obj|obj.shift_remove(field)).is_some(),
            "Missing original field for {key}");
    }
    if got!=want{
        let got=got.as_object().context("Missing native plan projection")?;
        let want=want.as_object().context("Missing original plan projection")?;
        let mut fields=Vec::new();
        for (field,value) in want{
            if got.get(field)!=Some(value){
                if let (Some(a),Some(b))=(got.get(field).and_then(Value::as_object),value.as_object()){
                    let sub=b.iter().filter(|(k,v)|a.get(*k)!=Some(*v)).map(|(k,_)|k).collect::<Vec<_>>();
                    fields.push(format!("{field}/{sub:?}"));
                }else{
                    fields.push(field.clone());
                }
            }
        }
        anyhow::bail!("Differing receipt fields {fields:?}");
    }
    Ok(())
}

#[test]
fn selected_carry_budget_original_public_raw_scopes_match()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut errors=Vec::new();
    for row in data["cases"].as_array().context("Missing exact scoped receipt fixtures")? {
        match projection(row,&data["rules"]).and_then(|result|{matches_receipt(&result,row)?;Ok(result)}) {
            Ok(result)=>{
                println!("PASS exact selected budget and carry, including original double bits: {}; left_out={}; source={}; configuration={}; target={}",
                    row["case"], result["selection"]["carry_left_out"],result["selection"]["source_tokens"],
                    result["selection"]["configuration_tokens"],result["source_budget"]["target_tokens"]);
            }
            Err(error)=>errors.push(format!("{}: {error}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}
#[test]
fn selected_carry_budget_exact_original_raw_refusals()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut failures=Vec::new();
    for row in data["refused"].as_array().context("Missing actual refusal fixtures")? {
        match projection(row,&data["rules"]){
            Err(err) if row["upstream_error"].as_str()==Some(err.to_string().as_str())=>{
                println!("PASS exact original refusal: {}",row["case"]);
            }
            other=>failures.push(format!("{}: {:?}",row["case"],other.err().map(|e|e.to_string()))),
        }
    }
    ensure!(failures.is_empty(),"{}",failures.join("\n"));
    Ok(())
}
