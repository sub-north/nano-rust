use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_HISTORIC_REPLAY_ORACLE") else{return Ok(None);};
    let result=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(result["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(result))
}

fn matches_all_fields(actual:&Value,row:&Value)->Result<()>{
    let mut got=actual.clone();
    let mut expected=row["expected_replay"].clone();
    for (field,bits) in row["replay_float_bits"].as_object().context("Missing original whole-plan doubles")?{
        let slot=got.pointer_mut(field).with_context(||format!("Missing fresh full replay float {field}"))?;
        let native=format!("{:016x}",slot.as_f64().with_context(||format!("Invalid full replay float {field}"))?.to_bits());
        ensure!(bits.as_str()==Some(native.as_str()),"Whole-plan native float at {field} differs from original bits");
        let frozen=expected.pointer_mut(field).context("Original replay lost float")?;
        *slot=bits.clone();
        *frozen=bits.clone();
    }
    if got!=expected{
        let got=got.as_object().context("Expected complete fresh plan")?;
        let wanted=expected.as_object().context("Expected complete pinned plan")?;
        let different=got.keys().chain(wanted.keys()).filter(|k|got.get(*k)!=wanted.get(*k))
            .collect::<std::collections::BTreeSet<_>>();
        anyhow::bail!("Fresh whole replay differs in top-level fields {different:?}");
    }
    Ok(())
}

fn replay(row:&Value,rules:&Value)->Result<(Value,Value)>{
    let actual=crate::selected_carry_budget_tests::projection(row,rules)?;
    Ok((actual["replayed_plan"].clone(),actual["legacy_partition"].clone()))
}

#[test]
fn historic_replay_all_fields_and_scope_omission_match_actual_original()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["historical"].as_array().context("Missing actual historical oracle fixtures")?;
    ensure!(rows.len()==4,"Expected four pinned historical fixtures");
    let mut errors=Vec::new();
    for row in rows{
        let result=replay(row,&data["rules"]).and_then(|(plan,partition)|{
            matches_all_fields(&plan,row)?;
            ensure!(partition==row["expected_legacy_partition"],
                "Older no-rule placement differs from the actual original");
            Ok(plan)
        });
        match result{
            Ok(plan)=>println!("PASS whole original historical replay, exact fields/bits, and legacy scope placement: {}; fields={}",
                row["case"],plan.as_object().map_or(0,|v|v.len())),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"]))
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn historic_replay_refuses_changed_manifest_graph_findings_and_unknown_output()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let changes=data["replay_refusals"].as_array().context("Missing actual original tamper outcomes")?;
    ensure!(changes.len()==6,"Expected six distinct original replay refusals");
    let mut errors=Vec::new();
    for change in changes{
        let index=change["base_case"].as_u64().context("Missing native public fixture index")? as usize;
        let mut row=data["historical"][index].clone();
        row["saved_plan"]=change["saved_plan"].clone();
        let got=replay(&row,&data["rules"]).err().map(|err|err.to_string());
        if got.as_deref()==change["upstream_error"].as_str(){
            println!("PASS exact historical replay refusal: {}",change["case"]);
        }else{errors.push(format!("{}: {got:?}",change["case"]));}
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

use serde_json::json;

// The exact old plain plan envelope, reconstructed from the already bound
// fresh receipt. Coordinates from saved input are never used to read or write
// files. This path is not part of the CLI, service, installer or production run.
pub(crate) const DIFFERENT:&str="Frozen capability plan differs from its recomputed inventory, scope or manifest";
pub(crate) fn rebuild(
    case:&Value,saved:&Value,live:&Value,source:&Value,measured:&Value,
    manifest:Value,owned:Value,current:&Value,
)->Result<Value>{
    if let Some(scope)=saved.get("scopes"){
        if let Some(rule)=scope["rule"].as_i64().filter(|&value|value!=2){
            anyhow::bail!("This plan says that its scopes are cut by rule {rule}. This version cuts a plan by rule 2, or as plans were cut before they said how, and by no other: any other cut would give the plan's scopes other files than its job's authors were given.");
        }
        anyhow::bail!("Historical replay is only proved without a saved scope rule");
    }
    if let Some(findings)=saved.get("findings"){
        if findings.as_array().is_some_and(|rows|rows.is_empty()){anyhow::bail!("{DIFFERENT}");}
        ensure!(current.get("findings").is_some_and(|computed|computed==findings),"Historical replay with independently unbound blocking findings is not implemented");
    }
    ensure!(measured["complete"]==true&&measured["warnings"]==json!([]),
        "Historical replay requires the controlled complete, warning-free original inventory");
    let selected=&current["selection"];
    let mut step=selected.clone();
    step.as_object_mut().context("Fresh selected step is not an object")?.shift_remove("step");
    let minimum=serde_json::Map::from_iter(
        ["source_lines","retained_percent","kept","source_tokens","configuration_tokens","total_tokens","source_retained_percent"]
            .into_iter().map(|key|(key.to_owned(),selected[key].clone()))
    );
    let digest=crate::snapshot::sha(&crate::knowledge_envelope::bytes(&manifest)?);
    let mut result=json!({
        "schema_version":1,"operation":"capability_plan","status":"rewrite_planned","mode":"rewrite",
        "name":manifest["name"],"goal":manifest["goal"],"manifest":manifest,"manifest_sha256":digest,
        // The exact saved spelling is part of replay, after the trusted
        // current source path identity was checked; the string is not opened.
        "root":saved["root"],"git_head":live["git_head"],"complete":current["complete"],"warnings":current["warnings"],
        "inventory":source,"capabilities":owned,"baseline":current["baseline"],"protected_files":live["protected_files"],
        "retain_percent":case["rate"],"locked":[],"excluded":case["excluded"],
        "steps":[step],"selection":selected,"minimum":minimum,
        "checks":current["checks"],"unverified_capabilities":current["unverified_capabilities"],
        "limitations":crate::discovery::WORDS["plan_limits"],"source_budget":current["source_budget"],
        "size_measurement":measured,"protected_configuration_files":current["protected_configuration_files"],"scope_policy":"explicit"
    });
    if let Some(findings)=current.get("findings"){result["findings"]=findings.clone();}
    if let Some(imports)=saved.get("file_imports"){
        crate::static_cut_tests::validate_edges(imports,source)?;
        ensure!(imports==&current["file_imports"],"{DIFFERENT}");
        result["file_imports"]=current["file_imports"].clone();
    }
    ensure!(result==*saved,"{DIFFERENT}");
    Ok(result)
}


// Repeat the exact previously failing measured fixture as a parity test.
#[test]
fn historic_replay_measured_findings_bind_whole_plan_and_held_selection()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let rows=data["replay_boundary"].as_array().context("Missing finding receipt list")?;
    ensure!(rows.len()==2,"Expected optional selected-out and retained controls");
    let mut errors=Vec::new();
    for row in rows{
        let result=crate::selected_carry_budget_tests::projection(row,&data["rules"]).and_then(|out|{
            matches_all_fields(&out["replayed_plan"],row)?;
            ensure!(out["legacy_partition"]==row["expected_legacy_partition"],"Frozen finding changed the original historical scope cut");
            ensure!(out["replay_held_findings"]==row["expected_held"],"Fresh held findings differ from the pinned selected result");
            Ok(out)
        });
        match result {
            Ok(out)=>println!("PASS fresh parse-blocker, frozen identity, and original selection: {}; complete={}; held={}",row["case"],
                           out["replayed_plan"]["complete"],out["replay_held_findings"].as_array().map_or(0,Vec::len)),
            Err(err)=>errors.push(format!("{}: {err:#}",row["case"])),
        }
    }
    ensure!(errors.is_empty(),"{}",errors.join("\n"));
    Ok(())
}

#[test]
fn historic_replay_rejects_finding_fingerprint_tampering_and_omission_at_fresh_boundary()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let source=&data["replay_boundary"][0];
    for (label,mutate) in [
        ("altered fingerprint", false),
        ("silently removed finding",true),
    ]{
        let mut row=source.clone();
        if mutate {row["saved_plan"].as_object_mut().context("Missing saved object")?.shift_remove("findings");}
        else{row["saved_plan"]["findings"][0]["sha256"]="0".repeat(64).into();}
        let err=replay(&row,&data["rules"]).err().context("Fresh gate accepted tampered frozen finding identity")?;
        ensure!(err.to_string()=="Saved frozen findings differ from independently read source",
            "Wrong fresh-boundary failure for {label}: {err}");
        println!("PASS fresh source refuses {label}");
    }
    Ok(())
}
