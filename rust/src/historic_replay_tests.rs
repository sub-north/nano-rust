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
    ensure!(changes.len()==5,"Expected five distinct original replay refusals");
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
