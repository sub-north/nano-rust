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

fn projection(case:&Value,_rules:&Value)->Result<Value>{
    // Baseline: actual existing desktop planner (not invented fixture results)
    // always selects all and has no actual scope-dependent carry measurement.
    let root=Path::new(case["root"].as_str().context("Invalid controlled folder")?);
    let repo=crate::snapshot::read(root,".")?;
    let html=crate::planner::render(&repo,&case["raw"])?;
    let (_,tail)=html.split_once(r#"<script id="nanolize-data" type="application/json">"#).context("Missing desktop plan")?;
    let (payload,_)=tail.split_once("</script>").context("Unclosed desktop plan")?;
    let result=crate::strict_records::parse(payload.as_bytes(),16*1024*1024)?;
    let plan=&result["plan"];
    let mut budget=plan["source_budget"].clone();
    for key in ["kind","target_lines","actual_lines"] {
        budget.as_object_mut().unwrap().remove(key);
    }
    let raw=plan["manifest"].get("carry").cloned().unwrap_or(json!([]));
    Ok(json!({"selection":plan["selection"],"baseline":plan["baseline"],"source_budget":plan["source_budget"],
         "complete":plan["complete"],"warnings":plan["warnings"],"protected_configuration_files":plan["protected_configuration_files"],
         "author_budget":budget,"carried_paths":raw,"carried_paths_measured":raw,"normalized_carry":raw}))
}

#[test]
fn selected_carry_budget_original_public_raw_scopes_match()->Result<()>{
    let Some(data)=oracle()? else {return Ok(());};
    let mut errors=Vec::new();
    for row in data["cases"].as_array().context("Missing exact scoped receipt fixtures")? {
        match projection(row,&data["rules"]) {
            Ok(result) if result==row["expected"]=>{
                println!("PASS exact selected budget and carry: {}; left_out={}; source={}; configuration={}; target={}",
                    row["case"], result["selection"]["carry_left_out"],result["selection"]["source_tokens"],
                    result["selection"]["configuration_tokens"],result["source_budget"]["target_tokens"]);
            }
            Ok(result)=>{
                let same=result.as_object().context("Missing native receipt")?;
                let expected=row["expected"].as_object().context("Missing original receipt")?;
                let diff=expected.keys().filter(|key|same.get(*key)!=expected.get(*key)).collect::<Vec<_>>();
                errors.push(format!("{}: differing result fields {diff:?}",row["case"]));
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
