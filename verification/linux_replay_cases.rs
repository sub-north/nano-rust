//! Differential memory-only; no publication, external tool step, or package execution.
use anyhow::{Context,Result,ensure};
use std::{fs,os::unix::fs::OpenOptionsExt,path::Path,sync::LazyLock};
use serde_json::Value;

static FOLD:LazyLock<Value>=LazyLock::new(||serde_json::from_str(include_str!(
    "../data/ucd-15.0.0-full-casefold.json")).expect("Pinned Unicode casefold table"));

fn original()->Result<Value>{
    let path=std::env::var_os("SUB_NANO_LINUX_REPLAY_ORACLE")
        .context("This explicit Linux replay requires receipts from pinned upstream")?;
    let raw=fs::read(path)?;
    let data=crate::strict_records::parse(&raw,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Wrong upstream pin");
    Ok(data)
}

fn inspect(row:&Value,rules:&Value)->Result<(usize,usize,usize)>{
    let (native_plan,package)=super::compile_knowledge_tests::compile_with_trace(row,rules,false)
        .context("Fresh source/plan/build/compile projection differs")?;
    super::compile_knowledge_tests::exact_frozen_plan(&native_plan,row)
        .context("Frozen plan data or IEEE floating-point values differ")?;
    ensure!(package==row["expected_compiled"],"Compiled envelope differs");
    let validated=super::validated(&super::bytes(&package)?)?;
    let files=crate::knowledge_directory::artifact_bytes(&validated)?;
    let expected=row["end_to_end_files"].as_object().context("Missing original files")?;
    let hashes=row["end_to_end_hashes"].as_object().context("Missing original hashes")?;
    ensure!(files.len()==6&&expected.len()==6&&hashes.len()==6,"Expected exact fixed-six inventory");
    for (name,body) in &files{
        ensure!(expected[name].as_str().map(str::as_bytes)==Some(body.as_slice())
            &&hashes[name].as_str()==Some(crate::snapshot::sha(body).as_str()),
            "In-memory file bytes or SHA differ: {name}");
    }
    // Validate the native candidate bytes without writing or claiming to
    // exercise the Windows handle walker or filesystem publication path.
    let checked=crate::knowledge_directory::validated_files(&files)?;
    ensure!(checked.validated_records()==&package,"Verified in-memory package changed");
    let query=row["end_to_end_queries"].as_array().context("Missing original queries")?;
    let denied=row["end_to_end_query_refusals"].as_array().context("Missing original query refusals")?;
    ensure!(query.len()==5&&denied.len()==3,"Unexpected query fixture inventory");
    for case in query{
        let response=crate::knowledge_query::slice(&checked,&case["input"],&FOLD)?;
        ensure!(response==case["result"]&&super::bytes(&response)?==super::bytes(&case["result"])?,
            "Canonical query differs");
    }
    for case in denied{
        let err=crate::knowledge_query::slice(&checked,&case["input"],&FOLD)
            .expect_err("Original refused query was accepted");
        ensure!(Some(err.to_string().as_str())==case["error"].as_str(),"Query refusal reason differs");
    }
    Ok((files.len(),query.len(),denied.len()))
}

#[test]
fn linux_replay_raw_source_to_memory_only_artifact_and_query()->Result<()>{
    let oracle=original()?;
    let cases=oracle["compile_cases"].as_array().context("Missing original raw source cases")?;
    ensure!(cases.len()==4,"Expected four pinned public or modified-public fixture cases");
    let mut done=(0,0,0);
    let mut gaps=Vec::new();
    for row in cases {
        match inspect(row,&oracle["rules"]){
            Ok((files,query,refusals))=>{
                done=(done.0+files,done.1+query,done.2+refusals);
                println!("PASS Ubuntu exact raw plan/build/compile + {files} memory-only file bytes + {query} queries + {refusals} refusals: {}",row["case"]);
            },
            Err(problem)=>{
                let finding=format!("{}: {problem:#}",row["case"]);
                println!("REPLAY MISMATCH {finding}");
                gaps.push(finding);
            },
        }
    }
    ensure!(gaps.is_empty(),"Linux replay mismatches: {}",gaps.join(" | "));
    ensure!(done==(24,20,12),"Incomplete Ubuntu replay case coverage");
    println!("PASS Ubuntu 24 exact in-memory artifact bytes/SHA, 20 query responses and 12 exact refusals; no Rust package was written");
    Ok(())
}

#[test]
fn linux_replay_existing_link_scope_and_posix_open_are_refused()->Result<()>{
    let data=original()?;
    let row=data["refused"].as_array().context("Missing pinned refusal cases")?.iter()
        .find(|row|row["case"]=="linked carry").context("Missing original linked carry refusal")?;
    let root=Path::new(row["root"].as_str().context("Missing original fixture root")?);
    let linked=root.join("redirect.csv");
    ensure!(fs::symlink_metadata(&linked)?.file_type().is_symlink(),"Expected original runner-created symlink");
    ensure!(fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW|libc::O_NONBLOCK)
        .open(&linked).err().and_then(|err|err.raw_os_error())==Some(libc::ELOOP),
        "Ubuntu file-open adapter followed or misdiagnosed the symlink");
    let err=crate::selected_carry_budget_tests::projection(row,&data["rules"]).expect_err("Native allowed linked carry");
    ensure!(Some(err.to_string().as_str())==row["upstream_error"].as_str(),
        "Linux linked carry differs from original refusal: {err}");
    let link_scope=crate::snapshot::read(root,"redirect.csv").err().context("Native followed linked scope")?;
    ensure!(link_scope.to_string()=="Linked scope is not supported","Linux snapshot link boundary differs");
    println!("PASS pinned linked carry refusal, existing symlink rejected in native scope and no-follow input open (ELOOP)");
    Ok(())
}
