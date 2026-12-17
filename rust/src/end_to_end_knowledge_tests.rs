use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{fs,io::ErrorKind,path::Path};
use crate::knowledge_handles::hardened_export_tests::{Phase,ScratchPublisher};

fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_END_TO_END_KNOWLEDGE_ORACLE") else{return Ok(None);};
    let data=crate::strict_records::parse(&fs::read(path)?,32*1024*1024)?;
    ensure!(data["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected pinned original");
    Ok(Some(data))
}


use std::sync::LazyLock;

static FOLD:LazyLock<Value>=LazyLock::new(||serde_json::from_str(include_str!(
    "../data/ucd-15.0.0-full-casefold.json")).expect("the same pinned casefold table used by the CLI"));

#[test]
fn end_to_end_knowledge_actual_source_to_compiled_artifact_and_queries()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let cases=data["compile_cases"].as_array().context("Missing original compiler/artifact outputs")?;
    ensure!(cases.len()==4,"Expected four actual original scope cases");
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let writer=ScratchPublisher::new(&area,"atomic-packages")?;
    let mut compared_files=0;
    let mut positives=0;
    let mut refused=0;
    let mut overwrite_refused=0;
    for (index,row) in cases.iter().enumerate(){
        let (frozen,package)=super::compile_knowledge_tests::compile(row,&data["rules"])?;
        super::compile_knowledge_tests::exact_frozen_plan(&frozen,row)?;
        ensure!(package==row["expected_compiled"],"Fresh source compiler package differs from original");
        let valid=super::validated(&super::bytes(&package)?)?;
        let filemap=crate::knowledge_directory::artifact_bytes(&valid)?;
        let name=format!("compiled-case-{index}");
        let target=writer.child(&name)?;
        let dest=writer.write(&name,&valid,|phase|{
            if matches!(phase,Phase::Member(_)|Phase::BeforePublish){
                ensure!(missing(&target),"Final package appeared before checked atomic publication");
            }
            Ok(())
        })?;
        let actual=crate::knowledge_handles::read(&dest)?;
        ensure!(actual==filemap,"Ordinary checked Windows handles returned different native bytes");
        let utf8=row["end_to_end_files"].as_object().context("Missing actual original file bytes")?;
        let hashes=row["end_to_end_hashes"].as_object().context("Missing actual original file hashes")?;
        ensure!(utf8.len()==6&&hashes.len()==6&&actual.len()==6,"Expected exact six-file package inventory");
        for (member,bytes) in &actual {
            let hash=crate::snapshot::sha(bytes);
            ensure!(utf8.get(member).and_then(Value::as_str).map(str::as_bytes)==Some(bytes.as_slice())
                &&hashes.get(member).and_then(Value::as_str)==Some(hash.as_str()),
                "Actual native disk bytes or SHA-256 differ for {} / {member}",row["case"]);
            println!("PASS original disk SHA-256: {} / {member}: {hash}",row["case"]);
            compared_files+=1;
        }
        let checked=crate::knowledge_directory::validated_files(&actual)?;
        ensure!(checked.validated_records()==&package &&
            crate::knowledge_directory::artifact_bytes(&checked)?==actual,
            "Validated native directory does not round-trip deterministically");
        let rejected=writer.write(&name,&valid,|_|Ok(())).expect_err("Owned existing package was overwritten");
        ensure!(rejected.to_string()=="Fixture export destination already exists",
            "Repeat write did not refuse the already claimed directory");
        ensure!(crate::knowledge_handles::read(&dest)?==actual,
            "Repeat-write refusal changed an existing verified artifact");
        overwrite_refused+=1;

        let query=row["end_to_end_queries"].as_array().context("Missing original read-back queries")?;
        ensure!(query.len()==5,"Expected five actual query comparisons per package");
        for case in query{
            let response=crate::knowledge_query::slice(&checked,&case["input"],&FOLD)?;
            ensure!(response==case["result"]&&super::bytes(&response)?==super::bytes(&case["result"])?,
                "Read-back native query differs from the original result on {}",row["case"]);
            positives+=1;
        }
        let query_refusals=row["end_to_end_query_refusals"].as_array().context("Missing actual original read-back query refusals")?;
        ensure!(query_refusals.len()==3,"Expected three negative query cases per package");
        for case in query_refusals{
            let error=crate::knowledge_query::slice(&checked,&case["input"],&FOLD).expect_err("Malformed query reached verified package results");
            ensure!(Some(error.to_string().as_str())==case["error"].as_str(),"Native read-back refused at a different query boundary: {error}");
            refused+=1;
        }
        println!("PASS fresh native scoped compile → atomic isolated 6-file write → checked readback → 5 exact queries / 3 exact refusals: {}",row["case"]);
    }
    ensure!((compared_files,positives,refused,overwrite_refused)==(24,20,12,4),"Incomplete end-to-end coverage");
    println!("PASS 24 exact original disk hashes, 20 exact query outputs, 12 exact query refusals and 4 no-overwrite controls");

    // Reusing this fixture after parity is deliberate; it is already owned
    // by this test and cannot alias an external directory.
    let first=writer.child("compiled-case-0")?;
    let verified=crate::knowledge_directory::validated_files(&crate::knowledge_handles::read(&first)?)?;
    let sentinel=writer.child("existing-unrelated")?;
    fs::create_dir(&sentinel)?;
    fs::write(sentinel.join("sentinel"),b"owned fixture must remain unchanged")?;
    let err=writer.write("existing-unrelated",&verified,|_|Ok(())).expect_err("Unrelated directory was unexpectedly replaced");
    ensure!(err.to_string()=="Fixture export destination already exists"&&
        fs::read(sentinel.join("sentinel"))?==b"owned fixture must remain unchanged"&&fs::read_dir(&sentinel)?.count()==1,
        "Protected directory was modified by the runner-only writer");
    ensure!(writer.write("child/../unrelated",&verified,|_|Ok(())).is_err(),
        "Fixture writer accepted more than one plain runner-owned directory name");
    println!("PASS no change to existing unrelated sentinel and traversal-like destination refused");

    let member=first.join("overview.md");
    let mut changed=fs::read(&member)?;
    ensure!(!changed.is_empty(),"Expected a nonempty saved overview");
    changed[0]=if changed[0]==b'#'{b'*'}else{b'#'};
    fs::write(&member,changed)?;
    let bits=crate::knowledge_handles::read(&first)?;
    let failure=crate::knowledge_directory::validated_files(&bits).err().context("Tampered bytes unexpectedly yielded trusted records")?;
    ensure!(failure.to_string()=="Knowledge file digest mismatch","Unexpected tampered data failure: {failure}");
    println!("PASS same-length tampered file refused by digest before any query");
    writer.assert_no_stage()?;
    Ok(())
}



fn missing(path:&Path)->bool{fs::symlink_metadata(path).is_err_and(|error|error.kind()==ErrorKind::NotFound)}

#[test]
fn end_to_end_knowledge_late_verification_failure_stays_unpublished()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let source=&data["compile_cases"][2];
    let (frozen,pack)=super::compile_knowledge_tests::compile(source,&data["rules"])?;
    super::compile_knowledge_tests::exact_frozen_plan(&frozen,source)?;
    ensure!(pack==source["expected_compiled"],"Unexpected package from the original-scoped modern carry input");
    let checked=super::validated(&super::bytes(&pack)?)?;
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let writer=ScratchPublisher::new(&area,"atomic-late-controls")?;
    let absent=writer.child("failed-verification")?;
    let mut saw_all=false;
    let refused=writer.write("failed-verification",&checked,|phase|{
        ensure!(missing(&absent),"The eventual name appeared before the final verification decision");
        if matches!(phase,Phase::Member(6)){saw_all=true;}
        if matches!(phase,Phase::BeforePublish){anyhow::bail!("Injected six-file final verification refusal");}
        Ok(())
    }).err().context("Injected final verification unexpectedly published")?;
    ensure!(saw_all&&refused.to_string()=="Injected six-file final verification refusal"&&missing(&absent),
        "A late refusal at the actual six-file boundary left a public name");
    writer.assert_no_stage()?;
    println!("PASS late failure after all six flushed and validated leaves no final destination or staging residue");

    let occupied=writer.child("occupied-after-staging")?;
    let mut placed=false;
    let refused=writer.write("occupied-after-staging",&checked,|phase|{
        if matches!(phase,Phase::BeforePublish){
            ensure!(missing(&occupied),"Collision fixture appeared before late competing claim");
            fs::create_dir(&occupied)?;
            fs::write(occupied.join("sentinel"),b"late competing publisher")?;
            placed=true;
        }
        Ok(())
    }).err().context("Late competitor's independent destination was replaced")?;
    ensure!(placed&&refused.downcast_ref::<std::io::Error>().is_some()
        && fs::read(occupied.join("sentinel"))?==b"late competing publisher"
        && fs::read_dir(&occupied)?.count()==1,
        "Late collision refusal did not preserve the competing writer's complete prior contents");
    writer.assert_no_stage()?;
    println!("PASS late competing name wins; no replacement, foreign sentinel unchanged, losing stage removed");

    let committed=writer.child("lost-receipt-after-commit")?;
    let refused=writer.write("lost-receipt-after-commit",&checked,|phase|{
        if matches!(phase,Phase::Committed){anyhow::bail!("Injected receipt lost after successful rename");}
        Ok(())
    }).err().context("Post-commit receipt loss did not reach the boundary")?;
    ensure!(refused.to_string()=="Publication committed; late receipt acknowledgment failed",
        "The caller was not told that the name was already committed");
    let disk=crate::knowledge_handles::read(&committed)?;
    let validated=crate::knowledge_directory::validated_files(&disk)?;
    ensure!(validated.validated_records()==&pack,"Receipt loss removed or changed the already committed package");
    let q=&source["end_to_end_queries"][0];
    ensure!(crate::knowledge_query::slice(&validated,&q["input"],&FOLD)?==q["result"],
        "Already committed checked package stopped matching the original query after receipt loss");
    ensure!(writer.write("lost-receipt-after-commit",&checked,|_|Ok(())).is_err()
        &&crate::knowledge_handles::read(&committed)?==disk,"Retry after lost receipt replaced committed output");
    writer.assert_no_stage()?;
    println!("PASS deliberately lost post-commit acknowledgment reports committed; exact checked readback/query persists and retry cannot overwrite");
    Ok(())
}
