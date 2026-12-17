use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::fs;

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
        let dest=area.write_checked_fixture(&name,&valid)?;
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
        let rejected=area.write_checked_fixture(&name,&valid).expect_err("Owned existing package was overwritten");
        ensure!(rejected.downcast_ref::<std::io::Error>().is_some_and(|e|e.kind()==std::io::ErrorKind::AlreadyExists),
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
        println!("PASS fresh native scoped compile → isolated 6-file write → checked readback → 5 exact queries / 3 exact refusals: {}",row["case"]);
    }
    ensure!((compared_files,positives,refused,overwrite_refused)==(24,20,12,4),"Incomplete end-to-end coverage");
    println!("PASS 24 exact original disk hashes, 20 exact query outputs, 12 exact query refusals and 4 no-overwrite controls");

    // Reusing this fixture after parity is deliberate; it is already owned
    // by this test and cannot alias an external directory.
    let first=area.child("compiled-case-0")?;
    let verified=crate::knowledge_directory::validated_files(&crate::knowledge_handles::read(&first)?)?;
    let sentinel=area.child("existing-unrelated")?;
    fs::create_dir(&sentinel)?;
    fs::write(sentinel.join("sentinel"),b"owned fixture must remain unchanged")?;
    let err=area.write_checked_fixture("existing-unrelated",&verified).expect_err("Unrelated directory was unexpectedly replaced");
    ensure!(err.downcast_ref::<std::io::Error>().is_some_and(|err|err.kind()==std::io::ErrorKind::AlreadyExists)&&
        fs::read(sentinel.join("sentinel"))?==b"owned fixture must remain unchanged"&&fs::read_dir(&sentinel)?.count()==1,
        "Protected directory was modified by the runner-only writer");
    ensure!(area.write_checked_fixture("child/../unrelated",&verified).is_err(),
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
    Ok(())
}


#[test]
fn end_to_end_knowledge_late_verification_failure_stays_unpublished()->Result<()>{
    let Some(data)=oracle()? else{return Ok(());};
    let source=&data["compile_cases"][2];
    let (_fresh,pack)=super::compile_knowledge_tests::compile(source,&data["rules"])?;
    let checked=super::validated(&super::bytes(&pack)?)?;
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let plot=area.child("failed-verification")?;
    let before_trial=||->Result<()>{
        // A fail-closed last inventory decision after staging, before commit.
        anyhow::bail!("Injected six-file final verification refusal")
    };
    // Current complete path fills the final directory before the verification.
    // This control makes that ordering observable, with the same scoped input.
    let direct=area.write_checked_fixture("failed-verification",&checked)?;
    ensure!(direct==plot,"The fixture requires the same controlled eventual name");
    let refused=before_trial().expect_err("Injected late verification unexpectedly approved");
    ensure!(refused.to_string()=="Injected six-file final verification refusal","Incorrect test fault");
    ensure!(!plot.exists(),"Previous source-to-query writer had already exposed the final directory when late verification refused");
    Ok(())
}
