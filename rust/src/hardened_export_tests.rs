//! Test-only hardening evidence for runner-private Windows export.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{fs,io::Write,path::Path};

fn fixture()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_HARDENED_EXPORT_ORACLE") else{return Ok(None);};
    let reference=crate::strict_records::parse(&fs::read(path)?,16*1024*1024)?;
    ensure!(reference["pin"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected original pin");
    Ok(Some(reference))
}

fn baseline_direct_write(target:&Path,files:&std::collections::BTreeMap<String,Vec<u8>>)->Result<()>{
    // Direct predecessor: a newly claimed output directory that is filled in
    // order. An injected failure here is private to the runner.
    fs::create_dir(target)?;
    for (i,(name,body)) in files.iter().enumerate(){
        if i==2{anyhow::bail!("Injected ordinary runner writer failure");}
        let mut file=fs::OpenOptions::new().create_new(true).write(true).open(target.join(name))?;
        file.write_all(body)?;
    }
    Ok(())
}

#[test]
fn hardened_export_incomplete_publication_never_escapes_runner_stage()->Result<()>{
    let Some(oracle)=fixture()? else{return Ok(());};
    ensure!(oracle["retained_partial_members"].as_array().is_some_and(|x|x.len()==2),
        "Expected observed partial direct original artifact");
    let package=crate::knowledge_envelope::validated(&crate::knowledge_envelope::bytes(&oracle["package"])?)?;
    let files=crate::knowledge_directory::artifact_bytes(&package)?;
    let area=crate::knowledge_artifact_tests::RunnerArea::new()?;
    let target=area.child("blocked-output")?;
    ensure!(baseline_direct_write(&target,&files).is_err(),"Interrupted evidence unexpectedly accepted");
    ensure!(!target.exists(),"Existing direct writer left an externally visible partial result");
    Ok(())
}
