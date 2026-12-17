// Test-only exact six-file artifact round-trip on trusted public fixtures.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{collections::BTreeMap,fs};

type Files=BTreeMap<String,Vec<u8>>;
use crate::knowledge_directory::artifact_bytes;
fn oracle()->Result<Option<Value>>{
    let Some(path)=std::env::var_os("SUB_NANO_ARTIFACT_ORACLE") else {return Ok(None);};
    let bytes=fs::read(path)?;
    let record=crate::strict_records::parse(&bytes,16*1024*1024)?;
    ensure!(record["upstream_commit"]=="749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected original pin");
    Ok(Some(record))
}
#[test]
fn knowledge_artifact_exact_files_of_public_rich_and_reduced_packages()->Result<()>{
    let Some(reference)=oracle()? else {eprintln!("Not a differential run: explicit oracle not present");return Ok(());};
    let rows=reference["cases"].as_array().context("Missing authentic package cases")?;
    ensure!(rows.len()==3,"Expected three actual pinned package shapes");
    for case in rows {
        let source=serde_json::to_vec(&case["package"])?;
        let package=crate::knowledge_envelope::validated(&source)?;
        let actual=artifact_bytes(&package).with_context(||format!("Could not serialize {}",case["case"]))?;
        let expected=case["file_utf8"].as_object().context("Expected full fixed-file receipt")?;
        ensure!(expected.len()==6&&actual.len()==6,"Expected exactly six files");
        for (name,raw) in expected {
            let bytes=&actual.get(name).context("Missing native artifact file")?;
            ensure!(bytes.as_slice()==raw.as_str().context("Invalid oracle")?.as_bytes(),
                "Exact file bytes differ: {} / {name}",case["case"]);
            let digest=if name=="index.json" { &case["index_sha256"] } else { &case["file_sha256"][name] };
            ensure!(crate::snapshot::sha(bytes)==digest.as_str().context("Invalid SHA oracle")?,
                "File digest differs: {} / {name}",case["case"]);
        }
        let roundtrip=crate::knowledge_directory::validated_files(&actual)?;
        ensure!(roundtrip.validated_records()==package.validated_records(),"Native serialized readback differs");
        ensure!(artifact_bytes(&roundtrip)?==actual,"Serializing the native readback changed bytes");
        println!("PASS {}: 6 exact pinned files and SHA-256, validated deterministic readback",case["case"]);
    }
    println!("PASS 18 exact files / original receipts");
    Ok(())
}


// Runner-owned, random, exclusive test area. This is not a general-purpose
// filesystem writer and deliberately cannot be called by either console or MCP.
#[cfg(windows)]
pub(crate) struct RunnerArea(std::path::PathBuf);
#[cfg(windows)]
impl RunnerArea {
    pub(crate) fn new()->Result<Self>{
        let path=std::env::temp_dir().join(format!("public-knowledge-writer-{:032x}",rand::random::<u128>()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
#[cfg(windows)]
impl Drop for RunnerArea {
    fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}
}

// Construct exact files inside the runner-owned test area, without replacement.
// The caller supplies an already checked package and a destination controlled by
// this test. No untrusted directory/symlink race guarantee is claimed here.
#[cfg(windows)]
fn write_new_fixture(path:&std::path::Path,payloads:&Files)->std::io::Result<()> {
    use std::io::Write;
    fs::create_dir(path)?;
    for (member,bytes) in payloads {
        let mut handle=fs::OpenOptions::new().write(true).create_new(true).open(path.join(member))?;
        handle.write_all(bytes)?;
    }
    Ok(())
}

#[test]
#[cfg(windows)]
fn knowledge_artifact_exclusive_write_only_in_runner_temp()->Result<()>{
    let Some(reference)=oracle()? else {eprintln!("Not an oracle run: reference data not present");return Ok(());};
    let test=RunnerArea::new()?;
    let rows=reference["cases"].as_array().context("Missing authentic package cases")?;
    let mut created=0;
    for case in rows {
        let source=serde_json::to_vec(&case["package"])?;
        let package=crate::knowledge_envelope::validated(&source)?;
        let files=artifact_bytes(&package)?;
        let dest=test.0.join(format!("fixed-candidate-{created}"));
        write_new_fixture(&dest,&files)?;
        let stored=crate::knowledge_handles::read(&dest)?;
        ensure!(stored==files,"Windows ordinary handles read different bytes");
        let verified=crate::knowledge_directory::validated_files(&stored)?;
        ensure!(verified.validated_records()==package.validated_records(),"Native writer receipt produced different validated records");
        let again=write_new_fixture(&dest,&files).expect_err("Existing package unexpectedly overwritten");
        ensure!(again.kind()==std::io::ErrorKind::AlreadyExists,"Expected exclusive destination refusal");
        ensure!(crate::knowledge_handles::read(&dest)?==stored,"Exclusive refusal touched an existing package");
        created+=1;
    }
    ensure!(created==3,"Expected all three genuine packages");
    let first=crate::knowledge_envelope::validated(&serde_json::to_vec(&rows[0]["package"])?)?;
    let files=artifact_bytes(&first)?;
    let hold=test.0.join("existing populated unrelated directory");
    fs::create_dir(&hold)?;
    fs::write(hold.join("unrelated-sentinel"),b"keep unchanged")?;
    let err=write_new_fixture(&hold,&files).expect_err("Unrelated populated destination unexpectedly overwritten");
    ensure!(err.kind()==std::io::ErrorKind::AlreadyExists && fs::read(hold.join("unrelated-sentinel"))?==b"keep unchanged"
        && fs::read_dir(&hold)?.count()==1,"Processed or modified a populated existing directory");
    let missing=test.0.join("no existing parent");
    ensure!(write_new_fixture(&missing.join("package"),&files).is_err() && !missing.exists(),
        "Writer created intermediate parents instead of refusing");
    println!("PASS 3 actual Windows round trips, 3 repeat-write refusals, no overwritten sentinel or created parent");
    Ok(())
}


#[cfg(windows)]
impl RunnerArea{
    pub(crate) fn child(&self,name:&str)->std::io::Result<std::path::PathBuf>{
        if name.is_empty()||name.len()>96||!name.bytes().all(|c|c.is_ascii_alphanumeric()||c==b'-'||c==b'_'){
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,"Expected one private runner fixture name"));
        }
        Ok(self.0.join(name))
    }
    pub(crate) fn write_checked_fixture(
        &self,name:&str,package:&crate::knowledge_envelope::ValidatedPackage,
    )->Result<std::path::PathBuf>{
        let target=self.child(name)?;
        let payloads=artifact_bytes(package)?;
        ensure!(payloads.keys().map(String::as_str).eq([
            "capabilities.json","contracts.jsonl","evidence.jsonl","index.json","overview.md","relations.jsonl"
        ]),"Unexpected name in the fixed runner-only artifact");
        write_new_fixture(&target,&payloads)?;
        Ok(target)
    }
}
