// Test-only exact six-file artifact round-trip on trusted public fixtures.
use anyhow::{Context,Result,ensure};
use serde_json::Value;
use std::{collections::BTreeMap,fs};

type Files=BTreeMap<String,Vec<u8>>;
fn artifact_bytes(_package:&crate::knowledge_envelope::ValidatedPackage)->Result<Files>{
    anyhow::bail!("Native knowledge artifact serialization has not been implemented")
}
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
