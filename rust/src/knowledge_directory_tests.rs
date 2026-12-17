// Tests derived from NVIDIA Nanolize's fixed knowledge package directory contract.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value,json};
use std::collections::BTreeMap;

const FIXTURE: &str = include_str!("../../verification/fixtures/nvidia-public-knowledge-directory.json");

fn original_files() -> BTreeMap<String,Vec<u8>> {
    let value: BTreeMap<String,String> = serde_json::from_str(FIXTURE).unwrap();
    value.into_iter().map(|(name, body)|(name, body.into_bytes())).collect()
}

// Explicit baseline: validating just the index syntax is not directory integrity.
fn check_files(files: &BTreeMap<String,Vec<u8>>) -> anyhow::Result<()> {
    crate::strict_records::parse(&files["index.json"],16*1024*1024)?;
    Ok(())
}

#[test]
fn accepts_real_nvidia_directory_bytes() {
    check_files(&original_files()).unwrap();
}

#[test]
fn refuses_extra_directory_member() {
    let mut files=original_files();
    files.insert("extra.md".to_owned(),Vec::new());
    assert!(check_files(&files).unwrap_err().to_string().contains("missing or unexpected files"));
}

#[test]
fn refuses_file_content_changed_after_index() {
    let mut files=original_files();
    files.insert("contracts.jsonl".to_owned(),b"{}\n".to_vec());
    assert!(check_files(&files).unwrap_err().to_string().contains("file digest mismatch"));
}

#[test]
fn refuses_forged_overview_even_with_recomputed_receipt() {
    let mut files=original_files();
    let forged=b"Fake overview with recomputed file receipt.\n".to_vec();
    let mut index:Value=serde_json::from_slice(&files["index.json"]).unwrap();
    index["files"]["overview.md"]=json!({"sha256":crate::snapshot::sha(&forged),"bytes":forged.len()});
    files.insert("overview.md".to_owned(),forged);
    files.insert("index.json".to_owned(),serde_json::to_vec(&index).unwrap());
    assert!(check_files(&files).unwrap_err().to_string().contains("overview differs from its package"));
}

fn sorted(v:&Value) -> Value {
    match v {
        Value::Object(o)=>Value::Object(o.iter().map(|(k,v)|(k.clone(),sorted(v))).collect::<BTreeMap<_,_>>().into_iter().collect()),
        Value::Array(a)=>Value::Array(a.iter().map(sorted).collect()),
        value=>value.clone(),
    }
}

fn forged_policy(change: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut package:Value=serde_json::from_str(include_str!("../../verification/fixtures/nvidia-public-knowledge-package.json")).unwrap();
    change(&mut package);
    package.as_object_mut().unwrap().remove("package_sha256");
    package["package_sha256"]=json!(crate::snapshot::sha(&serde_json::to_vec(&sorted(&package)).unwrap()));
    serde_json::to_vec(&sorted(&package)).unwrap()
}

#[test]
fn refuses_rehashed_rewrite_policy_tampering() {
    let body=forged_policy(|p|p["rewrite_policy"]["version"]=json!("untrusted"));
    assert!(crate::knowledge_envelope::verify(&body).unwrap_err().to_string().contains("rewrite policy is missing or altered"));
}

#[test]
fn refuses_rehashed_limitations_tampering() {
    let body=forged_policy(|p|p["limitations"]=json!([]));
    assert!(crate::knowledge_envelope::verify(&body).unwrap_err().to_string().contains("limitations are missing or altered"));
}
