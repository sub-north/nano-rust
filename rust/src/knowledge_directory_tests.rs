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

fn check_files(files: &BTreeMap<String,Vec<u8>>) -> anyhow::Result<()> {
    crate::knowledge_directory::verify_files(files)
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

#[test]
fn composed_directory_refuses_rehashed_disclosure_violation() {
    let mut files=original_files();
    let package=forged_policy(|p|p["overview"]=json!("Traceback (most recent call last): fake call"));
    let package:Value=serde_json::from_slice(&package).unwrap();
    let mut index:Value=serde_json::from_slice(&files["index.json"]).unwrap();
    for key in ["overview","package_sha256"] {
        index["package"][key]=package[key].clone();
    }
    files.insert("index.json".to_owned(),serde_json::to_vec(&index).unwrap());
    let problem=check_files(&files).unwrap_err();
    assert!(problem.to_string().contains("overview contains implementation-like content"),"{problem:#}");
}

#[test]
fn rehashed_evidence_descriptions_match_actual_upstream_packages() {
    let oracle:Value=serde_json::from_str(include_str!("../../verification/fixtures/nvidia-knowledge-evidence-privacy-oracle.json")).unwrap();
    let mut mismatches=Vec::new();
    for row in oracle["cases"].as_array().unwrap() {
        let body=forged_policy(|p|p["evidence"][0]["description"]=row["description"].clone());
        let outcome=crate::knowledge_envelope::verify(&body);
        let expected=row["accept"].as_bool().unwrap();
        if outcome.is_ok()!=expected || (!expected && outcome.as_ref().err().unwrap().to_string()!=row["upstream_error"].as_str().unwrap()) {
            mismatches.push(format!("{}: {outcome:?}",row["name"]));
        }
    }
    assert!(mismatches.is_empty(),"{}",mismatches.join("\n"));
}

#[test]
fn rehashed_contract_grammar_matches_actual_upstream_packages() {
    let oracle:Value=serde_json::from_str(include_str!("../../verification/fixtures/nvidia-knowledge-contract-grammar-oracle.json")).unwrap();
    for row in oracle["cases"].as_array().unwrap() {
        let body=forged_policy(|p| {
            let contract=p["contracts"].as_array_mut().unwrap().iter_mut()
                .find(|c|c["id"]==row["contract_id"]).unwrap();
            for (key,value) in row["change"].as_object().unwrap() {
                if value.is_null() {
                    contract.as_object_mut().unwrap().remove(key);
                } else {
                    contract[key]=value.clone();
                }
            }
        });
        let outcome=crate::knowledge_envelope::verify(&body);
        let exact=outcome.as_ref().err().map(|error|error.to_string());
        assert_eq!(exact.as_deref(),row["expected_error"].as_str(),"{}",row["name"]);
    }
}
