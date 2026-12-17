// Contract tests derived from NVIDIA Nanolize's knowledge.py at the pinned upstream revision.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};
use std::collections::BTreeMap;

const CASE: &[u8] = include_bytes!("../../verification/fixtures/nvidia-public-knowledge-package.json");
const MAX_PACKAGE: usize = 16 * 1024 * 1024;

fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(object.iter().map(|(k,v)| (k.clone(), sorted(v)))
            .collect::<BTreeMap<_,_>>().into_iter().collect()),
        Value::Array(array) => Value::Array(array.iter().map(sorted).collect()),
        scalar => scalar.clone(),
    }
}

fn package() -> Value {
    crate::strict_records::parse(CASE, MAX_PACKAGE).unwrap()
}

fn redigest(package: &mut Value) {
    let _ = package.as_object_mut().unwrap().remove("package_sha256");
    let body = serde_json::to_vec(&sorted(package)).unwrap();
    package["package_sha256"] = json!(crate::snapshot::sha(&body));
}

// Baseline shows that strict syntactic parsing alone is not package validation.
fn validate(bytes: &[u8]) -> anyhow::Result<()> {
    crate::strict_records::parse(bytes, MAX_PACKAGE)?;
    Ok(())
}

fn refused(mut package: Value, rehash: bool, message: &str) {
    if rehash { redigest(&mut package); }
    let body = serde_json::to_vec(&sorted(&package)).unwrap();
    let error = validate(&body).expect_err("Parser accepted a package the pinned upstream rejects");
    assert!(error.to_string().contains(message), "{error:#}");
}

#[test]
fn accepts_actual_upstream_package() {
    validate(CASE).unwrap();
}

#[test]
fn refuses_wrong_outer_digest() {
    let mut p = package();
    p["package_sha256"] = json!("0".repeat(64));
    refused(p,false,"Agent knowledge package digest mismatch");
}

#[test]
fn refuses_rehashed_claim_of_verified_behavior() {
    let mut p = package();
    p["behavior_verified"]=json!(true);
    refused(p,true,"Invalid agent knowledge package");
}

#[test]
fn refuses_rehashed_unknown_field() {
    let mut p = package();
    p["unexpected_field"]=json!(true);
    refused(p,true,"Invalid agent knowledge package fields");
}

#[test]
fn refuses_rehashed_binding_tamper() {
    let mut p = package();
    p["bindings"]["manifest_sha256"]=json!("not-a-sha");
    refused(p,true,"Invalid package binding digest");
}

#[test]
fn refuses_rehashed_scope_tamper() {
    let mut p = package();
    p["scope"]["kept"]=json!([]);
    refused(p,true,"Invalid package scope");
}

#[test]
fn refuses_rehashed_requirement_evidence_tamper() {
    let mut p = package();
    p["requirement_evidence"]=json!({});
    refused(p,true,"Knowledge requirement evidence is missing or altered");
}
