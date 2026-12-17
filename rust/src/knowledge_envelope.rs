// Bounded package-envelope stage ported from NVIDIA Nanolize knowledge.py.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Internal only: this does not yet validate disclosure/implementation text,
// every relationship or rewrite policy, or directory package transport.
// No knowledge query may consume values from this stage.

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

const MAX_PACKAGE: usize = 16 * 1024 * 1024;
const FIELDS: &[&str] = &[
    "schema_version", "operation", "overview", "behavior_verified", "bindings", "scope",
    "source_budget", "capabilities", "contracts", "relations", "evidence", "blocking_issues",
    "limitations", "package_sha256", "rewrite_policy", "requirement_evidence",
];
const DIMENSIONS: [(&str, &[&str]); 6] = [
    ("typed_interfaces", &["type_annotations"]),
    ("input_validation", &["inputs", "preconditions", "errors"]),
    ("automatic_behavior", &["automatic_behavior"]),
    ("diagnostics", &["diagnostics"]),
    ("performance", &["performance"]),
    ("legacy_compatibility", &["legacy_inputs", "callers"]),
];
const DETAIL_FIELDS: &[&str] = &[
    "inputs", "outputs", "defaults", "preconditions", "postconditions", "errors",
    "state_changes", "compatibility", "type_annotations", "callers", "automatic_behavior",
    "diagnostics", "performance", "legacy_inputs",
];
const STATUS: &[&str] = &["extracted", "observed", "reviewed", "inferred", "unknown"];
const KINDS: &[&str] = &[
    "interface", "data", "behavior", "compatibility", "invariant", "example", "acceptance", "unknown",
];

pub(crate) fn fields<'a>(
    value: &'a Value, required: &[&str], optional: &[&str], label: &str,
) -> Result<&'a Map<String, Value>> {
    let object = value.as_object().with_context(|| format!("Invalid {label} fields"))?;
    ensure!(
        required.iter().all(|name| object.contains_key(*name))
        && object.keys().all(|key| required.contains(&key.as_str()) || optional.contains(&key.as_str())),
        "Invalid {label} fields"
    );
    Ok(object)
}

fn array<'a>(value: &'a Value, limit: usize, label: &str) -> Result<&'a [Value]> {
    let list = value.as_array().with_context(|| format!("Invalid bounded {label}"))?;
    ensure!(list.len() <= limit, "Invalid bounded {label}");
    Ok(list)
}

fn text<'a>(value: &'a Value, limit: usize, label: &str) -> Result<&'a str> {
    let text = value.as_str().with_context(|| format!("Invalid bounded {label}"))?;
    ensure!(
        text.chars().count() <= limit && text.chars().all(|c| c >= ' ' || c == '\n' || c == '\t'),
        "Invalid bounded {label}"
    );
    crate::knowledge_privacy::check_text(text, label)?;
    Ok(text)
}

fn identifier(value: &Value) -> Result<&str> {
    let id = value.as_str().context("Invalid knowledge identifier")?;
    ensure!(
        (1..=100).contains(&id.len())
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b)),
        "Invalid knowledge identifier"
    );
    Ok(id)
}

fn refs<'a>(value: &'a Value, known: &BTreeSet<&str>, label: &str) -> Result<BTreeSet<&'a str>> {
    let mut result = BTreeSet::new();
    for item in array(value, 500, label)? {
        let id = item.as_str().with_context(|| format!("Unknown or duplicate {label}"))?;
        ensure!(known.contains(id) && result.insert(id), "Unknown or duplicate {label}");
    }
    Ok(result)
}

fn hash(value: &Value, from: usize, to: usize) -> bool {
    value.as_str().is_some_and(|word| {
        (from..=to).contains(&word.len())
            && word.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(values) => Value::Object(
            values.iter().map(|(k,v)| (k.clone(), sorted(v))).collect::<BTreeMap<_,_>>().into_iter().collect()
        ),
        Value::Array(values) => Value::Array(values.iter().map(sorted).collect()),
        scalar => scalar.clone(),
    }
}

// This canonical representation agrees with the exercised upstream package.
// Unmatched representations (e.g. some floating-point exponents) fail closed;
// do not infer full Python canonical JSON or query parity from this envelope.
pub(crate) fn bytes(value: &Value) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&sorted(value))?)
}

fn verify_budget(value: &Value) -> Result<()> {
    fields(value, &["metric", "baseline_tokens", "target_tokens", "target_percent", "tokenizer", "estimate_only"],
        &["policy"], "rewrite token budget")?;
    ensure!(value["metric"]=="tokens" && value["estimate_only"]==true &&
        value.get("policy").is_none_or(|policy| policy=="advisory"), "Invalid rewrite size budget");
    ensure!(value["tokenizer"]==crate::core_assets::WORDS["tokenizer"], "Rewrite token budget uses a different tokenizer");
    let baseline = value["baseline_tokens"].as_u64().context("Invalid rewrite token budget count")?;
    let target = value["target_tokens"].as_u64().context("Invalid rewrite token budget count")?;
    let percentage = value["target_percent"].as_f64().context("Invalid rewrite token budget target")?;
    ensure!(percentage.is_finite() && 0.0<percentage && percentage<=100.0 &&
        (baseline as f64 * percentage / 100.0).floor() as u64 == target, "Invalid rewrite token budget target");
    Ok(())
}

fn derived_evidence(known: &BTreeSet<&str>, contracts: &[Value]) -> Value {
    let mut result = Map::new();
    for id in known {
        let mut dimensions = Map::new();
        for (dimension, relevant_fields) in DIMENSIONS {
            let records: Vec<_> = contracts.iter().filter(|contract| {
                let owners = contract["capabilities"].as_array().unwrap();
                (owners.is_empty() || owners.iter().any(|item| item.as_str() == Some(*id))) &&
                    relevant_fields.iter().any(|field| contract["details"][*field].as_array().is_some_and(|v| !v.is_empty()))
            }).collect();
            let mut record_ids = BTreeSet::new();
            let mut evidence_ids = BTreeSet::new();
            for record in records {
                record_ids.insert(record["id"].as_str().unwrap());
                if matches!(record["status"].as_str(), Some("extracted"|"observed"|"reviewed")) {
                    evidence_ids.extend(record["evidence_ids"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()));
                }
            }
            dimensions.insert(dimension.to_owned(),json!({
                "status":if evidence_ids.is_empty() {"unknown"} else {"evidence_available"},
                "contract_ids":record_ids, "evidence_ids":evidence_ids,
                "verified":false, "complete_specification_established":false
            }));
        }
        result.insert((*id).to_owned(), Value::Object(dimensions));
    }
    Value::Object(result)
}

/// Only a completed envelope check can construct an owned package.
pub(crate) struct ValidatedPackage(Value);

impl ValidatedPackage {
    pub(crate) fn validated_records(&self) -> &Value { &self.0 }
}

/// Validate envelope integrity and verified structural rules without exposing any record text.
pub(crate) fn verify(input: &[u8]) -> Result<()> {
    validated(input).map(|_| ())
}

pub(crate) fn validated(input: &[u8]) -> Result<ValidatedPackage> {
    let package = crate::strict_records::parse(input, MAX_PACKAGE)?;
    let envelope = fields(&package, FIELDS, &[], "agent knowledge package")?;
    ensure!(package["schema_version"].as_u64()==Some(1) && package["operation"]=="agent_knowledge_package"
        && package["behavior_verified"]==false, "Invalid agent knowledge package");
    let mut body=envelope.clone();
    body.remove("package_sha256");
    let canonical = bytes(&Value::Object(body))?;
    ensure!(canonical.len() <= MAX_PACKAGE, "Knowledge exceeds the size limit");
    ensure!(
        package["package_sha256"].as_str()==Some(crate::core_assets::sha(&canonical).as_str()),
        "Agent knowledge package digest mismatch"
    );

    let binding = fields(&package["bindings"],
        &["manifest_sha256","capabilities_sha256","source_binding"],&[],"package bindings")?;
    for key in ["manifest_sha256","capabilities_sha256"] {
        ensure!(hash(&binding[key],64,64),"Invalid package binding digest");
    }
    let source=binding["source_binding"].as_object().context("Invalid source binding fields")?;
    if !source.is_empty() {
        fields(&binding["source_binding"], &["graph_sha256","content_sha256","git_head"], &[],"source binding")?;
        ensure!(hash(&source["graph_sha256"],64,64) && hash(&source["content_sha256"],64,64)
            && hash(&source["git_head"],40,64), "Invalid knowledge source digest");
    }

    let capabilities=array(&package["capabilities"],500,"package capabilities")?;
    let mut ids=BTreeSet::new();
    ensure!(!capabilities.is_empty(),"Invalid package capability identifiers");
    for item in capabilities {
        fields(item, &["id","label","description","parent","depends_on"], &["surface"], "package capability")?;
        ensure!(ids.insert(identifier(&item["id"])?),"Invalid package capability identifiers");
        text(&item["label"],8000,"capability label")?;
        text(&item["description"],8000,"capability description")?;
        ensure!(item.get("surface").is_none_or(|value| value=="external"||value=="internal"),
            "Invalid package capability surface");
    }
    let graph=capabilities.iter().any(|item| item.get("surface").is_some());
    for item in capabilities {
        ensure!(item["parent"].is_null() || item["parent"].as_str().is_some_and(|id| ids.contains(id)),
            "Package references an excluded parent");
        refs(&item["depends_on"],&ids,"package dependencies")?;
        ensure!(item.get("surface").is_some()==graph,
            "Package capabilities must all state their surface, or none");
    }
    let scope=fields(&package["scope"],&["kept","removed_count","mode","scope_policy"],&[],"package scope")?;
    ensure!(refs(&scope["kept"],&ids,"scope")?==ids &&
        scope["removed_count"].as_u64().is_some_and(|x| x<=500) &&
        scope["mode"]=="rewrite" && scope["scope_policy"]=="explicit", "Invalid package scope");
    verify_budget(&package["source_budget"])?;

    let mut evidence_ids=BTreeSet::new();
    for evidence in array(&package["evidence"],50_000,"evidence")? {
        fields(evidence,&["id","kind","description"],&[],"evidence")?;
        let id=identifier(&evidence["id"])?;
        ensure!(id.strip_prefix("e-").is_some_and(|suffix|
            suffix.len()==24 && suffix.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
            "Agent evidence identifiers must be opaque");
        ensure!(evidence_ids.insert(id) && matches!(evidence["kind"].as_str(),
            Some("graph"|"review"|"observation"|"documentation")), "Duplicate evidence or invalid evidence kind");
        let description = text(&evidence["description"],8000,"evidence description")?;
        crate::knowledge_privacy::check_evidence_description(description)?;
    }
    let contracts=array(&package["contracts"],10_000,"contracts")?;
    let mut contract_ids=BTreeSet::new();
    let mut globals=0;
    let mut global_bytes=0;
    for contract in contracts {
        fields(contract,&["id","capabilities","kind","statement","status","evidence_ids"],&["details"],"contract")?;
        let id=identifier(&contract["id"])?;
        ensure!(contract_ids.insert(id),"Duplicate contract identifier");
        let kind=contract["kind"].as_str().context("Invalid contract kind")?;
        let status=contract["status"].as_str().context("Invalid contract status")?;
        ensure!(KINDS.contains(&kind) && STATUS.contains(&status),"Invalid contract kind or status");
        ensure!(kind!="unknown" || status=="unknown","Unknown contracts must have unknown status");
        let refs_for_contract=refs(&contract["capabilities"],&ids,"contract capabilities")?;
        ensure!(!text(&contract["statement"],8000,"contract statement")?.trim().is_empty(),
            "Contract statement cannot be empty");
        if let Some(details)=contract.get("details") {
            for values in fields(details,&[],DETAIL_FIELDS,"contract details")?.values() {
                for item in array(values,32,"contract details")? { text(item,2000,"contract detail")?; }
            }
        }
        let eids=refs(&contract["evidence_ids"],&evidence_ids,"contract evidence")?;
        ensure!( !matches!(status,"observed"|"extracted") || !eids.is_empty(),
            "Observed/extracted contracts need provenance evidence");
        let size=if contract.get("details").is_some() {
            bytes(contract)?.len()
        } else {
            let mut normalized=contract.clone();
            normalized["details"]=json!({});
            bytes(&normalized)?.len()
        };
        ensure!(size<=16_384,"Contract exceeds the per-record context budget");
        if refs_for_contract.is_empty() { globals+=1; global_bytes+=size; }
    }
    ensure!(globals<=128 && global_bytes<=65_536,"Global requirements exceed the always-included context budget");
    ensure!(package["requirement_evidence"]==derived_evidence(&ids,contracts),
        "Knowledge requirement evidence is missing or altered");
    let mut relation_ids=BTreeSet::new();
    for relation in array(&package["relations"],50_000,"relations")? {
        fields(relation,&["id","source","target","kind","status","evidence_ids"],&[],"relation")?;
        ensure!(relation_ids.insert(identifier(&relation["id"])?),"Duplicate relation identifier");
        let source=relation["source"].as_str().context("Unknown or identical relation endpoints")?;
        let target=relation["target"].as_str().context("Unknown or identical relation endpoints")?;
        ensure!(source!=target && ids.contains(source) && ids.contains(target),"Unknown or identical relation endpoints");
        let status=relation["status"].as_str().context("Invalid relation status")?;
        let kind=relation["kind"].as_str().context("Invalid relation kind")?;
        ensure!(STATUS.contains(&status) && ["required","related","hierarchy","tested_by"].contains(&kind),
            "Invalid relation kind or status");
        ensure!(kind!="required" || status=="reviewed","Required knowledge relationships need explicit review");
        refs(&relation["evidence_ids"],&evidence_ids,"relation evidence")?;
    }
    for issue in array(&package["blocking_issues"],60_000,"blocking issues")? {
        fields(issue,&["code","record_id","capabilities","excluded_count"],&[],"blocking issue")?;
        ensure!(matches!(issue["code"].as_str(),Some("mixed_scope_contract"|"excluded_required_relationship")),
            "Invalid knowledge blocking issue");
        identifier(&issue["record_id"])?;
        refs(&issue["capabilities"],&ids,"blocked capabilities")?;
        ensure!(issue["excluded_count"].as_u64().is_some_and(|n|(1..=500).contains(&n)),
            "Invalid excluded capability count");
    }
    text(&package["overview"],8000,"overview")?;
    crate::knowledge_directory::verify_policy(&package,graph)?;
    Ok(ValidatedPackage(package))
}


#[cfg(test)]
#[test]
fn native_knowledge_text_matches_upstream_disclosure_decisions() {
    let data: serde_json::Value = serde_json::from_str(include_str!(
        "../../verification/fixtures/nvidia-knowledge-privacy-reference.json"
    )).unwrap();
    let mut mismatches=Vec::new();
    for row in data["texts"].as_array().unwrap() {
        if text(&row["text"], 8000, "knowledge text").is_err() != !row["error"].is_null() {
            mismatches.push(row["name"].as_str().unwrap());
        }
    }
    assert!(mismatches.is_empty(), "Text guard accepted cases the pinned upstream refuses: {mismatches:?}");
}

#[cfg(all(test, windows))]
#[path = "build_knowledge_tests.rs"]
mod build_knowledge_tests;

#[cfg(all(test, windows))]
#[path = "compile_knowledge_tests.rs"]
mod compile_knowledge_tests;

#[cfg(all(test,windows))]
#[path = "end_to_end_knowledge_tests.rs"]
mod end_to_end_knowledge_tests;

#[cfg(all(windows, test, feature="oracle-export-probe"))]
#[path = "export_probe.rs"]
pub(crate) mod export_probe;
