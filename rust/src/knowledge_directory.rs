// Port of NVIDIA Nanolize knowledge.py's fixed-file package container checks.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Internal byte-map stage only. Reading live paths requires a separate
// platform-specific ordinary-handle, symlink and hardlink verification gate.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::LazyLock};

pub(crate) const MAX_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const FILES: [&str; 5] = [
    "overview.md", "capabilities.json", "contracts.jsonl", "relations.jsonl", "evidence.jsonl",
];
const RECORDS: [&str; 4] = ["capabilities", "contracts", "relations", "evidence"];

static RULES: LazyLock<Value> = LazyLock::new(|| serde_json::from_str(
    include_str!("../../verification/fixtures/nvidia-knowledge-directory-rules.json")
).expect("pinned upstream directory rules"));

pub(crate) fn verify_policy(package: &Value, graph: bool) -> Result<()> {
    let field=if graph { "rewrite_policy_graph" } else { "rewrite_policy_standard" };
    ensure!(package["rewrite_policy"]==RULES[field],"Knowledge rewrite policy is missing or altered");
    ensure!(package["limitations"]==RULES["limitations"],"Knowledge package limitations are missing or altered");
    Ok(())
}

fn rule(name: &str) -> &str { RULES[name].as_str().expect("pinned template field") }

fn substitute(template: &str, values: &[(&str,&str)]) -> Result<String> {
    let mut output=String::with_capacity(template.len());
    let mut rest=template;
    while let Some((before,after))=rest.split_once('$') {
        output.push_str(before);
        if let Some(tail)=after.strip_prefix('$') {
            output.push('$');
            rest=tail;
        } else if let Some(slot)=after.strip_prefix('{') {
            let (key,tail)=slot.split_once('}').context("Invalid pinned template slot")?;
            let value=values.iter().find(|(name,_)|name==&key)
                .with_context(||format!("Unknown pinned template slot {key}"))?;
            // Append literally: a value can name another slot without expanding it.
            output.push_str(value.1);
            rest=tail;
        } else {
            bail!("Invalid pinned template delimiter");
        }
    }
    output.push_str(rest);
    Ok(output)
}

fn overview(package: &Value) -> Result<String> {
    let caps=package["capabilities"].as_array().context("Invalid package capabilities")?;
    let blocks=package["blocking_issues"].as_array().context("Invalid package blocking issues")?;
    let graph=caps.iter().any(|cap|cap.get("surface").is_some());
    let instruction=rule(if graph { "instructions_graph" } else { "instructions_standard" });
    let authored=format!("\n{}\n",substitute(rule("authoring_template"),&[("instructions",instruction)])?);
    let limitations=RULES["limitations"].as_array().unwrap().iter()
        .map(|item|format!("- {}",item.as_str().unwrap())).collect::<Vec<_>>().join("\n");
    substitute(rule("overview_template"),&[
        ("overview", package["overview"].as_str().context("Invalid package overview")?),
        ("capability_count",&caps.len().to_string()),
        ("package_sha256",package["package_sha256"].as_str().context("Invalid package digest")?),
        ("blocking_count",&blocks.len().to_string()),
        ("limitations",&limitations),
        ("authoring_policy",&authored),
    ])
}

#[cfg(test)]
pub(crate) fn verify_files(files: &BTreeMap<String,Vec<u8>>) -> Result<()> {
    validated_files(files).map(|_|())
}

pub(crate) fn validated_files(files: &BTreeMap<String,Vec<u8>>) -> Result<crate::knowledge_envelope::ValidatedPackage> {
    ensure!(files.len()==FILES.len()+1 && files.contains_key("index.json") &&
        FILES.iter().all(|name|files.contains_key(*name)),"Knowledge directory has missing or unexpected files");
    let total=files.values().try_fold(0usize, |count, file|count.checked_add(file.len()))
        .context("Knowledge package exceeds the size limit")?;
    ensure!(total<=MAX_BYTES,"Knowledge package exceeds the size limit");
    let index=crate::strict_records::parse(&files["index.json"],MAX_BYTES)?;
    let index=crate::knowledge_envelope::fields(&index,
        &["schema_version","operation","package","files","counts"], &[], "knowledge index")?;
    let metadata=index["files"].as_object().context("Invalid knowledge index")?;
    ensure!(index["schema_version"].as_u64()==Some(1) && index["operation"]=="agent_knowledge_index" &&
        metadata.len()==FILES.len() && FILES.iter().all(|name|metadata.contains_key(*name)),
        "Invalid knowledge index");
    for name in FILES {
        let bytes=&files[name];
        ensure!(metadata[name]==json!({"bytes":bytes.len(),"sha256":crate::core_assets::sha(bytes)}),
            "Knowledge file digest mismatch");
    }
    let mut package=index["package"].as_object().cloned().context("Knowledge index package must be an object")?;
    ensure!(RECORDS.iter().all(|field|!package.contains_key(*field)),"Knowledge index duplicates record payloads");
    package.insert("capabilities".into(),crate::strict_records::parse(&files["capabilities.json"],MAX_BYTES)?);
    for field in ["contracts","relations","evidence"] {
        let mut values=Vec::new();
        for line in files[&format!("{field}.jsonl")].split(|b|matches!(*b,b'\r'|b'\n')) {
            if !line.iter().all(|b|b.is_ascii_whitespace()) {
                values.push(crate::strict_records::parse(line,MAX_BYTES)?);
            }
        }
        package.insert(field.into(),Value::Array(values));
    }
    let mut counts=serde_json::Map::new();
    for field in RECORDS {
        let count=package[field].as_array().context("Knowledge record counts mismatch")?.len();
        counts.insert(field.into(),json!(count));
    }
    ensure!(index["counts"]==Value::Object(counts),"Knowledge record counts mismatch");
    let package=Value::Object(package);
    let validated=crate::knowledge_envelope::validated(&serde_json::to_vec(&package)?)?;
    ensure!(files["overview.md"]==overview(&package)?.as_bytes(),"Knowledge overview differs from its package");
    Ok(validated)
}

#[cfg(test)]
pub(crate) fn plain_package_controls_for_compile()->(Value,Value){
    (RULES["limitations"].clone(),RULES["rewrite_policy_standard"].clone())
}

/// Render an accepted package as exactly the pinned artifact format, without
/// selecting an output location or making any filesystem change.
#[cfg(test)]
pub(crate) fn artifact_bytes(checked:&crate::knowledge_envelope::ValidatedPackage) -> Result<BTreeMap<String,Vec<u8>>> {
    fn json_line(value:&Value) -> Result<Vec<u8>> {
        let mut bytes=crate::knowledge_envelope::bytes(value)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
    let package=checked.validated_records();
    let mut payloads=BTreeMap::new();
    payloads.insert("overview.md".into(),overview(package)?.into_bytes());
    payloads.insert("capabilities.json".into(),json_line(&package["capabilities"])?);
    for field in ["contracts","relations","evidence"] {
        let mut body=Vec::new();
        for item in package[field].as_array().context("Missing validated records")? {
            body.extend(json_line(item)?);
        }
        payloads.insert(format!("{field}.jsonl"),body);
    }
    let digests=payloads.iter().map(|(name,data)|
        (name.clone(),json!({"sha256":crate::core_assets::sha(data),"bytes":data.len()})))
        .collect::<serde_json::Map<_,_>>();
    let meta=package.as_object().context("Missing validated package")?.iter()
        .filter(|(key,_)|!RECORDS.contains(&key.as_str()))
        .map(|(key,value)|(key.clone(),value.clone())).collect::<serde_json::Map<_,_>>();
    let counts=RECORDS.into_iter().map(|key|
        Ok((key.to_owned(),json!(package[key].as_array().context("Missing validated count")?.len()))))
        .collect::<Result<serde_json::Map<_,_>>>()?;
    let index=json!({"schema_version":1,"operation":"agent_knowledge_index",
        "package":meta,"files":digests,"counts":counts});
    payloads.insert("index.json".into(),json_line(&index)?);
    ensure!(payloads.values().map(Vec::len).sum::<usize>()<=MAX_BYTES,"Knowledge directory exceeds the size limit");
    Ok(payloads)
}
