// Port of NVIDIA Nanolize's canonical operation-identity algorithm.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const NATIVE_CONTRACT_REVISION: u32 = 1;
const VERSION: &str = env!("CARGO_PKG_VERSION");
const SCOPE: &str = "native-read-only-json";

#[derive(Clone, Copy)]
pub enum ReadOnlyOperation {
    Discover,
    Identity,
    Inspect,
}

impl ReadOnlyOperation {
    const ALL: [Self; 3] = [Self::Discover, Self::Identity, Self::Inspect];

    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|operation| operation.action() == name)
    }

    pub const fn action(self) -> &'static str {
        match self {
            Self::Discover => "discover",
            Self::Identity => "identity",
            Self::Inspect => "inspect",
        }
    }

    fn contract(self) -> Value {
        let (properties, required, effect, description) = match self {
            Self::Discover => (
                json!({
                    "path": {"type":"string"},
                    "entrypoints": {"type":"array","items":{"type":"string"}}
                }),
                json!(["path"]),
                "read_target",
                "Collect static source evidence, without importing or executing target code.",
            ),
            Self::Identity => (
                json!({
                    "expected_digest":{"type":"string","pattern":"^[a-f0-9]{64}$"},
                    "include_catalog":{"type":"boolean","default":false}
                }),
                json!([]),
                "read_contract",
                "Describe the actual local read-only JSON contract.",
            ),
            Self::Inspect => (
                json!({
                    "path": {"type":"string"},
                    "scope": {"type":"string","default":"."},
                    "limit": {"type":"integer","minimum":1,"maximum":100,"default":100}
                }),
                json!(["path"]),
                "read_target",
                "Inspect an existing local repository and return bounded static findings.",
            ),
        };
        json!({
            "name": self.action(),
            "description": description,
            "input_schema": {"type":"object","properties":properties,"required":required},
            "output_schema": {"type":"object"},
            "policy": {"effects":[effect]},
            "annotations": {"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}
        })
    }
}

// serde_json's preserve_order feature deliberately keeps insertion order.
// Sort recursively before serializing, as NVIDIA's records.canonical does.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let pairs = object.iter().map(|(key, val)| (key.clone(), sorted(val)));
            Value::Object(pairs.collect::<BTreeMap<_,_>>().into_iter().collect())
        }
        Value::Array(array) => Value::Array(array.iter().map(sorted).collect()),
        scalar => scalar.clone(),
    }
}

pub fn report(data: &Value) -> Result<Value> {
    let expected = data.get("expected_digest").filter(|value| !value.is_null()).map(|value| {
        let digest = value.as_str().context("Expected operation digest must be a lowercase SHA-256")?;
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "Expected operation digest must be a lowercase SHA-256"
        );
        Ok::<_,anyhow::Error>(digest)
    }).transpose()?;
    let include = data.get("include_catalog").map_or(Some(false), Value::as_bool)
        .context("include_catalog must be a boolean")?;
    let catalog = ReadOnlyOperation::ALL.into_iter().map(ReadOnlyOperation::contract).collect::<Vec<_>>();
    let contract = json!({
        "schema_version":1,
        "contract_revision":NATIVE_CONTRACT_REVISION,
        "package_version":VERSION,
        "operations":&catalog
    });
    let digest = crate::snapshot::sha(&serde_json::to_vec(&sorted(&contract))?);
    let mut response = json!({
        "schema_version":1,
        "operation":"identity",
        "version":VERSION,
        "contract_revision":NATIVE_CONTRACT_REVISION,
        "catalog_scope":SCOPE,
        "operation_contract_digest":digest,
        "operation_count":catalog.len(),
        "compatibility":match expected {
            None => "unknown",
            Some(check) if check == digest => "aligned",
            Some(_) => "mismatch"
        },
        "limits":[
            "Effect annotations do not authorize commands or isolate execution.",
            "This native read-only JSON subset is not the upstream MCP catalog."
        ]
    });
    if include {
        response["catalog"] = json!(catalog);
    }
    Ok(response)
}

pub fn run_cli(args: impl IntoIterator<Item=String>) -> Result<()> {
    let mut args = args.into_iter();
    let mut request = json!({});
    while let Some(arg) = args.next() {
        if let Some(digest) = arg.strip_prefix("--expected-digest=") {
            request["expected_digest"] = json!(digest);
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                println!("Usage: sub-nano-rust identity [--expected-digest SHA256] [--include-catalog]");
                return Ok(());
            }
            "--expected-digest" => {
                request["expected_digest"] = json!(args.next().context("--expected-digest requires a SHA-256")?);
            }
            "--include-catalog" => request["include_catalog"] = json!(true),
            "--json" => (),
            other => bail!("Unrecognized argument: {other}"),
        }
    }
    println!("{}", serde_json::to_string_pretty(&report(&request)?)?);
    Ok(())
}
