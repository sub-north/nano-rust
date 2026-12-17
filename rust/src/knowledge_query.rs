// Internal test-only knowledge retrieval parity. There is no CLI or MCP route.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{fs, path::PathBuf};

fn scoped_slice(_input: &[u8], _args: &Value, _fold: &Value) -> Result<Value> {
    anyhow::bail!("Native scoped knowledge retrieval has not been implemented")
}

fn fixture_paths() -> Result<Option<(PathBuf,PathBuf)>> {
    let oracle=std::env::var_os("SUB_NANO_KNOWLEDGE_ORACLE");
    let casefold=std::env::var_os("SUB_NANO_CASEFOLD_ORACLE");
    match (oracle,casefold) {
        (None,None)=>Ok(None),
        (Some(oracle),Some(casefold))=>Ok(Some((oracle.into(),casefold.into()))),
        _=>anyhow::bail!("Both pinned oracle paths are required")
    }
}

#[test]
fn private_query_matches_original_scoped_and_bounded_outputs() -> Result<()> {
    let Some((oracle,fold))=fixture_paths()? else {
        eprintln!("Not an oracle run: no explicitly provided comparison data");
        return Ok(());
    };
    let oracle = crate::strict_records::parse(&fs::read(oracle)?, 16*1024*1024)?;
    let fold = crate::strict_records::parse(&fs::read(fold)?, 2*1024*1024)?;
    ensure!(oracle["upstream_commit"] == "749b983b059d8ccc957b9e717709bb68a011b1b7","Unexpected upstream pin");
    ensure!(fold["unicode"]=="15.0.0" && fold["mapping"].as_object().is_some_and(|v|v.len()==1530),
        "Missing pinned case fold data");
    let mut comparisons=0;
    for group in ["queries", "rich_queries"] {
        for row in oracle[group].as_array().context("Missing actual oracle comparisons")? {
            let expected=&row["expected"];
            let package=[&oracle["package"],&oracle["rich_packages"]["full"],&oracle["rich_packages"]["reduced"]]
                .into_iter().find(|v|v["package_sha256"]==expected["package_sha256"])
                .context("Missing genuine oracle package")?;
            let label=row["case"].as_str().unwrap_or("public example query");
            let answer=scoped_slice(&serde_json::to_vec(package)?, &row["arguments"], &fold)
                .with_context(||format!("Native query failed: {label}"))?;
            ensure!(answer==*expected,"Mismatched structured query output: {label}");
            ensure!(serde_json::to_vec(&answer)?.len()<=256*1024,"Query output exceeded the byte ceiling");
            println!("PASS exact query: {label}");
            comparisons+=1;
        }
    }
    ensure!(comparisons==7,"Expected all seven actual pinned comparisons");
    for row in oracle["expected_refusals"].as_array().context("Missing oracle failure cases")? {
        ensure!(scoped_slice(&serde_json::to_vec(&row["package"])?,&serde_json::json!({}),&fold).is_err(),
            "Native query returned records for a rejected package: {}", row["name"]);
    }
    println!("PASS 7 exact structured responses and 6 malformed package refusals");
    Ok(())
}
