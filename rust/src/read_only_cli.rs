// Port of the read-only command adapter in NVIDIA Nanolize's cli.py.
// Original: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{io::Write, path::{Path, PathBuf}};

const HELP: &str = "\
Usage: sub-nano-rust inspect [PATH] [--scope DIR] [--limit N] [--json]
       sub-nano-rust discover [PATH] [--entrypoint PYFILE]... [--json]

Read-only commands. They do not import or execute target code.";

pub fn run(command: &str, args: Vec<String>) -> i32 {
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    match write_result(command, &args, &mut stdout.lock(), &mut stderr.lock()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("sub-nano-rust {command}: {error:#}");
            2
        }
    }
}

fn write_result(command: &str, args: &[String], stdout: &mut impl Write, stderr: &mut impl Write) -> Result<i32> {
    let (path, scope, limit, raw, entrypoints) = match parse(command, args) {
        Ok(None) => {
            writeln!(stdout, "{HELP}")?;
            return Ok(0);
        }
        Ok(Some(parsed)) => parsed,
        Err(error) => {
            writeln!(stderr, "sub-nano-rust {command}: {error}")?;
            return Ok(2);
        }
    };
    let report = crate::engine::operate(Path::new("."), command, json!({
        "path": path, "scope": scope, "limit": limit, "entrypoints": entrypoints,
    }));
    let report = match report {
        Ok(value) => value,
        Err(error) => {
            // Preserve a machine-readable refusal; platform OS messages need
            // not be identical to Python's OSError wording.
            if raw {
                writeln!(stdout, "{}", json!({
                    "schema_version": 1, "error": "ValueError", "message": error.to_string(),
                }))?;
            } else {
                writeln!(stderr, "sub-nano-rust {command}: {error}")?;
            }
            return Ok(2);
        }
    };
    if raw || command == "discover" {
        serde_json::to_writer_pretty(&mut *stdout, &report)?;
        writeln!(stdout)?;
    } else {
        write_inspection(stdout, &report)?;
    }
    Ok(if report["complete"].as_bool().unwrap_or(false) { 0 } else { 2 })
}

type Args = (PathBuf, String, i64, bool, Vec<String>);

fn parse(command: &str, args: &[String]) -> Result<Option<Args>> {
    let mut positional = None;
    let mut scope = ".".to_owned();
    let mut limit = 20;
    let mut raw = false;
    let mut entrypoints = Vec::new();
    let mut literal = false;
    let mut args = args.iter();
    while let Some(option) = args.next() {
        if !literal {
            let (flag, inline) = option.split_once('=').map_or((option.as_str(), None), |(key, val)| (key, Some(val)));
            match flag {
                "--" if inline.is_none() => { literal = true; continue; }
                "-h" | "--help" if inline.is_none() => return Ok(None),
                "--json" if inline.is_none() => { raw = true; continue; }
                "--scope" if command == "inspect" => {
                    scope = inline.or_else(|| args.next().map(String::as_str)).context("--scope requires a directory")?.to_owned();
                    continue;
                }
                "--limit" if command == "inspect" => {
                    limit = inline.or_else(|| args.next().map(String::as_str)).context("--limit requires an integer")?.parse().context("--limit requires an integer")?;
                    continue;
                }
                "--entrypoint" if command == "discover" => {
                    entrypoints.push(inline.or_else(|| args.next().map(String::as_str)).context("--entrypoint requires an inventoried Python path")?.to_owned());
                    continue;
                }
                _ if option.starts_with('-') => bail!("Unrecognized argument: {option}"),
                _ => (),
            }
        }
        ensure!(positional.is_none(), "Expected at most one repository path");
        positional = Some(option);
    }
    let path = std::path::absolute(positional.map_or(".", String::as_str))?;
    Ok(Some((path, scope, limit, raw, entrypoints)))
}

fn write_inspection(out: &mut impl Write, report: &Value) -> Result<()> {
    fn s(v: &Value) -> &str { v.as_str().unwrap_or("") }
    writeln!(out, "nanolize inspection: {} (scope: {})", s(&report["root"]), s(&report["scope"]))?;
    writeln!(out, "{} source files; {} source lines; {} review candidates", report["metrics"]["source_files"], report["metrics"]["source_lines"], report["candidate_count"])?;
    for item in report["candidates"].as_array().into_iter().flatten() {
        let location = &item["locations"][0];
        let line = location.get("line").map_or_else(String::new, |value| format!(":{value}"));
        let reasons = item["reasons"].as_array().into_iter().flatten().map(s).collect::<Vec<_>>().join("; ");
        writeln!(out, "- {} at {}{line}: {reasons}", s(&item["kind"]), s(&location["path"]))?;
    }
    for (key, label) in [("warnings", "Warning"), ("limitations", "Limit")] {
        for msg in report[key].as_array().into_iter().flatten() {
            writeln!(out, "{label}: {}", s(msg))?;
        }
    }
    Ok(())
}
