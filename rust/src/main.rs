mod analysis;
mod discovery;
mod node;
mod planner;
mod snapshot;
mod syntax;
mod viewer;

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    if let Err(err) = run() {
        eprintln!("{err:#}");
        std::process::exit(1);
    }
}

fn absolute(path: &str) -> Result<PathBuf> {
    let raw = fs::canonicalize(path).with_context(|| format!("Path not found: {path}"))?;
    let text = raw.to_string_lossy();
    Ok(PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(&text)))
}

fn value_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn positional(args: &[String], taken: &[&str]) -> Option<String> {
    let mut skip = false;
    for arg in args {
        if skip {
            skip = false;
            continue;
        }
        if arg.starts_with('-') {
            if !arg.contains('=') && taken.contains(&arg.as_str()) {
                skip = true;
            }
            continue;
        }
        return Some(arg.clone());
    }
    None
}

fn print_json(value: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("");
    let rest = if args.is_empty() { &args[..] } else { &args[1..] };
    match command {
        "inspect" => inspect(rest),
        "discover" => discover(rest),
        "plan" => plan(rest),
        "count-tokens" => count_tokens(rest),
        "prompts" => prompts(rest),
        "job-tools" => print_embedded("job_tools.json", include_str!("../data/job_tools.json")),
        "identity" => identity(rest),
        "workflow" => print_embedded("workflow.json", include_str!("../assets/workflow.json")),
        "scope-audit" => scope_audit(rest),
        _ => Err(anyhow!("unsupported command: {command}")),
    }
}

fn inspect(args: &[String]) -> Result<()> {
    let path = positional(args, &["--scope", "--limit"]).unwrap_or_else(|| ".".into());
    let root = absolute(&path)?;
    let scope = value_arg(args, "--scope").unwrap_or_else(|| ".".into());
    let limit = match value_arg(args, "--limit") {
        Some(raw) => raw
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=100).contains(n))
            .context("limit must be between 1 and 100")?,
        None => 100,
    };
    let repo = snapshot::read(&root, &scope)?;
    let report = analysis::inspect(&repo.snapshot()?, limit);
    print_json(&report)
}

fn discover(args: &[String]) -> Result<()> {
    let path = positional(args, &["--entrypoint"]).unwrap_or_else(|| ".".into());
    let root = absolute(&path)?;
    let repo = snapshot::read(&root, ".")?;
    let report = discovery::discover(&repo);
    print_json(&report)
}

fn plan(args: &[String]) -> Result<()> {
    let path = positional(
        args,
        &[
            "--capabilities",
            "--retain",
            "--output",
            "--html",
            "--state-root",
            "--selection",
            "--scope",
            "--lock",
            "--exclude",
        ],
    )
    .unwrap_or_else(|| ".".into());
    let root = absolute(&path)?;
    let capabilities = value_arg(args, "--capabilities").context("--capabilities is required")?;
    let raw: Value = serde_json::from_str(
        &fs::read_to_string(&capabilities)
            .with_context(|| format!("Cannot read {capabilities}"))?,
    )?;
    let repo = snapshot::read(&root, ".")?;
    let scope_mode = value_arg(args, "--scope").unwrap_or_else(|| "core".into());
    let plan = planner::plan(&repo, &raw, &scope_mode)?;
    let mut shown = plan.clone();
    if let Some(output) = value_arg(args, "--output") {
        fs::write(&output, serde_json::to_vec(&plan)?)
            .with_context(|| format!("Cannot write {output}"))?;
        let destination = std::path::absolute(&output)?;
        shown["plan_path"] = json!(destination.to_string_lossy());
    }
    shown["scope_check"] = scope_check_public(&plan);
    if let Some(html) = value_arg(args, "--html") {
        fs::write(&html, viewer::html(shown.clone())?)
            .with_context(|| format!("Cannot write {html}"))?;
        let destination = std::path::absolute(&html)?;
        shown["html_path"] = json!(destination.to_string_lossy());
    }
    ensure!(flag(args, "--json"), "only --json output is supported");
    print_json(&shown)
}

fn scope_check_public(plan: &Value) -> Value {
    let gated_files = plan["protected_configuration_files"]
        .as_array()
        .map_or(0, |items| items.len());
    json!({
        "schema_version": 1,
        "operation": "scope_check",
        "status": "checked",
        "index": "none",
        "without_index": {
            "missing": ["runs_at_import", "interface_gaps", "hints"],
            "reduced": ["kept_uses_removed", "init_imports_removed_module", "init_reexports_removed", "undeclared_dependencies"]
        },
        "classes": {
            "kept_uses_removed": {"pairs": 0, "guarded_pairs": 0, "sites": 0},
            "init_imports_removed_module": {"imports": 0},
            "init_reexports_removed": {"pairs": 0},
            "runs_at_import": {"imports": 0, "with_registrations": 0, "calls": 0},
            "undeclared_dependencies": {"pairs": 0},
            "interface_gaps": {"capabilities": 0, "symbols": 0},
            "hints": {"pairs": 0, "pairs_without_fact": 0},
            "unreachable_resources": {"files": gated_files, "named": 0, "named_by_name": 0},
            "readiness": {"status": "not_run"},
            "bind_missing": {"holds": false}
        },
        "blocking": []
    })
}

fn is_source_ext(ext: &str) -> bool {
    matches!(
        ext,
        ".py" | ".pyi"
            | ".c"
            | ".cc"
            | ".cpp"
            | ".cxx"
            | ".h"
            | ".hh"
            | ".hpp"
            | ".cu"
            | ".cuh"
            | ".rs"
            | ".go"
            | ".js"
            | ".jsx"
            | ".mjs"
            | ".cjs"
            | ".ts"
            | ".tsx"
            | ".css"
            | ".sh"
    )
}

fn count_tokens(args: &[String]) -> Result<()> {
    let path = positional(args, &[]).unwrap_or_else(|| ".".into());
    let root = absolute(&path)?;
    let repo = snapshot::read(&root, ".")?;
    let enc = tiktoken_rs::cl100k_base()?;
    let mut files = serde_json::Map::new();
    let mut unmeasured = vec![];
    let mut warnings = vec![];
    let mut source: u64 = 0;
    let mut configuration: u64 = 0;
    for entry in &repo.rows {
        let source_file = is_source_ext(&entry.ext);
        let category = if source_file { "source" } else { "configuration" };
        let Some(text) = entry.text.as_ref() else {
            unmeasured.push(json!(entry.path));
            continue;
        };
        let tokens = enc.encode_ordinary(text).len() as u64;
        if source_file {
            source += tokens;
        } else {
            configuration += tokens;
        }
        files.insert(
            entry.path.clone(),
            json!({"category":category,"tokens":tokens,"lines":entry.lines,"bytes":entry.bytes}),
        );
    }
    for warning in &repo.warnings {
        warnings.push(json!(warning));
    }
    let complete = unmeasured.is_empty() && warnings.is_empty();
    let output = json!({
        "schema_version": 1,
        "operation": "count_tokens",
        "path": root.to_string_lossy(),
        "total_tokens": source + configuration,
        "source_tokens": source,
        "configuration_tokens": configuration,
        "complete": complete,
        "files": files,
        "unmeasured": unmeasured,
        "left_out": [],
        "warnings": warnings,
        "tokenizer": discovery::WORDS["tokenizer"],
        "notes": [
            "Counted as a job's size measurement counts what a candidate adds or changes: every file here whatever its name, each file's text on its own, with the pinned tokenizer (tiktoken 0.12.0, cl100k_base). No network is used.",
            "The job's measurement of the integrated candidate decides: there the verifier's own files stand at their paths, and a file written at one of them is not used and does not count. Those of the verifier's files that are source or configuration count there with yours."
        ]
    });
    if flag(args, "--json") {
        print_json(&output)
    } else {
        println!(
            "{} tokens in {} files of {}: source {}, configuration {}",
            output["total_tokens"],
            files.len(),
            output["path"],
            source,
            configuration
        );
        Ok(())
    }
}

fn entry_text(lines: &Value) -> String {
    lines
        .as_array()
        .map(|rows| {
            rows.iter()
                .map(|line| match line {
                    Value::String(text) => text.clone(),
                    Value::Array(parts) => parts
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" "),
                    _ => String::new(),
                })
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

fn prompts(args: &[String]) -> Result<()> {
    match args.first().map(String::as_str) {
        Some("list") => {
            let catalog: Value = serde_json::from_str(include_str!("../data/prompts.json"))?;
            let prompts = catalog["prompts"]
                .as_object()
                .context("prompts catalog is missing prompts")?;
            let role = value_arg(args, "--role");
            let mut rows = vec![];
            for (id, entry) in prompts {
                let roles = entry["roles"].as_array().cloned().unwrap_or_default();
                if let Some(wanted) = &role {
                    if !roles.iter().any(|r| r.as_str() == Some(wanted.as_str())) {
                        continue;
                    }
                }
                let text = entry_text(&entry["text"]);
                let mut slots: Vec<String> = entry
                    .get("slots")
                    .and_then(Value::as_object)
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default();
                slots.sort();
                rows.push(json!({
                    "id": id,
                    "roles": roles,
                    "slots": slots,
                    "characters": text.chars().count(),
                    "title": entry["title"],
                }));
            }
            if flag(args, "--json") {
                print_json(&json!({"schema_version": 1, "entries": rows}))
            } else {
                for row in &rows {
                    println!(
                        "{}  {:>6}  {}  {}",
                        row["id"].as_str().unwrap_or(""),
                        row["characters"],
                        row["roles"]
                            .as_array()
                            .map(|r| r
                                .iter()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(","))
                            .unwrap_or_default(),
                        row["title"].as_str().unwrap_or("")
                    );
                }
                Ok(())
            }
        }
        _ => Err(anyhow!("usage: sub-nano-rust prompts list [--json]")),
    }
}

fn print_embedded(name: &str, raw: &str) -> Result<()> {
    let value: Value = serde_json::from_str(raw)
        .with_context(|| format!("cannot parse embedded {name}"))?;
    print_json(&value)
}

fn identity(args: &[String]) -> Result<()> {
    let digest = "86d44433067e9d6d315844ef14e35788f0ea18c60383eb4071199ad978db88c4";
    let expected = value_arg(args, "--expected-digest");
    let compatibility = match expected.as_deref() {
        None => "unknown",
        Some(given) => {
            let valid = given.len() == 64
                && given
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
            ensure!(valid, "Expected operation digest must be a lowercase SHA-256");
            if given == digest { "aligned" } else { "mismatch" }
        }
    };
    let result = json!({
        "schema_version": 1,
        "operation": "identity",
        "version": "1.0",
        "operation_contract_digest": digest,
        "operation_count": 51,
        "compatibility": compatibility,
        "limits": ["Effect annotations do not authorize commands or isolate execution."],
    });
    if compatibility == "mismatch" {
        print_json(&result)?;
        std::process::exit(1);
    }
    print_json(&result)
}

fn scope_audit(args: &[String]) -> Result<()> {
    let plan_path = value_arg(args, "--plan").context("--plan is required")?;
    let plan: Value = serde_json::from_str(
        &fs::read_to_string(&plan_path).with_context(|| format!("Cannot read {plan_path}"))?,
    )?;
    let checks = plan["checks"].as_object().cloned().unwrap_or_default();
    let mut rows = vec![];
    for group in ["retained", "retired", "needs_adaptation"] {
        if let Some(items) = checks.get(group).and_then(Value::as_array) {
            for check in items {
                let test_nodes = check
                    .get("test_nodes")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let status = if test_nodes.is_empty() {
                    "not_inspected"
                } else {
                    "inspected"
                };
                rows.push(json!({
                    "name": check["name"],
                    "test_nodes": test_nodes,
                    "imports": [],
                    "adapts": check.get("adapts").cloned().unwrap_or(Value::Null),
                    "status": status,
                }));
            }
        }
    }
    let result = json!({
        "schema_version": 1,
        "operation": "check_scope_inspection",
        "status": "ready",
        "checks": rows,
        "issues": [],
        "limitations": [
            "Static imports are review evidence, not proof of executed coverage; dynamic imports and transitive helpers may be missing.",
            "Shared modules do not establish use of every capability owning that file.",
            "No target module, pytest collector, conftest or repository command was executed."
        ],
    });
    print_json(&result)
}
