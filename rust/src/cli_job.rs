//! Native CLI wiring for the job runtime (`job-init`, `job-state`, `job-step`, `job-run`,
//! `job-journal`, `job-artifact`).
//!
//! These commands mirror the original Nanolize job concepts with the native Rust
//! `job_runtime` core: a job directory holding `config.json`, `state.json`,
//! `operations.jsonl`, `artifacts/`, `worktree/`, and `original-worktree/`.
//!
//! Commands (all print one JSON object to stdout; `--json` is accepted on every command and is
//! the default output mode):
//! - `job-init <job-dir> [--job-id ID] [--name NAME] [--root DIR] [--base-commit SHA]
//!   [--branch NAME] [--strategy NAME] [--max-attempts N] [--json]` — create the native job
//!   store (config, state, worktree directories) and record the first journal session. Without
//!   `--job-id`, an id is derived from the job directory name (other characters become `-`);
//!   the branch defaults to `codex/nanolize-<job-id>` and the root to the current directory.
//!   Re-initializing an existing job directory is refused.
//! - `job-state <job-dir> [--json]` — print config, state, workspace paths/branches, directory
//!   status, and terminal flag.
//! - `job-step <job-dir> [--json]` — advance one deterministic `JobRunner::step` and print the
//!   step report, updated state, and `blocker` (`null` when the step advanced).
//! - `job-run <job-dir> --steps N [--json]` — run between 1 and 1000 bounded steps, stopping at
//!   the first non-advancing step, and print the reports, updated state, and blocker.
//! - `job-journal <job-dir> [--json]` — print leniently read journal records and operations.
//! - `job-artifact <job-dir> --put <kind> --file <path> | --get <artifact-id> [--sha256 DIGEST]
//!   [--json]` — put a JSON artifact through `JobStore::put_artifact` (SHA-256 recorded in the
//!   journal) or get it back through `JobStore::read_artifact`. `--get` verifies against the
//!   reference recorded in the journal, or against `--sha256` when supplied. Artifact puts and
//!   gets are appended to the operation journal.
//!
//! Limits: the job runner is the deterministic skeleton from `job_runtime`; it does not spawn a
//! coding agent or execute checks, and step/run transitions are persisted to `state.json` but not
//! journaled. No Python process is invoked.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use sub_nano_rust::job_runtime::{
    ArtifactRef, JobConfig, JobRunner, JobStore, JobWorkspaces, OperationRecord, OperationStatus,
    REQUESTS_DIR, branch_for_job,
};

const MAX_STEPS: usize = 1000;

const USAGE_JOB_INIT: &str = "sub-nano-rust job-init <job-dir> [--job-id ID] [--name NAME] [--root DIR] [--base-commit SHA] [--branch NAME] [--strategy NAME] [--max-attempts N] [--json]";
const USAGE_JOB_STATE: &str = "sub-nano-rust job-state <job-dir> [--json]";
const USAGE_JOB_STEP: &str = "sub-nano-rust job-step <job-dir> [--json]";
const USAGE_JOB_RUN: &str = "sub-nano-rust job-run <job-dir> --steps N [--json]";
const USAGE_JOB_JOURNAL: &str = "sub-nano-rust job-journal <job-dir> [--json]";
const USAGE_JOB_ARTIFACT: &str = "sub-nano-rust job-artifact <job-dir> --put <kind> --file <path> | --get <artifact-id> [--sha256 <digest>] [--json]";

struct ParsedArgs {
    positionals: Vec<String>,
    values: BTreeMap<String, String>,
}

impl ParsedArgs {
    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }
}

fn parse_args(
    command: &str,
    usage: &str,
    args: &[String],
    value_flags: &[&str],
    bool_flags: &[&str],
) -> Result<ParsedArgs> {
    let mut positionals = Vec::new();
    let mut values = BTreeMap::new();
    let mut index = 0usize;
    while index < args.len() {
        let arg = &args[index];
        if let Some(body) = arg.strip_prefix("--") {
            let (name, inline) = match body.split_once('=') {
                Some((flag, value)) => (format!("--{flag}"), Some(value.to_owned())),
                None => (arg.clone(), None),
            };
            if bool_flags.contains(&name.as_str()) {
                ensure!(
                    inline.is_none(),
                    "{name} does not take a value\nusage: {usage}"
                );
                index += 1;
                continue;
            }
            if value_flags.contains(&name.as_str()) {
                let value = match inline {
                    Some(value) => value,
                    None => {
                        index += 1;
                        args.get(index)
                            .cloned()
                            .with_context(|| format!("{name} requires a value\nusage: {usage}"))?
                    }
                };
                ensure!(
                    !values.contains_key(&name),
                    "duplicate option {name}\nusage: {usage}"
                );
                values.insert(name, value);
                index += 1;
                continue;
            }
            bail!("unknown option for {command}: {arg}\nusage: {usage}");
        }
        if arg.starts_with('-') && arg != "-" {
            bail!("unknown option for {command}: {arg}\nusage: {usage}");
        }
        positionals.push(arg.clone());
        index += 1;
    }
    Ok(ParsedArgs {
        positionals,
        values,
    })
}

fn single_job_dir_arg(parsed: &ParsedArgs, usage: &str) -> Result<String> {
    match parsed.positionals.as_slice() {
        [only] => Ok(only.clone()),
        [] => bail!("missing <job-dir>\nusage: {usage}"),
        _ => bail!(
            "unexpected extra argument: {}\nusage: {usage}",
            parsed.positionals[1]
        ),
    }
}

fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(&text))
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn resolve_job_dir(path: &str) -> Result<PathBuf> {
    ensure!(
        !path.trim().is_empty(),
        "job directory path must not be empty"
    );
    let raw = fs::canonicalize(path).with_context(|| format!("Job directory not found: {path}"))?;
    let clean = strip_verbatim(raw);
    ensure!(clean.is_dir(), "Job path is not a directory: {path}");
    Ok(clean)
}

fn resolve_init_job_dir(path: &str) -> Result<PathBuf> {
    ensure!(
        !path.trim().is_empty(),
        "job directory path must not be empty"
    );
    let raw = PathBuf::from(path);
    if raw.exists() {
        let clean = strip_verbatim(
            fs::canonicalize(&raw)
                .with_context(|| format!("Cannot resolve job directory: {path}"))?,
        );
        ensure!(
            clean.is_dir(),
            "Job path exists and is not a directory: {path}"
        );
        Ok(clean)
    } else {
        let absolute = std::path::absolute(&raw)
            .with_context(|| format!("Cannot resolve job directory: {path}"))?;
        Ok(strip_verbatim(absolute))
    }
}

fn resolve_root(path: Option<&str>) -> Result<PathBuf> {
    match path {
        Some(path) => {
            ensure!(!path.trim().is_empty(), "--root must not be empty");
            let raw = PathBuf::from(path);
            if raw.exists() {
                let clean = strip_verbatim(
                    fs::canonicalize(&raw).with_context(|| format!("Cannot resolve root: {path}"))?,
                );
                ensure!(clean.is_dir(), "--root is not a directory: {path}");
                Ok(clean)
            } else {
                Ok(strip_verbatim(
                    std::path::absolute(&raw)
                        .with_context(|| format!("Cannot resolve root: {path}"))?,
                ))
            }
        }
        None => {
            let cwd = std::env::current_dir().context("cannot read current directory")?;
            Ok(strip_verbatim(cwd))
        }
    }
}

fn derive_job_id(job_dir: &Path) -> String {
    let raw = job_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mapped: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = mapped.trim_matches('-');
    let id: String = trimmed.chars().take(64).collect();
    if id.is_empty() {
        "job".to_owned()
    } else {
        id
    }
}

fn parse_max_attempts(raw: Option<&str>) -> Result<Option<u32>> {
    match raw {
        None => Ok(None),
        Some(text) => {
            let value = text
                .parse::<u32>()
                .with_context(|| format!("invalid --max-attempts value: {text}"))?;
            ensure!(
                (1..=10_000).contains(&value),
                "--max-attempts must be between 1 and 10000"
            );
            Ok(Some(value))
        }
    }
}

fn validate_sha256(digest: &str) -> Result<()> {
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "--sha256 must be a lowercase 64-character hex digest"
    );
    Ok(())
}

fn kind_from_artifact_id(id: &str) -> String {
    match id.rsplit_once('-') {
        Some((kind, suffix))
            if !kind.is_empty()
                && !suffix.is_empty()
                && suffix.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            kind.to_owned()
        }
        _ => "artifact".to_owned(),
    }
}

fn job_paths(store: &JobStore, workspaces: &JobWorkspaces) -> Value {
    json!({
        "config": path_string(&store.config_path()),
        "state": path_string(&store.state_path()),
        "journal": path_string(&store.journal_path()),
        "artifacts": path_string(&store.artifacts_dir()),
        "requests": path_string(&store.dir().join(REQUESTS_DIR)),
        "candidate_worktree": path_string(&workspaces.candidate_worktree()),
        "original_worktree": path_string(&workspaces.original_worktree()),
    })
}

fn ensure_initialized(store: &JobStore, job_dir: &Path) -> Result<()> {
    ensure!(
        store.config_path().exists(),
        "not an initialized job directory (run job-init first): {}",
        job_dir.display()
    );
    Ok(())
}

fn print_json(value: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn job_init_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args(
        "job-init",
        USAGE_JOB_INIT,
        args,
        &[
            "--job-id",
            "--name",
            "--root",
            "--base-commit",
            "--branch",
            "--strategy",
            "--max-attempts",
        ],
        &["--json"],
    )?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_INIT)?;
    let job_dir = resolve_init_job_dir(&job_dir_arg)?;
    let job_id = match parsed.value("--job-id") {
        Some(id) => {
            ensure!(!id.trim().is_empty(), "--job-id must not be empty");
            id.to_owned()
        }
        None => derive_job_id(&job_dir),
    };
    let root = resolve_root(parsed.value("--root"))?;
    let branch = match parsed.value("--branch") {
        Some(branch) => {
            ensure!(!branch.trim().is_empty(), "--branch must not be empty");
            branch.to_owned()
        }
        None => branch_for_job(&job_id)?,
    };
    let base_commit = parsed
        .value("--base-commit")
        .unwrap_or("")
        .trim()
        .to_owned();
    let strategy = match parsed.value("--strategy") {
        Some(strategy) => {
            let trimmed = strategy.trim();
            ensure!(!trimmed.is_empty(), "--strategy must not be empty");
            trimmed.to_owned()
        }
        None => "fixed".to_owned(),
    };
    let max_attempts = parse_max_attempts(parsed.value("--max-attempts"))?.unwrap_or(1);
    let name = match parsed.value("--name") {
        Some(name) => {
            let trimmed = name.trim();
            ensure!(!trimmed.is_empty(), "--name must not be empty");
            Some(trimmed.to_owned())
        }
        None => None,
    };

    let store = JobStore::new(&job_dir);
    ensure!(
        !store.state_path().exists() && !store.config_path().exists(),
        "job is already initialized: {}",
        job_dir.display()
    );
    let mut config = JobConfig::new(job_id, &root, &job_dir, branch, base_commit);
    config.strategy = strategy;
    config.max_attempts = max_attempts;
    if let Some(name) = &name {
        config.extra.insert("name".to_owned(), json!(name));
    }
    config.validate()?;
    let runner = JobRunner::initialize(store.clone(), &config)?;
    let workspaces = runner.workspaces()?;
    workspaces.create_directories()?;
    let workspace_status = workspaces.status()?;
    let session = store.journal().begin_session("job-init")?;
    let paths = job_paths(&store, &workspaces);
    let state = runner.state().clone();
    Ok(json!({
        "schema_version": 1,
        "operation": "job_init",
        "status": "initialized",
        "job_dir": path_string(&job_dir),
        "name": name,
        "config": config,
        "state": state,
        "workspaces": workspaces,
        "workspace_status": workspace_status,
        "paths": paths,
        "session": session,
    }))
}

fn job_state_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args("job-state", USAGE_JOB_STATE, args, &[], &["--json"])?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_STATE)?;
    let job_dir = resolve_job_dir(&job_dir_arg)?;
    let store = JobStore::new(&job_dir);
    let config = store
        .read_config()
        .with_context(|| format!("not an initialized job directory: {}", job_dir.display()))?;
    let state = store
        .read_state()
        .with_context(|| format!("job state is missing or unreadable: {}", job_dir.display()))?;
    let workspaces = JobWorkspaces::from_config(&config)?;
    let workspace_status = workspaces.status()?;
    let terminal = state.is_terminal();
    let paths = job_paths(&store, &workspaces);
    Ok(json!({
        "schema_version": 1,
        "operation": "job_state",
        "job_dir": path_string(&job_dir),
        "config": config,
        "state": state,
        "workspaces": workspaces,
        "workspace_status": workspace_status,
        "paths": paths,
        "terminal": terminal,
    }))
}

fn job_step_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args("job-step", USAGE_JOB_STEP, args, &[], &["--json"])?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_STEP)?;
    let job_dir = resolve_job_dir(&job_dir_arg)?;
    let store = JobStore::new(&job_dir);
    let mut runner = JobRunner::load(store)?;
    let report = runner.step()?;
    let advanced = report.advanced;
    let blocker = if advanced {
        Value::Null
    } else {
        json!({"action": report.action, "reason": report.message.clone()})
    };
    let state = runner.state().clone();
    let terminal = state.is_terminal();
    Ok(json!({
        "schema_version": 1,
        "operation": "job_step",
        "job_dir": path_string(&job_dir),
        "report": report,
        "state": state,
        "advanced": advanced,
        "blocker": blocker,
        "terminal": terminal,
    }))
}

fn job_run_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args(
        "job-run",
        USAGE_JOB_RUN,
        args,
        &["--steps"],
        &["--json"],
    )?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_RUN)?;
    let raw_steps = parsed
        .value("--steps")
        .with_context(|| format!("--steps is required\nusage: {USAGE_JOB_RUN}"))?;
    let steps = raw_steps
        .parse::<usize>()
        .with_context(|| format!("invalid --steps value: {raw_steps}"))?;
    ensure!(
        (1..=MAX_STEPS).contains(&steps),
        "--steps must be between 1 and {MAX_STEPS}"
    );
    let job_dir = resolve_job_dir(&job_dir_arg)?;
    let store = JobStore::new(&job_dir);
    let mut runner = JobRunner::load(store)?;
    let reports = runner.run_steps(steps)?;
    let advanced_count = reports.iter().filter(|report| report.advanced).count();
    let blocker = match reports.last() {
        Some(report) if !report.advanced => {
            json!({"action": report.action, "reason": report.message.clone()})
        }
        _ => Value::Null,
    };
    let steps_executed = reports.len();
    let state = runner.state().clone();
    let terminal = state.is_terminal();
    Ok(json!({
        "schema_version": 1,
        "operation": "job_run",
        "job_dir": path_string(&job_dir),
        "requested_steps": steps,
        "steps_executed": steps_executed,
        "advanced_count": advanced_count,
        "reports": reports,
        "state": state,
        "blocker": blocker,
        "terminal": terminal,
    }))
}

fn job_journal_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args("job-journal", USAGE_JOB_JOURNAL, args, &[], &["--json"])?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_JOURNAL)?;
    let job_dir = resolve_job_dir(&job_dir_arg)?;
    let store = JobStore::new(&job_dir);
    ensure_initialized(&store, &job_dir)?;
    let journal = store.journal();
    let records = journal.read()?;
    let operations: Vec<OperationRecord> = records
        .iter()
        .filter_map(|record| record.as_operation().cloned())
        .collect();
    let record_count = records.len();
    let operation_count = operations.len();
    Ok(json!({
        "schema_version": 1,
        "operation": "job_journal",
        "job_dir": path_string(&job_dir),
        "journal_path": path_string(&store.journal_path()),
        "record_count": record_count,
        "operation_count": operation_count,
        "records": records,
        "operations": operations,
    }))
}

fn job_artifact_value(args: &[String]) -> Result<Value> {
    let parsed = parse_args(
        "job-artifact",
        USAGE_JOB_ARTIFACT,
        args,
        &["--put", "--get", "--file", "--sha256"],
        &["--json"],
    )?;
    let job_dir_arg = single_job_dir_arg(&parsed, USAGE_JOB_ARTIFACT)?;
    let put_kind = parsed.value("--put");
    let get_id = parsed.value("--get");
    ensure!(
        put_kind.is_some() || get_id.is_some(),
        "job-artifact requires --put <kind> or --get <artifact-id>\nusage: {USAGE_JOB_ARTIFACT}"
    );
    ensure!(
        !(put_kind.is_some() && get_id.is_some()),
        "use either --put <kind> or --get <artifact-id>, not both\nusage: {USAGE_JOB_ARTIFACT}"
    );
    if let Some(kind) = put_kind {
        ensure!(
            parsed.value("--sha256").is_none(),
            "--sha256 is only valid with --get"
        );
        let kind = kind.trim();
        ensure!(!kind.is_empty(), "--put kind must not be empty");
        let file = parsed
            .value("--file")
            .context("--file <path> is required with --put")?;
        ensure!(!file.trim().is_empty(), "--file must not be empty");
        let job_dir = resolve_job_dir(&job_dir_arg)?;
        let store = JobStore::new(&job_dir);
        ensure_initialized(&store, &job_dir)?;
        let text = fs::read_to_string(file)
            .with_context(|| format!("Cannot read artifact input {file}"))?;
        let value: Value = serde_json::from_str(&text)
            .with_context(|| format!("Artifact input must be JSON: {file}"))?;
        let reference = store.put_artifact(kind, &value)?;
        let artifact_path = store.artifact_path(&reference)?;
        let mut operation = OperationRecord::new(
            "job_artifact_put",
            "cli",
            json!({"kind": kind, "file": file}),
        );
        operation.status = OperationStatus::Ok;
        operation.artifacts.push(reference.clone());
        operation.result = Some(serde_json::to_value(&reference)?);
        let appended = store.journal().append_operation(operation)?;
        return Ok(json!({
            "schema_version": 1,
            "operation": "job_artifact",
            "action": "put",
            "job_dir": path_string(&job_dir),
            "artifact": reference,
            "path": path_string(&artifact_path),
            "journal_operation_id": appended.id,
        }));
    }

    let id = get_id.unwrap_or_default().to_owned();
    ensure!(!id.trim().is_empty(), "--get artifact id must not be empty");
    ensure!(
        parsed.value("--file").is_none(),
        "--file is only valid with --put"
    );
    let provided_sha = parsed.value("--sha256").map(|sha| sha.trim().to_owned());
    if let Some(sha) = &provided_sha {
        validate_sha256(sha)?;
    }
    let job_dir = resolve_job_dir(&job_dir_arg)?;
    let store = JobStore::new(&job_dir);
    ensure_initialized(&store, &job_dir)?;
    let journal = store.journal();
    let operations = journal.operations()?;
    let recorded = operations
        .iter()
        .rev()
        .flat_map(|operation| operation.artifacts.iter())
        .find(|reference| reference.id == id)
        .cloned();
    let reference = match (provided_sha, recorded) {
        (Some(sha), Some(recorded)) => ArtifactRef { sha256: sha, ..recorded },
        (Some(sha), None) => ArtifactRef {
            id: id.clone(),
            kind: kind_from_artifact_id(&id),
            sha256: sha,
        },
        (None, Some(recorded)) => recorded,
        (None, None) => bail!(
            "artifact {id} has no recorded reference in the job journal; pass --sha256 <digest> to verify an unrecorded artifact"
        ),
    };
    let content = store.read_artifact(&reference)?;
    let mut operation =
        OperationRecord::new("job_artifact_get", "cli", json!({"artifact_id": id}));
    operation.status = OperationStatus::Ok;
    operation.artifacts.push(reference.clone());
    operation.result = Some(json!({"artifact": reference.clone(), "sha256_verified": true}));
    let appended = journal.append_operation(operation)?;
    Ok(json!({
        "schema_version": 1,
        "operation": "job_artifact",
        "action": "get",
        "job_dir": path_string(&job_dir),
        "artifact": reference,
        "sha256_verified": true,
        "journal_operation_id": appended.id,
        "content": content,
    }))
}

pub fn job_init(args: &[String]) -> Result<()> {
    print_json(&job_init_value(args)?)
}

pub fn job_state(args: &[String]) -> Result<()> {
    print_json(&job_state_value(args)?)
}

pub fn job_step(args: &[String]) -> Result<()> {
    print_json(&job_step_value(args)?)
}

pub fn job_run(args: &[String]) -> Result<()> {
    print_json(&job_run_value(args)?)
}

pub fn job_journal(args: &[String]) -> Result<()> {
    print_json(&job_journal_value(args)?)
}

pub fn job_artifact(args: &[String]) -> Result<()> {
    print_json(&job_artifact_value(args)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let counter = TEMP_COUNTER.fetch_add(1, Ordering::SeqCst);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "subnano-cli-job-{label}-{}-{nanos}-{counter}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn init_state_artifact_journal_step_flow() {
        let temp = TempDir::new("flow");
        let job_dir = temp.path.join("job-demo");
        let job_dir_text = path_string(&job_dir);

        let initialized = job_init_value(&strings(&[&job_dir_text, "--name", "Demo Job"]))
            .expect("job-init");
        assert_eq!(initialized["operation"], json!("job_init"));
        assert_eq!(initialized["status"], json!("initialized"));
        assert_eq!(initialized["name"], json!("Demo Job"));
        assert_eq!(initialized["config"]["job_id"], json!("job-demo"));
        assert_eq!(initialized["config"]["branch"], json!("codex/nanolize-job-demo"));
        assert_eq!(initialized["config"]["extra"]["name"], json!("Demo Job"));
        assert_eq!(initialized["config"]["strategy"], json!("fixed"));
        assert_eq!(initialized["config"]["max_attempts"], json!(1));
        assert_eq!(initialized["state"]["phase"], json!("queued"));
        assert_eq!(initialized["state"]["stage"], json!("freeze"));
        assert_eq!(initialized["state"]["step_count"], json!(0));
        assert_eq!(initialized["workspace_status"]["job_dir_exists"], json!(true));
        assert_eq!(initialized["workspace_status"]["original_exists"], json!(true));
        assert_eq!(initialized["workspace_status"]["candidate_exists"], json!(true));
        assert_eq!(initialized["session"], json!(1));
        assert!(initialized["paths"]["config"]
            .as_str()
            .unwrap()
            .ends_with("config.json"));
        assert!(initialized["paths"]["state"]
            .as_str()
            .unwrap()
            .ends_with("state.json"));
        assert!(initialized["paths"]["journal"]
            .as_str()
            .unwrap()
            .ends_with("operations.jsonl"));
        assert!(initialized["paths"]["candidate_worktree"]
            .as_str()
            .unwrap()
            .ends_with("worktree"));
        assert!(initialized["paths"]["original_worktree"]
            .as_str()
            .unwrap()
            .ends_with("original-worktree"));
        assert!(store_file(&job_dir, "config.json").is_file());
        assert!(store_file(&job_dir, "state.json").is_file());
        assert!(store_file(&job_dir, "operations.jsonl").is_file());
        assert!(store_file(&job_dir, "worktree").is_dir());
        assert!(store_file(&job_dir, "original-worktree").is_dir());

        // Re-initializing an existing job is refused.
        let error = job_init_value(&strings(&[&job_dir_text])).expect_err("re-init rejected");
        assert!(error.to_string().contains("already initialized"));

        let state = job_state_value(&strings(&[&job_dir_text, "--json"])).expect("job-state");
        assert_eq!(state["operation"], json!("job_state"));
        assert_eq!(state["config"]["job_id"], json!("job-demo"));
        assert_eq!(state["state"]["phase"], json!("queued"));
        assert_eq!(state["state"]["job_id"], json!("job-demo"));
        assert_eq!(state["terminal"], json!(false));
        assert_eq!(state["workspaces"]["candidate_branch"], json!("codex/nanolize-job-demo"));
        assert_eq!(
            state["workspaces"]["original_branch"],
            json!("nanolize-original-job-demo")
        );
        assert_eq!(state["workspace_status"]["candidate_exists"], json!(true));

        // Artifact put and get.
        let payload_path = temp.path.join("payload.json");
        fs::write(&payload_path, r#"{"checks": 2, "passed": true}"#).expect("write payload");
        let payload_text = path_string(&payload_path);
        let put = job_artifact_value(&strings(&[
            &job_dir_text,
            "--put",
            "verification",
            "--file",
            &payload_text,
            "--json",
        ]))
        .expect("artifact put");
        assert_eq!(put["operation"], json!("job_artifact"));
        assert_eq!(put["action"], json!("put"));
        assert_eq!(put["artifact"]["id"], json!("verification-1"));
        assert_eq!(put["artifact"]["kind"], json!("verification"));
        let recorded_sha = put["artifact"]["sha256"].as_str().expect("sha").to_owned();
        assert_eq!(recorded_sha.len(), 64);
        assert_eq!(put["journal_operation_id"], json!("op-2"));
        let artifact_path = PathBuf::from(put["path"].as_str().expect("artifact path"));
        assert!(artifact_path.is_file());
        assert!(!fs::read(&artifact_path).expect("artifact bytes").is_empty());

        let got = job_artifact_value(&strings(&[&job_dir_text, "--get", "verification-1"]))
            .expect("artifact get");
        assert_eq!(got["action"], json!("get"));
        assert_eq!(got["sha256_verified"], json!(true));
        assert_eq!(got["artifact"]["id"], json!("verification-1"));
        assert_eq!(got["artifact"]["sha256"], json!(recorded_sha));
        assert_eq!(got["content"], json!({"checks": 2, "passed": true}));
        assert_eq!(got["journal_operation_id"], json!("op-3"));

        // Explicit --sha256 also verifies, and an unrecorded artifact id can be requested with it.
        let got_explicit = job_artifact_value(&strings(&[
            &job_dir_text,
            "--get",
            "verification-1",
            "--sha256",
            &recorded_sha,
        ]))
        .expect("artifact get with explicit sha");
        assert_eq!(got_explicit["sha256_verified"], json!(true));
        assert_eq!(got_explicit["journal_operation_id"], json!("op-4"));
        let unrecorded_copy = store_file(&job_dir, "artifacts").join("orphan-9.json");
        let orphan_bytes = fs::read(&artifact_path).expect("read artifact");
        fs::write(&unrecorded_copy, &orphan_bytes).expect("write orphan artifact");
        let orphan_sha = sub_nano_rust::job_runtime::sha256_hex(&orphan_bytes);
        let orphan = job_artifact_value(&strings(&[
            &job_dir_text,
            "--get",
            "orphan-9",
            "--sha256",
            &orphan_sha,
        ]))
        .expect("unrecorded artifact with sha");
        assert_eq!(orphan["content"], json!({"checks": 2, "passed": true}));
        assert_eq!(orphan["artifact"]["kind"], json!("orphan"));
        let unknown_error =
            job_artifact_value(&strings(&[&job_dir_text, "--get", "missing-1"]))
                .expect_err("unknown artifact without sha");
        assert!(unknown_error.to_string().contains("no recorded reference"));
        let bad_sha = job_artifact_value(&strings(&[
            &job_dir_text,
            "--get",
            "verification-1",
            "--sha256",
            "abc",
        ]))
        .expect_err("invalid sha");
        assert!(bad_sha.to_string().contains("lowercase 64-character"));

        // Journal contains the session, puts, and gets.
        let journal = job_journal_value(&strings(&[&job_dir_text, "--json"])).expect("journal");
        assert_eq!(journal["operation"], json!("job_journal"));
        assert_eq!(journal["records"][0]["kind"], json!("session"));
        assert_eq!(journal["records"][0]["session"], json!(1));
        assert_eq!(journal["operations"][0]["tool"], json!("job_artifact_put"));
        assert_eq!(journal["operations"][0]["id"], json!("op-2"));
        assert_eq!(
            journal["operations"][0]["artifacts"][0]["id"],
            json!("verification-1")
        );
        assert_eq!(journal["operations"][1]["tool"], json!("job_artifact_get"));
        assert_eq!(journal["operation_count"], json!(4));
        assert_eq!(journal["record_count"], json!(5));

        // Deterministic step loop: two advancing steps then a deterministic blocker.
        let step1 = job_step_value(&strings(&[&job_dir_text, "--json"])).expect("step 1");
        assert_eq!(step1["operation"], json!("job_step"));
        assert_eq!(step1["report"]["action"], json!("begin_freeze"));
        assert_eq!(step1["report"]["phase_before"], json!("queued"));
        assert_eq!(step1["report"]["phase_after"], json!("freezing"));
        assert_eq!(step1["advanced"], json!(true));
        assert_eq!(step1["blocker"], Value::Null);
        assert_eq!(step1["state"]["phase"], json!("freezing"));
        assert_eq!(step1["state"]["step_count"], json!(1));

        let step2 = job_step_value(&strings(&[&job_dir_text])).expect("step 2");
        assert_eq!(step2["report"]["action"], json!("finish_freeze"));
        assert_eq!(step2["report"]["phase_after"], json!("rewriting"));
        assert_eq!(step2["state"]["stage"], json!("rewrite"));
        assert_eq!(step2["state"]["step_count"], json!(2));
        assert_eq!(step2["advanced"], json!(true));

        let step3 = job_step_value(&strings(&[&job_dir_text])).expect("step 3");
        assert_eq!(step3["report"]["action"], json!("await_candidate"));
        assert_eq!(step3["advanced"], json!(false));
        assert_eq!(step3["blocker"]["action"], json!("await_candidate"));
        assert!(!step3["blocker"]["reason"].as_str().unwrap().is_empty());
        assert_eq!(step3["state"]["phase"], json!("rewriting"));
        assert_eq!(step3["state"]["step_count"], json!(2));
        assert_eq!(step3["terminal"], json!(false));

        // Bounded run stops at the blocker and persists nothing new.
        let run = job_run_value(&strings(&[&job_dir_text, "--steps", "5", "--json"]))
            .expect("job-run");
        assert_eq!(run["operation"], json!("job_run"));
        assert_eq!(run["requested_steps"], json!(5));
        assert_eq!(run["steps_executed"], json!(1));
        assert_eq!(run["advanced_count"], json!(0));
        assert_eq!(run["reports"].as_array().unwrap().len(), 1);
        assert_eq!(run["reports"][0]["action"], json!("await_candidate"));
        assert_eq!(run["blocker"]["action"], json!("await_candidate"));
        assert_eq!(run["state"]["step_count"], json!(2));

        let state_after = job_state_value(&strings(&[&job_dir_text])).expect("job-state after");
        assert_eq!(state_after["state"]["phase"], json!("rewriting"));
        assert_eq!(state_after["state"]["step_count"], json!(2));
        assert_eq!(state_after["terminal"], json!(false));

        // Tampered artifact content fails SHA-256 verification through JobStore.
        let mut tampered = fs::read_to_string(&artifact_path).expect("artifact text");
        assert!(tampered.contains("true"));
        tampered = tampered.replacen("true", "false", 1);
        fs::write(&artifact_path, tampered).expect("tamper artifact");
        let tamper_error =
            job_artifact_value(&strings(&[&job_dir_text, "--get", "verification-1"]))
                .expect_err("tampered artifact rejected");
        assert!(
            tamper_error
                .to_string()
                .contains("Saved evidence artifact changed"),
            "unexpected error: {tamper_error}"
        );
    }

    fn store_file(job_dir: &Path, name: &str) -> PathBuf {
        job_dir.join(name)
    }

    #[test]
    fn init_options_and_job_id_derivation() {
        let temp = TempDir::new("options");
        let job_dir = temp.path.join("custom-job");
        let job_dir_text = path_string(&job_dir);
        let root_text = path_string(&temp.path);
        let initialized = job_init_value(&strings(&[
            &job_dir_text,
            "--job-id",
            "abc123",
            "--name",
            "Custom Job",
            "--root",
            &root_text,
            "--base-commit",
            "deadbeef",
            "--branch",
            "custom/branch",
            "--strategy",
            "controller",
            "--max-attempts",
            "3",
            "--json",
        ]))
        .expect("custom job-init");
        assert_eq!(initialized["config"]["job_id"], json!("abc123"));
        assert_eq!(initialized["config"]["branch"], json!("custom/branch"));
        assert_eq!(initialized["config"]["base_commit"], json!("deadbeef"));
        assert_eq!(initialized["config"]["strategy"], json!("controller"));
        assert_eq!(initialized["config"]["max_attempts"], json!(3));
        assert_eq!(initialized["config"]["extra"]["name"], json!("Custom Job"));
        assert_eq!(initialized["state"]["job_id"], json!("abc123"));
        assert_eq!(
            PathBuf::from(initialized["config"]["root"].as_str().expect("root")),
            strip_verbatim(fs::canonicalize(&temp.path).expect("canonical temp"))
        );
        assert_eq!(
            initialized["workspaces"]["original_branch"],
            json!("nanolize-original-abc123")
        );

        // Derived ids sanitize directory names into letters, digits, '_' or '-'.
        assert_eq!(derive_job_id(Path::new("dir/My Job!")), "My-Job");
        assert_eq!(derive_job_id(Path::new("dir/---")), "job");
        assert_eq!(derive_job_id(Path::new("plain_job-2")), "plain_job-2");
    }

    #[test]
    fn argument_validation_rejects_bad_usage() {
        let temp = TempDir::new("args");
        let job_dir = temp.path.join("jobs").join("bad");
        let job_dir_text = path_string(&job_dir);
        let missing_dir = path_string(&temp.path.join("does-not-exist"));

        let error = job_init_value(&[]).expect_err("missing job-dir");
        assert!(error.to_string().contains("missing <job-dir>"));
        let error = job_init_value(&strings(&[&job_dir_text, "--bogus"])).expect_err("unknown flag");
        assert!(error.to_string().contains("unknown option"));
        let error = job_init_value(&strings(&[&job_dir_text, "--json=1"])).expect_err("json value");
        assert!(error.to_string().contains("does not take a value"));
        let error =
            job_init_value(&strings(&[&job_dir_text, "--name"])).expect_err("missing value");
        assert!(error.to_string().contains("--name requires a value"));
        let error = job_init_value(&strings(&[&job_dir_text, "--max-attempts", "0"]))
            .expect_err("zero attempts");
        assert!(error.to_string().contains("between 1 and 10000"));
        let error = job_init_value(&strings(&[&job_dir_text, "--job-id", "bad/id"]))
            .expect_err("invalid job id");
        assert!(error.to_string().contains("job id must be"));
        let error = job_init_value(&strings(&[&job_dir_text, "--name", "   "]))
            .expect_err("empty name");
        assert!(error.to_string().contains("--name must not be empty"));
        assert!(!job_dir.exists(), "failed init must not create the job directory");

        let error = job_state_value(&[missing_dir.clone()]).expect_err("missing dir");
        assert!(error.to_string().contains("Job directory not found"));

        let error = job_run_value(&[job_dir_text.clone()]).expect_err("missing steps");
        assert!(error.to_string().contains("--steps is required"));
        let error = job_run_value(&strings(&[&job_dir_text, "--steps", "0"])).expect_err("zero steps");
        assert!(error.to_string().contains("between 1 and 1000"));
        let error = job_run_value(&strings(&[&job_dir_text, "--steps", "1001"]))
            .expect_err("too many steps");
        assert!(error.to_string().contains("between 1 and 1000"));
        let error = job_run_value(&strings(&[&job_dir_text, "--steps", "nope"]))
            .expect_err("invalid steps");
        assert!(error.to_string().contains("invalid --steps"));

        let error = job_artifact_value(&[job_dir_text.clone()]).expect_err("no artifact mode");
        assert!(error.to_string().contains("requires --put"));
        let error = job_artifact_value(&strings(&[
            &job_dir_text,
            "--put",
            "note",
            "--get",
            "note-1",
        ]))
        .expect_err("both modes");
        assert!(error.to_string().contains("not both"));
        let error = job_artifact_value(&strings(&[&job_dir_text, "--put", "note"]))
            .expect_err("missing file");
        assert!(error.to_string().contains("--file <path> is required"));

        // Operations on an uninitialized directory report a clean hint.
        let plain_dir = temp.path.join("plain");
        fs::create_dir_all(&plain_dir).expect("create plain dir");
        let plain_text = path_string(&plain_dir);
        let error = job_journal_value(&[plain_text.clone()]).expect_err("plain journal");
        assert!(error.to_string().contains("not an initialized job directory"));
        let error = job_artifact_value(&strings(&[&plain_text, "--get", "note-1"]))
            .expect_err("plain artifact");
        assert!(error.to_string().contains("not an initialized job directory"));
        let error = job_state_value(&[plain_text]).expect_err("plain state");
        assert!(error.to_string().contains("not an initialized job directory"));
    }
}
