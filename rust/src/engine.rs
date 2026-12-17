use crate::analysis::{Snapshot, inspect};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    io::Write,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub fn app_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let app = exe
        .parent()
        .context("Missing application directory")?
        .join("Nanolize");
    ensure!(
        app.join("compat.py").is_file(),
        "Keep the Nanolize folder beside Nanolize.exe"
    );
    Ok(app)
}

fn repository(value: &Value) -> Result<PathBuf> {
    let raw = value
        .as_str()
        .context("Choose a repository folder.")?
        .trim()
        .trim_matches('"');
    let path = Path::new(raw);
    ensure!(
        path.is_absolute() && raw.as_bytes().get(1) == Some(&b':') && path.parent().is_some(),
        "Choose a local project folder."
    );
    let resolved = path.canonicalize().context("Repository folder not found")?;
    ensure!(
        resolved.is_dir()
            && resolved.parent().is_some()
            && matches!(resolved.components().next(),
        Some(std::path::Component::Prefix(prefix)) if matches!(prefix.kind(),std::path::Prefix::VerbatimDisk(_)|std::path::Prefix::Disk(_))),
        "Choose a local folder, not an entire drive or network share."
    );
    Ok(PathBuf::from(
        resolved
            .to_str()
            .context("Invalid path")?
            .trim_start_matches(r"\\?\"),
    ))
}

#[derive(Deserialize)]
struct Evidence {
    snapshot: Snapshot,
    discovery: Value,
}
fn python<T: serde::de::DeserializeOwned>(app: &Path, request: &Value) -> Result<T> {
    let mut process = Command::new(app.join(".venv/Scripts/python.exe"))
        .args(["-I", "-B", "-X", "utf8"])
        .arg(app.join("compat.py"))
        .current_dir(app)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(0x08000000)
        .spawn()
        .context("Could not start the Nanolize compatibility runtime")?;
    let mut input = process.stdin.take().context("Missing input stream")?;
    let sent = input.write_all(&serde_json::to_vec(request)?);
    drop(input);
    let output = process.wait_with_output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    sent?;
    serde_json::from_slice(&output.stdout).context("Invalid data from Python")
}
fn draft(root: &Path, inventory: &Value) -> Result<Value> {
    let files = inventory.as_object().context("Missing inventory")?;
    ensure!(
        !files.is_empty(),
        "No source files found. Choose a different project or import a capability map."
    );
    let mut groups: BTreeSet<_> = files.keys().filter_map(|s| s.split('/').next()).collect();
    if groups.len() == 1 && files.len() <= 480 {
        groups = files.keys().map(String::as_str).collect();
    }
    if groups.len() > 480 {
        groups = BTreeSet::from(["."]);
    }
    let name = root
        .file_name()
        .context("Missing repository name")?
        .to_string_lossy();
    let mut caps =
        vec![json!({"id":"project","label":name,"required":true,"parent":null,"paths":[]})];
    for (i, group) in groups.into_iter().enumerate() {
        let label = if group == "." { "All source" } else { group };
        caps.push(
            json!({"id":format!("part{i}"),"label":label,"parent":"project","paths":[group],
            "description":"Source path used for planning only."}),
        );
    }
    Ok(
        json!({"schema_version":1,"name":name,"capabilities":caps,"checks":[],
        "goal":"File-based draft. Review the selected paths and add behavior checks before any rewrite."}),
    )
}

pub fn operate(app: &Path, action: &str, mut data: Value) -> Result<Value> {
    match action {
        "browse" => {
            return Ok(
                json!({"path":rfd::FileDialog::new().set_title("Open repository").pick_folder()}),
            );
        }
        "example" | "self" => {
            let (root, map) = if action == "example" {
                (
                    "upstream/examples/capability_project",
                    "upstream/examples/capability_project/capabilities.json",
                )
            } else {
                ("upstream/src/nanolize", "verification/self-map.json")
            };
            let manifest: Value = serde_json::from_slice(&std::fs::read(app.join(map))?)?;
            return Ok(json!({"path":app.join(root),"manifest":manifest}));
        }
        "plan" | "scan" | "inspect" => {}
        _ => bail!("Unknown action"),
    }
    let root = repository(&data["path"])?;
    data["path"] = json!(root);
    data["action"] = json!(action);
    if action == "plan" {
        if data["manifest"].is_null() {
            let evidence: Evidence = python(app, &json!({"path":root,"action":"scan"}))?;
            data["manifest"] = draft(&root, &evidence.discovery["inventory"])?;
        }
        let mut result: Value = python(app, &data)?;
        result["manifest"] = data["manifest"].take();
        return Ok(result);
    }
    let limit = match data.get("limit") {
        None => 100,
        Some(v) => v
            .as_u64()
            .filter(|n| (1..=100).contains(n))
            .context("limit must be between 1 and 100")? as usize,
    };
    let evidence: Evidence = python(app, &data)?;
    let report = inspect(&evidence.snapshot, limit);
    if action == "inspect" {
        return Ok(report);
    }
    Ok(json!({"inspection":report,"discovery":evidence.discovery}))
}
