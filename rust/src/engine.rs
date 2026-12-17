use crate::{analysis::inspect, discovery, snapshot};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};
pub fn app_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe()?;
    let parent = exe.parent().context("Missing application directory")?;
    for candidate in [
        parent.join("Nanolize"),
        parent.to_path_buf(),
        parent.join("../../.."),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."),
    ] {
        if candidate
            .join("upstream/examples/capability_project/capabilities.json")
            .is_file()
            && candidate.join("verification/self-map.json").is_file()
        {
            let full = candidate.canonicalize()?;
            return Ok(PathBuf::from(
                full.to_string_lossy().trim_start_matches(r"\\?\"),
            ));
        }
    }
    Ok(parent.to_path_buf())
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
        "identity" => return crate::operation_identity::report(&data),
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
        "plan" | "scan" | "inspect" | "discover" => {}
        _ => bail!("Unknown action"),
    }
    let root = repository(&data["path"])?;
    let limit = match data.get("limit") {
        None => 100,
        Some(v) => v
            .as_u64()
            .filter(|n| (1..=100).contains(n))
            .context("limit must be between 1 and 100")? as usize,
    };
    let scope = data
        .get("scope")
        .map_or(Some("."), Value::as_str)
        .context("Expected a scope path")?;
    ensure!(
        scope == "." || action == "inspect",
        "Scope is supported only for inspection"
    );
    let repo = snapshot::read(&root, scope)?;
    if action == "plan" {
        let map = if data["manifest"].is_null() {
            draft(&root, &repo.inventory())?
        } else {
            data["manifest"].take()
        };
        let html = crate::planner::render(&repo, &map)?;
        return Ok(json!({"manifest":map,"html":html}));
    }
    if action == "discover" {
        let mut result = discovery::discover(&repo);
        if let Some(entries) = data.get("entrypoints") {
            discovery::select_entrypoints(&repo, &mut result, entries)?;
        }
        return Ok(result);
    }
    let report = inspect(&repo.snapshot()?, limit);
    if action == "inspect" {
        return Ok(report);
    }
    Ok(json!({"inspection":report,"discovery":discovery::discover(&repo)}))
}
