#![recursion_limit = "512"]
#![cfg_attr(all(windows, not(any(feature = "native-knowledge-cli", all(test, feature = "oracle-export-probe")))), windows_subsystem = "windows")]
mod core_assets;
#[cfg(windows)]
mod snapshot;
#[cfg(all(windows, any(test, feature="native-knowledge-cli")))]
mod knowledge_handles;
#[cfg(all(target_os = "linux", feature = "native-knowledge-cli"))]
#[path = "knowledge_handles_posix.rs"]
mod knowledge_handles;
#[cfg(all(any(windows, target_os = "linux"), feature="native-knowledge-cli"))]
mod knowledge_cli;
#[cfg(all(test, windows))]
mod knowledge_handle_tests;
#[cfg(any(test, all(any(windows, target_os = "linux"), feature="native-knowledge-cli")))]
mod knowledge_query;
#[cfg(windows)]
mod syntax;
#[cfg(windows)]
mod viewer;

#[cfg(windows)]
mod analysis;
#[cfg(windows)]
mod desktop;
#[cfg(windows)]
mod discovery;
#[cfg(windows)]
mod engine;
#[cfg(all(test, windows))]
mod native_tests;
#[cfg(windows)]
mod node;
#[cfg(windows)]
mod planner;
#[cfg(windows)]
mod read_only_cli;
#[cfg(windows)]
mod operation_identity;
mod strict_records;
#[cfg(all(test, windows))]
mod frozen_inventory_tests;
#[cfg(all(test, windows))]
mod live_ownership_tests;
#[cfg(all(test, windows))]
mod token_measurement_tests;
#[cfg(all(test, windows))]
mod selected_carry_budget_tests;
#[cfg(all(test, windows))]
mod replan_chain_tests;
#[cfg(all(test, windows))]
mod selected_checks_tests;
#[cfg(all(test, windows))]
mod static_cut_tests;
#[cfg(all(test, windows))]
mod static_es_imports_tests;
#[cfg(all(test, windows))]
mod rule2_scope_tests;
#[cfg(all(test, windows))]
mod historic_replay_tests;
#[cfg(all(test, windows))]
mod frozen_findings_tests;
#[cfg(any(test, all(any(windows, target_os = "linux"), feature="native-knowledge-cli")))]
mod knowledge_envelope;
#[cfg(all(test, windows))]
mod knowledge_envelope_tests;
#[cfg(any(test, all(any(windows, target_os = "linux"), feature="native-knowledge-cli")))]
mod knowledge_privacy;
#[cfg(any(test, all(any(windows, target_os = "linux"), feature="native-knowledge-cli")))]
mod knowledge_directory;
#[cfg(all(test, windows))]
mod knowledge_directory_tests;
#[cfg(all(test, windows))]
mod knowledge_artifact_tests;
#[cfg(windows)]
use anyhow::Result;
#[cfg(windows)]
use serde_json::Value;

#[cfg(windows)]
fn request() -> Result<()> {
    let app = engine::app_dir()?;
    let data: Value = strict_records::read(std::io::stdin().lock(), strict_records::MAX_REQUEST_BYTES)?;
    let action = data["action"].as_str().unwrap_or_default().to_owned();
    let output = engine::operate(&app, &action, data)?;
    serde_json::to_writer(std::io::stdout().lock(), &output)?;
    Ok(())
}
#[cfg(all(windows, not(all(test, feature="oracle-export-probe"))))]
#[tokio::main(worker_threads = 2)]
async fn main() {
    #[cfg(all(windows, feature = "native-knowledge-cli"))]
    {
        let mut independent = std::env::args_os().skip(1);
        if independent.next().as_deref() == Some(std::ffi::OsStr::new("knowledge-query")) {
            std::process::exit(knowledge_cli::run(independent.collect()));
        }
    }
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if let Some(operation) = first.as_deref().and_then(operation_identity::ReadOnlyOperation::named) {
        if matches!(operation, operation_identity::ReadOnlyOperation::Identity) {
            if let Err(error) = operation_identity::run_cli(args) {
                eprintln!("sub-nano-rust identity: {error:#}");
                std::process::exit(2);
            }
            return;
        }
        std::process::exit(read_only_cli::run(operation.action(), args.collect()));
    }
    if first.as_deref() == Some("--json") {
        if let Err(err) = request() {
            eprintln!("{err:#}");
            std::process::exit(1)
        }
        return;
    }
    let test = first.as_deref() == Some("--serve");
    if let Err(err) = desktop::run(test).await {
        if test {
            eprintln!("{err:#}")
        } else {
            rfd::MessageDialog::new()
                .set_title("Sub Nano Rust")
                .set_description(format!("{err:#}"))
                .set_level(rfd::MessageLevel::Error)
                .show();
        }
        std::process::exit(1)
    }
}

#[cfg(all(windows, test, feature="oracle-export-probe"))]
fn main() {
    std::process::exit(knowledge_envelope::export_probe::run(std::env::args_os().skip(1).collect()));

}

#[cfg(all(target_os = "linux", feature = "native-knowledge-cli"))]
fn main() {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some(std::ffi::OsStr::new("knowledge-query")) {
        std::process::exit(knowledge_cli::run(args.collect()));
    }
    eprintln!("This opt-in Linux build supports only knowledge-query. Use knowledge-query --help.");
    std::process::exit(2);
}
#[cfg(not(any(windows, all(target_os = "linux", feature = "native-knowledge-cli"))))]
compile_error!("Linux headless knowledge-query is opt-in: enable native-knowledge-cli; the default app is Windows-only.");
#[cfg(not(any(windows, all(target_os = "linux", feature = "native-knowledge-cli"))))]
fn main() {}
