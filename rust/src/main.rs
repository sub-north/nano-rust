#![recursion_limit = "512"]
#![cfg_attr(not(any(feature = "native-knowledge-cli", all(test, feature = "oracle-export-probe"))), windows_subsystem = "windows")]
mod snapshot;
#[cfg(all(windows, any(test, feature="native-knowledge-cli")))]
mod knowledge_handles;
#[cfg(all(windows, feature="native-knowledge-cli"))]
mod knowledge_cli;
#[cfg(all(test, windows))]
mod knowledge_handle_tests;
#[cfg(any(test, all(windows, feature="native-knowledge-cli")))]
mod knowledge_query;
mod syntax;
mod viewer;

mod analysis;
mod desktop;
mod discovery;
mod engine;
#[cfg(test)]
mod native_tests;
mod node;
mod planner;
mod read_only_cli;
mod operation_identity;
mod strict_records;
#[cfg(test)]
mod frozen_inventory_tests;
#[cfg(test)]
mod live_ownership_tests;
#[cfg(test)]
mod token_measurement_tests;
#[cfg(test)]
mod selected_carry_budget_tests;
#[cfg(test)]
mod replan_chain_tests;
#[cfg(test)]
mod selected_checks_tests;
#[cfg(test)]
mod static_cut_tests;
#[cfg(test)]
mod static_es_imports_tests;
#[cfg(test)]
mod rule2_scope_tests;
#[cfg(test)]
mod historic_replay_tests;
#[cfg(test)]
mod frozen_findings_tests;
#[cfg(any(test, all(windows, feature="native-knowledge-cli")))]
mod knowledge_envelope;
#[cfg(test)]
mod knowledge_envelope_tests;
#[cfg(any(test, all(windows, feature="native-knowledge-cli")))]
mod knowledge_privacy;
#[cfg(any(test, all(windows, feature="native-knowledge-cli")))]
mod knowledge_directory;
#[cfg(test)]
mod knowledge_directory_tests;
#[cfg(test)]
mod knowledge_artifact_tests;
use anyhow::Result;
use serde_json::Value;

fn request() -> Result<()> {
    let app = engine::app_dir()?;
    let data: Value = strict_records::read(std::io::stdin().lock(), strict_records::MAX_REQUEST_BYTES)?;
    let action = data["action"].as_str().unwrap_or_default().to_owned();
    let output = engine::operate(&app, &action, data)?;
    serde_json::to_writer(std::io::stdout().lock(), &output)?;
    Ok(())
}
#[cfg(not(all(test, feature="oracle-export-probe")))]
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

#[cfg(all(test, feature="oracle-export-probe"))]
fn main() {
    #[cfg(windows)]
    std::process::exit(knowledge_envelope::export_probe::run(std::env::args_os().skip(1).collect()));
    #[cfg(not(windows))]
    if std::env::args_os().len() > 1 {
        eprintln!("Knowledge export oracle subprocess requires a Windows test runner");
        std::process::exit(2);
    }
}
