#![recursion_limit = "512"]
#![windows_subsystem = "windows"]
mod snapshot;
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
use anyhow::Result;
use serde_json::Value;

fn request() -> Result<()> {
    let app = engine::app_dir()?;
    let data: Value = serde_json::from_reader(std::io::stdin().lock())?;
    let action = data["action"].as_str().unwrap_or_default().to_owned();
    let output = engine::operate(&app, &action, data)?;
    serde_json::to_writer(std::io::stdout().lock(), &output)?;
    Ok(())
}
#[tokio::main(worker_threads = 2)]
async fn main() {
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
