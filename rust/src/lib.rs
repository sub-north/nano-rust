//! Native library core for the Sub Nano Rust port.
//!
//! This library target is additive: the existing binary in `main.rs` keeps its own module
//! tree, while `operations`, `verification` and `mcp` are self-contained native modules that
//! can be wired into the binary incrementally without changing current CLI behavior.

pub mod job_runtime;
pub mod live_runtime;
pub mod mcp;
pub mod operations;
pub mod runners;
pub mod verification;
