# Experimental native read-only MCP

Build on Windows from the repository root with
`cargo build --release --locked --manifest-path rust/Cargo.toml --example sub_nano_mcp`.
Configure a stdio client to start `rust/target/release/examples/sub_nano_mcp.exe`
with exactly one argument: an absolute path to a trusted, non-sensitive local
project directory. Use a trusted working directory and trusted Git on PATH.
Never select home, sensitive source trees or untrusted checkouts. A startup
scan uses the existing native snapshot reader, including its fixed Git HEAD
lookup; repository metadata and source-derived facts become available to
the client. The client cannot select a different directory, execute project
code, request file contents or write files. Restart to refresh.

This is a separate Cargo example so it cannot alter the existing CLI's default
entry point. No Python runtime is used by the example. Not a replacement for
the entire upstream server: 3 native operation names out of 51, not three complete upstream contracts.
The two data tools require the exact startup path or its canonical spelling.
`inspect_repository` (scope ".", limit 1–100, default 20) and
`discover_capabilities` (path only) are joined by
`operation_identity`, which hashes the actual three wire schemas and policies.
CLI/JSON and upstream identities intentionally do not align. Explicit selectors, file
output, oversized discovery lists, other tools, dynamic refresh, cancellation
and alternative protocol versions remain out of scope. Responses above 16 MiB
of serialized tool data are refused; frames above 1 MiB terminate the session.
A distinct server identity and narrower schemas communicate this subset.

The reference is the vendored NVlabs Nanolize mcp_server.py (Apache-2.0)
and its stdio dependency mcp 2.3.0. Verification scripts are test-only.
The workflow captures gate logs with PNG receipts, validates JSON-RPC
errors, a bounded subset of initialized sessions and structured payloads
against the live upstream subprocess, then exercises the actual SDK client.
Cold timings include startup scan, handshake, one call, and shutdown, with
one warmup and five alternating samples per implementation and operation.
They measure a single runner on one source tree, not steady-state throughput,
CPU, memory, or end-to-end parity for the whole application.
