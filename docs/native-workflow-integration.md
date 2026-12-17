# Native Windows integration branch

Verified source inputs: opt-in knowledge CLI `8dd436b` and native MCP identity `60b9681`. This branch retains the strict JSON stdin adapter, existing GUI default and separate MCP example. It does not add an MCP knowledge-query tool or expand the runtime registry.

- Default Windows build: `cargo build --locked --release --manifest-path rust/Cargo.toml`.
- Opt-in Windows console build, same executable base name: add `--features native-knowledge-cli`. See [knowledge-query](native-knowledge-cli.md).
- Separate MCP example: `cargo build --locked --release --manifest-path rust/Cargo.toml --example sub_nano_mcp`. See [MCP verification](../verification/mcp/README.md).

This is not a release branch. Use separate build target directories if keeping both GUI and feature builds on disk. Switching features in the default target location rebuilds the same executable filename. Program identity is scoped to its existing JSON/dispatch catalogue; it is not a claim about the separately built MCP example or the opt-in console command.
