# Experimental Rust knowledge-query console feature

This non-default feature is for Windows integration verification. The default GUI packaging is unchanged. Build with `cargo build --locked --release --manifest-path rust/Cargo.toml --features native-knowledge-cli`.

```text
sub-nano-rust knowledge-query PACKAGE_DIR [--capability ID] [--query TEXT] [--limit N] [--json]
```

The CLI reads a local fixed-drive six-file NVIDIA knowledge package. It checks live handles, package digests, policy, and disclosure rules before returning records. It does not execute those records, contact a provider, modify files, or invoke another engine. UNC, remapped/non-fixed drives, devices, reparse points, links, and explicit parent traversal are refused deliberately. Current command coverage does not imply Nanolize CLI, Unicode path/number, or runtime parity on unsupported platforms. Never replace the release/default build based on this stage alone.

The folded comparison map implements Unicode 15.0.0 default full case folding (C+F), not locale-specific overrides. `rust/data/ucd-15.0.0-full-casefold.json` is a transformed copy, covered by the permission notice in `verification/fixtures/licenses/UNICODE-15.0.0.txt`.
