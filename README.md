# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is a native Rust CLI rewrite of [NVlabs Nanolize](https://github.com/NVlabs/nanolize), built the way Nanolize prescribes in [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) and the [Nanolize docs](https://nvlabs.github.io/nanolize/doc/). Nanolize is the guide: its run flow, scope selection and frozen behavior checks decide what is kept, what is dropped and what passes.

## Status: first native Rust pass verified

`nanolize scope-verify` reports `checks_passed`: all 10 frozen checks pass on the Rust binary against baseline `89e9547ffbbb4b1ab56df8299003492e`:

- `repo-inspect`
- `repo-discover`
- `repo-count-tokens`
- `plan-summary`
- `verification-scope-audit`
- `run-presentation-plan-html`
- `prompts-list`
- `job-tools`
- `identity`
- `workflow`

This is a first native pass, not full parity.

### Implemented in native Rust

- `rust/src` contains native Rust modules for snapshots, Python syntax and analysis, discovery, planning, HTML viewer rendering and the CLI command entry points.
- Commands: `inspect`, `discover`, `count-tokens`, `plan` (core/all scope, check classification, scope-check summary and HTML plan rendering), `scope-audit`, `prompts list`, `job-tools`, `identity` and `workflow`.
- `job-tools` is served from an embedded catalog snapshot at `rust/data/job_tools.json`.

### Not yet ported or incomplete

- The verification execution engine, live review/job runtime, MCP server and full leaf validity are not yet ported.
- The token budget is unmet.
- Python files in this repository are not shipped runtime: `tests/frozen/cli_contract.py` is the frozen check harness and `examples/capability_project` is a test fixture.

## Build and run

Use Rust with the MSVC toolchain, Visual Studio C++ build tools and the Windows SDK. Git is optional for scanning and supplies the commit ID when available.

```powershell
cargo build --release --manifest-path rust/Cargo.toml
$bin = ".\rust\target\release\sub-nano-rust.exe"

& $bin inspect .\examples\capability_project
& $bin discover .\examples\capability_project
& $bin count-tokens .\examples\capability_project
& $bin plan .\examples\capability_project --capabilities .\examples\capability_project\capabilities.json --output plan.json --html plan.html --json
& $bin prompts list --json
& $bin identity --json
& $bin workflow --json
```

Benchmark chart/data are kept in the workspace `outputs\` folder outside this repository: `sub-nano-rust-benchmark.png` and `sub-nano-rust-benchmark.json`.

[Apache-2.0](LICENSE). The original NVlabs Nanolize is Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and licensed under Apache-2.0; this Rust rewrite preserves that copyright and license.
