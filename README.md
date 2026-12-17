# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

> There is nothing new under the sun.

Ecclesiastes 1:9 (attributed to Qoheleth, the Teacher).

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is the full Rust rewrite of [NVlabs Nanolize](https://github.com/NVlabs/nanolize), built the way Nanolize prescribes in [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) and the [Nanolize docs](https://nvlabs.github.io/nanolize/doc/). Nanolize is the guide: its run flow, scope selection and frozen behavior checks decide what is kept, what is dropped and what passes. The goal is not a desktop slice or a per-function hybrid; it is the whole Nanolize capability surface living in Rust with no Python runtime.

## Status: first native Rust pass verified

The Rust implementation in `rust/` now serves the Nanolize CLI in Rust: `inspect`, `discover`, `count-tokens`, `plan` (core/all scope, check classification, scope-check summary and HTML plan rendering), `scope-audit`, `prompts list`, `job-tools`, `identity` and `workflow`. `nanolize scope-verify` against the frozen baseline reports `checks_passed`: all 10 frozen checks pass on the Rust binary.

The remaining work is the rest of the selected runtime surface: removing the Python original from the candidate, replacing every selected capability with the Rust implementation, strengthening leaf validity evidence and meeting the token budget. Sub Nano C++ and Sub Nano Ultra follow after this edition is complete.

- `rust/` — native Rust CLI (snapshot, syntax, analysis, discovery, planning, rendering and the command entry points); `rust/assets` and `rust/data` hold the web assets and static catalog data it serves.
- `tests/frozen/cli_contract.py` and `examples/capability_project` — frozen behavior checks and fixture carried from the original.
- `verification/` — historical oracle harness for the earlier desktop viewer/planner port.

The original NVlabs Nanolize source is not shipped on `main`. It remains the reference and the frozen-check oracle; the same content is kept outside the repository for harness use.

## Rewrite rules

Taken from the paper and the Nanolize docs:

- **Checks are frozen on the original.** Behavior checks are frozen from the original implementation before any new code is written, and a firewall keeps the author away from every test. Plain code, not a model, decides what passes.
- **Rewritten from scratch.** The Rust implementation is written fresh in an empty workspace and copies none of the original code.
- **Nanolize decides scope.** The controller and scope selection pick which capabilities are kept or retired; the target is everything the preserved checks require, nothing more.
- **Acceptance.** Every frozen check passes, and the rewrite lowers token cost (source plus configuration) compared with the original.

## Build the current seed

Use Rust with the MSVC toolchain, Visual Studio C++ build tools and Windows SDK. Git is optional for scanning and supplies the commit ID when available.

```powershell
cargo build --release --locked --manifest-path rust/Cargo.toml
& .\rust\target\release\sub-nano-rust.exe
```

The executable scans a repository, discovers source evidence, builds capability plans and renders the viewer without Python. See [verification](verification/README.md) for the oracle comparison suite.

[Apache-2.0](LICENSE). This rewrite preserves the upstream NVIDIA copyright and license.
