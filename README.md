# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

> There is nothing new under the sun.

Ecclesiastes 1:9 (attributed to Qoheleth, the Teacher).

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is the full Rust rewrite of [NVlabs Nanolize](https://github.com/NVlabs/nanolize), built the way Nanolize prescribes in [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) and the [Nanolize docs](https://nvlabs.github.io/nanolize/doc/). Nanolize is the guide: its run flow, scope selection and frozen behavior checks decide what is kept, what is dropped and what passes. The goal is not a desktop slice or a per-function hybrid; it is the whole Nanolize capability surface living in Rust with no Python runtime.

## Status: full rewrite in progress

The repository previously held a native Rust desktop port of the Nanolize viewer and planner. That port is an earlier partial attempt; its upstream checkout was removed from `main` and its history is preserved under the tag `reference/nanolize-port-main`.

- `rust/` — the existing Rust viewer/planner port, kept as a seed while the full rewrite replaces it.
- `verification/` — the oracle harness and recorded results for that port.
- The original NVlabs Nanolize source is not shipped on `main`. It remains the reference and the frozen-check oracle; the same content is kept outside the repository for harness use.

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
