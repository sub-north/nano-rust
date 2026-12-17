# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

> There is nothing new under the sun.

Ecclesiastes 1:9 (attributed to Qoheleth, the Teacher).

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

This repository contains the native Rust desktop port of NVIDIA Nanolize. Its optional Zword experimental branch is a separate workstream, not the desktop app benchmark.

The desktop app scans repositories, discovers source evidence, builds capability plans and renders the original [NVlabs Nanolize](https://github.com/NVlabs/nanolize) viewer without a Python installation. This branch uses a separate Helium profile and window title so it can run alongside the hybrid app.

## Build and run on Windows

Use Rust with the MSVC toolchain, Visual Studio C++ build tools and Windows SDK. The window uses Helium installed under Local AppData. Git is optional for scanning and supplies the commit ID when available.

```powershell
cargo build --release --locked --manifest-path rust/Cargo.toml
& .\rust\target\release\sub-nano-rust.exe
```

Run from the checkout to use **Analyze Nanolize** and **Open example**. These actions read the vendored source and sample as data. For a relocated build, keep the repository folder named `Nanolize` beside the executable to retain these actions. The original HTML, scripts, fonts and styles are embedded at compile time.

**Choose folder** inspects a local directory. **Open planner** creates a draft from the source paths. **Load map** accepts a schema 1 JSON map. The viewer exports decisions without executing any check or editing the repository.

## Native code

| Module | Responsibility |
| --- | --- |
| `snapshot.rs` | File boundaries, input decoding, classification, SHA-256 and limits |
| `syntax.rs` | RustPython AST parsing, nested definitions, complexity and normalized bodies |
| `analysis.rs` | Candidate ranking, duplicate grouping and import cycles |
| `discovery.rs`, `node.rs` | Static evidence, Python import targets, TOML entry points and JS/TS import syntax |
| `planner.rs`, `viewer.rs` | Schema 1 plans, cl100k token budgets, scope data and safe HTML assembly |
| `engine.rs`, `desktop.rs` | Local API, folder picker, session lifetime and single-instance app window |

The upstream Python package remains available as a test oracle and a scan target. The desktop executable has no Python bridge. See [verification](verification/README.md) for commands, results and coverage limits. The older benchmark files describe the hybrid build only.

[Apache-2.0](LICENSE). This Rust port preserves the [upstream license](upstream/LICENSE), NVIDIA copyright and [embedded-font notices](upstream/src/nanolize/assets/theme-fonts-LICENSE.txt).
