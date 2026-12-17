# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

> There is nothing new under the sun.

Ecclesiastes 1:9 (attributed to Qoheleth, the Teacher).

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is an independent Windows desktop app based on [NVlabs Nanolize](https://github.com/NVlabs/nanolize). One EXE contains the Rust scanner, planner, desktop interface, original viewer and built-in projects. Helium provides the app window. Building and running the desktop app requires no Python installation, reference checkout or sibling repository.

## Build and run on Windows

Use Rust with the MSVC toolchain, Visual Studio C++ build tools and Windows SDK. The window uses Helium installed under Local AppData. Git is optional for scanning and supplies the commit ID when available.

```powershell
cargo build --release --locked --manifest-path rust/Cargo.toml
& .\rust\target\release\sub-nano-rust.exe
```

Copy the EXE anywhere on the same Windows machine. **Analyze Sub Nano Rust** inventories the embedded Rust desktop modules and builds a file-based plan. Rust files support inventory and planning. Function analysis and review candidates focus on Python. **Open example** loads the original small word-counter fixture as data. Both projects work in memory and offline.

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

## Verify against the original

[Verification instructions](verification/README.md) explain how to export the exact historical Nanolize source separately and compare inspection results, discovery, plans and rendered HTML. The verification scripts and frozen test inputs are development tools. The desktop build excludes them. Earlier benchmark results cover different builds.

## Credits

[Apache-2.0](LICENSE). The original viewer and sample are from NVIDIA Nanolize. See [NVIDIA license](assets/NVIDIA-LICENSE.txt), [font notices](assets/viewer/theme-fonts-LICENSE.txt) and [tokenizer attribution](verification/fixtures/tokenizer/README.md).
