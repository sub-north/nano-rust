# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is a native Rust CLI rewrite of [NVlabs Nanolize](https://github.com/NVlabs/nanolize), built the way Nanolize prescribes in [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) and the [Nanolize docs](https://nvlabs.github.io/nanolize/doc/). Nanolize is the guide: its run flow, scope selection and frozen behavior checks decide what is kept, what is dropped and what passes.

## Status: native Rust scope verified

`nanolize scope-verify` on branch `candidate/rust` at commit `9d0fc663f7b2d92d659aa7d6e92f909a73fa618b` against baseline `89e9547ffbbb4b1ab56df8299003492e` reports:

- status `checks_passed`, `verification_scope: full`
- 10/10 frozen checks passed, 0 blocking issues
- obligation ledger complete: verified 7, retired 5
- `budget_status: met`: 1,177,902 comparison tokens vs 9,516,565 baseline tokens (target 4,758,282), `target_met: true`
- leaf coverage status `ready` (non-strict)

Frozen checks passed:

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

The candidate is a Python-free tree: the original Python runtime has been removed; only the unchanged original tests and frozen verification inputs remain as test files (`tests/frozen/cli_contract.py` is the frozen check harness and `examples/capability_project` is a test fixture).

### Implemented in native Rust

- `rust/src` contains native Rust modules for snapshots, Python syntax and analysis, discovery, planning, full native `scope_check` attach/public output, HTML rendering and the CLI command entry points.
- Full-repo parity for `inspect`, `discover`, `count-tokens` and `plan` (core/all scope, check classification, full native `scope_check` attach/public output and HTML rendering).
- Native `scope-audit` covers Python tests, ES-module tests and designed compiled files, with parity fixtures.
- Native `job_runtime.rs` core: configuration/state, append-only ledger with request replay, SHA-256 artifact records, workspaces and deterministic runner steps.
- Native `job-tools` catalog (40 tools, no embedded JSON snapshot).
- Native CLI wiring:
  - `serve`: native MCP stdio server over the full 51-tool operation catalog, with exact catalog digest `86d44433067e9d6d315844ef14e35788f0ea18c60383eb4071199ad978db88c4`; `tools/list` returns 51 tools and `tools/call` now wires 5 tools (`operation_identity`, `propose_test_environment`, `query_agent_knowledge`, `capability_preview_status`, `execution_review_status`).
  - `baseline` and `verify`: backed by the native verification core (check validation, execution and stability; native baseline/verify roundtrip). Verification check fields now cover `runtime`, `env`, `env_allowlist`, `gpus`, `network`, `sandbox`, `scenario`, `assets`, `caches` and `dependencies`, with `env`/`env_allowlist` applied at execution.
  - `identity --catalog`.
- Test suite: 45 library tests plus 12 binary tests covering the verification/MCP/runtime core and CLI behavior.
- Commands also include `prompts list`, `job-tools`, `identity` and `workflow`.

### Remaining limits

- MCP `tools/call` wires 5 tools; the other 46 catalog tools still return explicit not-yet-wired errors.
- `runtime`, `sandbox`, network and dependency-lending settings are validated but not enforced at execution.
- Runtime provenance auditing and the compiled, scenario and JUnit runners are not ported.
- The `job_runtime` core is not wired into CLI/MCP agent execution.
- The live review/job runtime (agent sessions, git worktrees/checkpoints and full check execution) is not ported.
- `propose_test_environment` is simplified (filesystem walk, not git); `query_agent_knowledge` is simplified.
- `scope-audit` uses an ES-module lexical fallback and covers common compiled forms.
- `scope_check` covers the no-structure-index path.
- Leaf-validity knockouts remain non-assessed (non-strict).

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
