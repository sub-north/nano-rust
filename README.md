# Sub Nano Rust
![Sub Nano: black, deep purple, and metallic silver](docs/sub-nano-banner.svg)

**Beyond language. Driven by evidence.**

Part of the Sub Nano family: [Rust](https://github.com/sub-north/sub-nano-rust) | [CPP](https://github.com/sub-north/sub-nano-cpp) | [Ultra](https://github.com/sub-north/sub-nano-ultra). Each repository can be used independently.

Sub Nano Rust is a native Rust CLI rewrite of [NVlabs Nanolize](https://github.com/NVlabs/nanolize), built the way Nanolize prescribes in [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) and the [Nanolize docs](https://nvlabs.github.io/nanolize/doc/). Nanolize is the guide: its run flow, scope selection and frozen behavior checks decide what is kept, what is dropped and what passes.

## Status: native Rust scope verified

`nanolize scope-verify` on branch `candidate/rust` at commit `3c3af890a46aba6fd9f3e1ae034be6e7a4974204` against baseline `89e9547ffbbb4b1ab56df8299003492e` reports:

- status `checks_passed`, `verification_scope: full`
- 10/10 frozen checks passed, 0 blocking issues
- obligation ledger complete: verified 7, retired 5
- `budget_status: met`: 1,306,878 comparison tokens vs 9,516,565 baseline tokens (target 4,758,282), `target_met: true`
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
- Native `job_runtime.rs` core: configuration/state, append-only ledger with request replay, SHA-256 artifact records, workspaces and deterministic runner steps, wired into CLI commands `job-init`, `job-state`, `job-step`, `job-run`, `job-journal` and `job-artifact`; job CLI also supports check execution (`job-init --checks`, `job-set-checks`, `job-candidate`).
- Native `live_runtime.rs` review/job controller state machine: selection validation, append-only event log, bounded agent runner invocation, check execution loop, and hold/resume/cancel/cleanup refusals. CLI review lifecycle commands: `review-init`, `review-status`, `review-submit`, `review-step`, `review-run`, `review-cancel`, `review-hold`, `review-resume`, `review-cleanup`, `review-events`.
- Native runner cores in `rust/src/runners.rs`: JUnit XML parse/summarize/write/compare; scenario record/compare/run process-only.
- Native `job-tools` catalog (40 tools, no embedded JSON snapshot).
- Native CLI wiring:
  - `serve`: native MCP stdio server over the full 51-tool operation catalog, with exact catalog digest `86d44433067e9d6d315844ef14e35788f0ea18c60383eb4071199ad978db88c4`; `tools/list` returns 51 catalog tools and `tools/call` is natively wired for 22 of the 51 catalog tools (6 CLI-backed and 16 in-process). Added `execution_job_status`, `hold_execution_job`, `cancel_execution_job`, `cleanup_execution_job`, `resume_execution_job`, `discover_performance_claims` and `run_dashboard_status`; `job_operation` now supports `step`, `state`, `status`, `journal` and `artifact`.
    - 6 CLI-backed: `inspect_repository`, `discover_capabilities`, `plan_capabilities`, `audit_check_scope`, `capture_baseline`, `verify_repository`.
    - 16 in-process include: `operation_identity`, `propose_test_environment`, `query_agent_knowledge`, `capability_preview_status`, `stop_capability_preview`, `execution_review_status`, `task_doctor`, `job_state`, `job_operation`, `execution_job_status`, `hold_execution_job`, `cancel_execution_job`, `cleanup_execution_job`, `resume_execution_job`, `discover_performance_claims`, `run_dashboard_status`.
  - `baseline` and `verify`: backed by the native verification core (check validation, execution and stability; native baseline/verify roundtrip). Verification check fields now cover `runtime`, `env`, `env_allowlist`, `gpus`, `network`, `sandbox`, `scenario`, `assets`, `caches` and `dependencies`. `env`/`env_allowlist` are enforced at execution; `gpus` gets a preflight refusal plus notice; `network: false` is a fail-closed refusal (no OS network sandbox); `sandbox` detects `bwrap` but does no wrapping and refuses strict mode; `dependencies` are validated and staged into a private temp directory; `runtime` is a preflight guard (interpreter shape + forbidden native scan + path normalization); assets/caches get directory checks; a scenario helper exists.
  - `identity --catalog`.
- Test suite: 82 library tests plus 17 binary tests covering the verification/MCP/runtime/runner/live-runtime core and CLI behavior.
- Commands also include `prompts list`, `job-tools`, `identity` and `workflow`.

### Remaining limits

- 29 catalog tools still return explicit not-yet-wired errors: contract/knowledge builders, git input-branch/worktree operations, scoped capability baseline/verify, leaf test design, install/environment checks, reports/publishing, preview sharing, dashboards/process supervisor, evidence store/bundles, verification bundle export/verify, `try_runners`, start/stop/submit execution review, `prepare_codegraph`/`build_code_index`, `record_run_progress` and `stop_run_dashboard`.
- `live_runtime` has no HTTP review server, owner request tickets, background operations, cross-process locking, budgets, retry/repair loop or real git worktrees/branches/commits (the agent candidate marker is a stdout SHA-256).
- Check-less live runtime auto-passes; job runtime without checks blocks awaiting manual verification; an agent failure fails the first attempt.
- Runners cover pragmatic JUnit XML and scenario process-only behavior (no PTY, fixtures or function dispatch).
- `sandbox` has no real `bwrap` wrapping; the runtime guard is preflight only; `assets`/`caches` are validated only; the scenario helper is not wired into `run_check`.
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
