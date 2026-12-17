# Native port verification

The default build and Rust tests run without the original Python source. Two Windows filesystem tests require permission to create symbolic links. GitHub's Windows runner runs the full suite.

```powershell
cargo test --locked --release --manifest-path rust/Cargo.toml
cargo build --locked --release --manifest-path rust/Cargo.toml
```

## Compare with Nanolize

From the repository root, use a new destination outside the checkout. The script exports only the historical `upstream` tree from commit `506bca060fc2ab2adf97c5b8c674976a054d35a0`. This is the reference previously shipped by Sub Nano Rust, including its Windows signal compatibility change. The helper verifies the tree ID and refuses to overwrite an existing directory. A shallow checkout may need the fetch command printed by the helper.

```powershell
uv venv --python 3.11 --no-project .venv
uv pip install --python .venv/Scripts/python.exe "mcp>=2.3,<3" "tiktoken==0.12.0" pywin32
$env:NANOLIZE_REFERENCE = Join-Path (Split-Path $PWD -Parent) "nanolize-reference"
& .\.venv\Scripts\python.exe verification/prepare_reference.py $env:NANOLIZE_REFERENCE
& .\.venv\Scripts\python.exe -IB -X utf8 verification/verify.py
```

For repeat comparisons reuse that directory and skip preparation. To inspect the Python implementation in the desktop viewer, choose the exported src/nanolize folder and load verification/self-map.json. The built-in self-scan instead uses the Rust desktop modules.

The specialized historical checks below use an ignored upstream directory. Run verification/prepare_reference.py without a destination once for those checks, as CI does. For an in-repository export the helper initializes an empty local Git repository inside the reference folder so the parent ignore rules cannot hide its files from Python. This creates no commits or remote branches. The original package stays out of the Git checkout by default. Run individual experimental workflows manually from Actions after they reach the default branch. The standard parity workflow runs on the standalone branch, main and pull requests to main.

The first optional argument overrides the executable and the second sets the output directory. The default output is `rust/target/verification`. Each run writes `results.json`, `self-inspection.json` and a fresh `self-plan.html`. The tracked `verification/results.json` and original benchmark image and data are historical results for the hybrid build.

## What the comparison covers

- The harness compares full inspection and discovery JSON, including warnings, candidate order and truncation. It compares capability maps and the exact exported HTML for the sample, self-test and file-based draft.
- Fixtures exercise empty repositories, Python syntax errors, duplicate bodies, nested control flow, circular imports, JavaScript and TypeScript imports in a Node package, non-ASCII paths, scope boundaries and limit validation. A source marker catches accidental execution.
- Rust tests cover deep import graphs, nested functions, Node imports, path and limit validation, malformed capability hierarchies and safe JSON insertion into the viewer.

## Read-only CLI parity

The native executable accepts `inspect [PATH] [--scope DIR] [--limit N] [--json]` and
`discover [PATH] [--entrypoint PYFILE]... [--json]`. Both map to the read-only Rust engine without invoking Python or target
code. The `--json` stdin protocol and no-argument desktop launch remain unchanged. Direct discovery
supports automatic entrypoints and explicit inventoried Python paths. The latter are validated and returned as unexecuted review hints, including for repeated selections.
The comparison harness exercises these commands using the published upstream example and
Nanolize source in addition to inspecting the existing JSON protocol.

## Strict native record parser

The stdin JSON request path rejects duplicate object keys (including keys equal after JSON escape decoding),
non-finite numbers, trailing documents, input over 32 MiB, and a depth over 96. It returns no scanner
result for a malformed envelope. The gate exercises the real executable, including a genuine upstream
example inspection after the parser change.

This is the reusable parser boundary for a future knowledge-package reader. It does not validate
package hashes, binding, scope, disclosure policy or semantic evidence, and no package query is advertised.

## Limits of this test branch

The port targets the desktop's read-only operations and all-features planner. It does not implement upstream agent execution, CLI orchestration, test runners or MCP services. The upstream viewer and its interactive scope controls remain unchanged.

The tested inputs establish agreement on those cases. RustPython and CPython can differ on syntax, diagnostics and expression formatting. Directory scanning skips links and limits the total bytes read. Custom test collection, complex workspace aliases, TypeScript compiler settings, unusual file encodings and advanced capability contracts can yield different results. The token budget uses a Rust cl100k implementation. The viewer metadata retains the upstream tokenizer and operation schema identifiers for exchange compatibility. Recheck exported decisions before using them with an execution service.

## Native operation identity

`sub-nano-rust identity --include-catalog` (or the JSON stdin action `identity`) returns
the compatibility fingerprint for the live `native-read-only-json` surface: discover,
identity and inspect. This does not advertise native MCP or compatibility with upstream's
larger operation catalog. Compare identities using `--expected-digest SHA256`; omitted
means unknown and different means mismatch.

The Windows identity test checks the native digest with NVIDIA's canonical serializer,
compares the CLI and JSON response, and confirms mismatch against the actual upstream MCP
catalog. Neither the command nor its test executes any scanned target code.

## Limits of this test branch

The port targets the desktop's read-only operations and all-features planner. It does not implement upstream agent execution, CLI orchestration, test runners or MCP services. The upstream viewer and its interactive scope controls remain unchanged.

The tested inputs establish agreement on those cases. RustPython and CPython can differ on syntax, diagnostics and expression formatting. Directory scanning skips links and limits the total bytes read. Custom test collection, complex workspace aliases, TypeScript compiler settings, unusual file encodings and advanced capability contracts can yield different results. The token budget uses a Rust cl100k implementation. The viewer metadata retains the upstream tokenizer and operation schema identifiers for exchange compatibility. Recheck exported decisions before using them with an execution service.
