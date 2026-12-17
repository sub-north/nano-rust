# Native port verification

The release build passed 25 comparisons against the Python implementation, seven Rust tests and Clippy with warnings denied. The headless Helium workflow also passed with the application process restricted to Windows System32 on PATH. The test browser exercised the native server's self-analysis, viewer, map replacement, selection export, invalid path handling and shutdown.

The checkout used for the self-test contained 244 source files with 200,279 lines, 6,769 functions and 1,433 Python import edges. Both implementations counted 2,313 review candidates. The top 100 agreed in order. The rendered planner HTML matched byte for byte on the self-test, included word counter and generated draft.

## Repeat the tests

The default Rust suite runs without Python.

```powershell
cargo test --locked --release --manifest-path rust/Cargo.toml
cargo clippy --locked --release --manifest-path rust/Cargo.toml --all-targets -- -D warnings
```

The optional comparison suite uses Python 3.11 to run the original library. Run it from the checkout after building the executable.

```powershell
uv venv --python 3.11 --no-project .venv
uv pip install --python .venv/Scripts/python.exe "mcp>=2.3,<3" "tiktoken==0.12.0"
& .\.venv\Scripts\python.exe -IB -X utf8 .\verification\verify.py
```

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
