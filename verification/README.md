# Nanolize desktop verification

**23 of 23 comparisons passed.** The release executable matched the NVlabs Python reference on the tested desktop operations. The original planner produced identical HTML for the self-analysis, bundled example and file-based draft.

[Comparison hashes](results.json) · [Reproduction script](verify.py)

## Self-analysis

The target was the full package under `upstream/src/nanolize`. Nanolize classified 187 of its 189 Python files as source and two as tests. It counted 175,026 Python source lines. An additional 57 source files in other languages bring the inventory to 244 files and 200,279 lines. Semantic analysis covers Python.

| Measure | Python | Rust app |
| --- | ---: | ---: |
| Python functions | 6,769 | 6,769 |
| Branch decisions | 57,138 | 57,138 |
| Import edges | 1,433 | 1,433 |
| Review candidates | 2,313 | 2,313 |
| Ranked candidates returned | 100 | 100 |

Both implementations returned the same top 100 candidates in the same order. The API caps the list at 100. The remaining candidates were compared by total count only.

## Implementation boundary

Rust owns the Windows process, Helium session, folder picker, local HTTP API, repository metrics, complexity thresholds, duplicate grouping, module resolution, import cycles, candidate ranking and file-based map generation. Python supplies file classification and repository boundaries, AST facts and hashes, discovery evidence, capability planning and rendering. The app runs the compatibility helper on demand. Leave the Nanolize folder beside the executable.

The Python reference comes from [NVlabs commit 749b983](https://github.com/NVlabs/nanolize/tree/749b983b059d8ccc957b9e717709bb68a011b1b7). One Windows compatibility change in `check_executor.py` skips the unavailable SIGKILL constant when building the signal list. All 33 packaged viewer assets and the viewer renderer matched the downloaded archive. The viewer's checks remain marked as unrun because the comparison suite runs separately.

## Checks and limits

- The comparison harness checks entire decoded JSON objects, hashes rendered HTML as UTF-8, and compares rejection behavior on invalid scopes and limits.
- Fixtures cover the package, a word counter, an empty repository, mixed languages, relative imports, tied duplicate candidates, complex functions, invalid Python, Unicode paths and a marker that detects accidental execution of the target.
- Two Rust unit tests passed, including a 20,001-node import graph. Release Clippy passed with warnings treated as errors.
- Helium smoke tests covered self-analysis, switching maps, resuming the original planner, exporting decisions, invalid paths and test-server shutdown. A second native launch left one app window open.
- Shared Python components exercise the same code on both sides. Comparisons establish agreement for the tested inputs. CLI commands outside this workflow, MCP services, agent runners, automatic edits and check execution were outside the port.

## Repeat the comparison

From the Nanolize folder in PowerShell, use the installed environment. This refreshes the inspection and results files.

```powershell
& .\.venv\Scripts\python.exe -I -B -X utf8 .\verification\verify.py
```

To build from source, use Rust with the Windows MSVC toolchain and Windows SDK. Close the app before replacing its executable.

```powershell
cargo test --release --locked --manifest-path .\rust\Cargo.toml
cargo clippy --release --locked --manifest-path .\rust\Cargo.toml --all-targets -- -D warnings
cargo build --release --locked --manifest-path .\rust\Cargo.toml
Copy-Item -LiteralPath .\rust\target\release\nanolize-desktop.exe -Destination ..\Nanolize.exe
```

