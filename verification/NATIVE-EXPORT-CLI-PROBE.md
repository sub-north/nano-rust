# Pinned knowledge-export CLI and test probe scope

Original: NVlabs/nanolize at `749b983b059d8ccc957b9e717709bb68a011b1b7`;
see `upstream/src/nanolize/cli_workflow.py` (parser, bounded input reader,
dispatch), `cli.py` (rendering and exception handling), `knowledge_operations.py`
(preflight and operation) and `knowledge.py` (compiler and writer).

* `nanolize knowledge-export --plan PATH --output NEW_DIRECTORY [--json]`.
  Both paths are required, with no implicit destination, plan, execution,
  network access or model calls. `--json` selects machine-mode errors;
  both successful renderings are pretty JSON because there is no separate
  human translation of this operation. The result includes the complete
  package, package and index digests, exact six-file digests and both
  absolute output paths. Success is exit 0.
* The reader requires ordinary bounded JSON (32 MiB, strict loading).
  The export operation requires an object. The original checks the new
  destination first (including no pre-existing name or redirected path)
  and refuses paths inside source unless under `.nanolize`. Parents
  must already exist. The compiler must accept the complete frozen
  plan before writing. Nothing in the plan is executed.
* Argument errors go to stderr, exit 2. Operational errors exit 2 as
  compact `{schema_version,error,message[,code]}` on stdout with
  `--json`, otherwise a `nanolize: ` message on stderr. Exact Python
  parser usage, arbitrary I/O and all frozen-plan errors are not part
  of this probe's compatibility claim.
* The original creates the final directory first and writes its six
  exclusive children. The test-only Rust writer stages six checked,
  flushed members in a held ordinary local NTFS parent before exclusive
  rename. It never intentionally exposes incomplete output. This is a
  stricter publication contract, not an exact reproduction of the
  original's failure semantics.

## Scope and running

This Cargo test target uses a separate feature and is never an app
entry point; it has no install or MCP registration. The only input paths
are generated frozen-plan files belonging to the four known public
fixture variants. Selected source roots are bounded to the two pinned
public examples and one runner-owned copy. It independently replays,
validates and compiles fresh source before publication; it does not copy
expected package output into the candidate. Selected destinations are
strictly inside the managed test path. Arbitrary input paths, custom
policies/rich graph plans and output destinations, parser abbreviations,
platforms other than Windows/local NTFS, and model or script execution
are not supported. This isn't power-loss, general crash recovery,
or hostile same-account evidence.

The branch-only Windows workflow builds the test target, generates
pinned receipts before comparison, invokes both actual subprocesses,
compares exit, receipt content, bytes and hashes of all six files, and
reports raw stdout equality separately. It also tests no-overwrite and
compares operational refusal streams, then rebuilds and checks the
unchanged default app. Each named test gate retains raw logs and a
log-derived PNG. The operation is not shipped.
