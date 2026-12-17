# Rewrite a selected functional graph

Use one workflow for both full-scope and smaller-feature editions: select the
functional scope, then independently implement that scope from its graph
contract. The usable core and its dependencies start selected; the editable All features preset selects everything. Changing the percentage never changes
the selected functionality. Keep every selected capability through implementation and repair.

## Separate the roles

The understanding/verifier agent may read the original repository to build a
reviewed functional graph, record public interfaces, and design original checks.
Pin that source revision. Review explicit exclusions and their dependency impact,
then freeze usable checks for every selected source-bearing leaf and a retained
output-comparison contract. All usable retained checks must pass on the original.

Keep original mixed checks. Before capture, declare separate retained-scope
adaptations with `role=adapted`, `adapts`, and explicit `test_nodes`; validate them
against the original. Retired checks remain recorded as out of scope and their
files remain untouched. They do not count as passing tests.

Start a fresh implementing agent whose context and working tree have not seen
original tests, baseline records or Git history. A job lends its author, read-only
for each call under `.nanolize-rewrite/reference/`, the original's source and
resource files of the capabilities that call works on, of those they depend on and
of the ones above them, and never a test: the author consults them, copies no file,
function body, comment or docstring from them (but the docstring examples a check
runs, the docstrings and string constants that the program itself reads when it
runs, and the data files among the lent resources, all of which the index of the
lent files names) and neither imports nor runs them.
The live flow supplies a separate Git authoring workspace and
`.nanolize-rewrite/contract.json` containing the selected semantic contract
and a reference to its frozen `knowledge/` directory. That directory holds an
overview, capability index, declarative behavior contracts, relationships and
provenance. Only selected requirements and global constraints are included;
mixed-scope requirements block execution until reviewed adaptation is explicit.
Runner aliases resolve there and to sanitized feedback, never to the original
baseline or verifier worktree. Do not pass source-reading conversations, the
structure index, its binding report or excerpts taken from them to the author.

By default the author's knowledge is the graph and an external contract: convert the
manifest with `contract-propose` (MCP: `propose_contract`) before planning it. Each
capability then fixes only what users rely on (its `interface`) or states behavior only,
the job designs behavior tests through the contract, and
pure data files are carried unchanged. The conversion writes the public tests of the checks
it leaves out into new test files beside the original ones; commit the paths its report
lists (`recovered_files.commit`, with `recovered_files.command`) on the branch that is
checked out before planning, and plan nothing until that command succeeded. A detailed library is for keeping the original's
structure: build it with `knowledge-build` before freezing the selected plan instead. Use
`knowledge-export` for inspection and `knowledge-query` for bounded retrieval.
The live execution service creates the same package automatically. Start with
the overview/index, then retrieve interfaces, input/output rules, defaults,
boundary behavior and compatibility obligations as needed. Global constraints
are always returned; read the fixed complete files when a query is truncated.
Do not promote unknowns or inferred structural facts to verified behavior.
See [agent knowledge](../../../docs/agent-knowledge.md) for the schema and example.

The author may merge modules, reorganize internals and create a smaller design.
Selected public APIs, resource behavior, errors, ordering and other required
observations remain obligations. The structured `rewrite_policy` applies to
initial authoring and every repair:

- Minimize SOURCE + CONFIGURATION total tokens with the same frozen tokenizer.
  LOC is descriptive; moving logic or metadata into configuration does not remove
  its token cost. New or changed candidate text counts even under documentation,
  test or binary-looking filenames; only unchanged original exclusions remain
  exempt. Share repeated work, deduplicate and vectorize appropriately.
- Remove unnecessary documentation and comments, retaining only the minimum
  needed to avoid likely misunderstanding, functional text and legally required
  licenses/notices.
- Preserve existing callers, accepted inputs, defaults and automatic behavior;
  validation, errors, required outputs, warnings and logging; and original type
  annotations for all mapped interfaces.
- Avoid substantial performance regression on representative workloads. Record
  semantic constraints with evidence and missing facts as unknown; do not claim
  type/performance verification from graph metadata or unrelated passing tests.
- Duplicate legacy implementations are optional once the replacement is checked
  against required old files/calls. Original fixtures remain verifier-owned.
- Never create custom configuration rules, an opcode interpreter or a new DSL
  for shrinking code. Use ordinary code and established configuration mechanisms.

Do not install the original implementation or hide original source in resources
to make the checkout appear smaller.

The verifier integrates authored files into the candidate, preserves original
tests and frozen inputs, and compares with the same selected ORIGINAL baseline.
Return bounded classifications to the author; raw tracebacks and expected-output
dumps can reveal tests. Keep scope, original checks and total budget
fixed throughout bounded repairs. Standalone verification and report entrypoints
also repair by default in an isolated candidate branch, without changing the
caller's checkout. Require the frozen contract and selected semantic knowledge;
missing context is a repair blocker, not permission to read more of the original
than the job lends.
Use `auto_repair=False` / `--no-repair` for explicit evidence-only operation.

## Present and deliver

Always show the functional graph/tree, including for a percentage-only request.
There is no mode picker. Explicit feature controls determine scope; the slider
only changes the final source-plus-configuration token target relative to the
entire original repository, using the frozen tokenizer.
Changing the target must not gray out more features. Before implementation,
original file sizes are evidence rather than predicted rewrite savings.

Live reviews serve a working Submit page on the user's machine only, opened by
the link the receipt gives; with `public=True` they publish it without ChatGPT
sign-in. The owner fixes the repository, runner and commands; whoever opens the
page selects scope and target. A public review allows one new execution by default. Its tunnel has
no configured expiry but depends on its service and host staying online; use a
configured public origin for stable hosting.
Report snapshots remain read-only.

Static export and live Submit use schema 3 with `schema_version`,
`manifest_sha256`, `retain_percent`, `locked` and `excluded`. No `mode` or
commands are accepted.
Old schema-1/2 submissions require a fresh review. Historical frozen evidence
remains historical; never relabel it to make a new job appear verified. A stale
operation contract also requires reloading the review.

Supply explicit installation checks. The Python adapter uses a fresh candidate
environment; missing configuration remains unverified and delivery stays
`completed_with_gaps` without automatic publication. Dependency and build changes
remain review obligations even after installation passes. Verify module origins
so the candidate does not use an old editable install or reference extension.

Report requested and measured token ratios separately from behavior coverage
and descriptive source-line counts.
Preserve skipped cases, coverage gaps, unsupported configurations and unmet
budgets. Do not claim full equivalence from a green suite or reduce scope when a
size target cannot be reached.

This is a workflow boundary on a shared filesystem, not OS-enforced isolation.
Custom runners retain host permissions. Keeping an author to the files it is lent,
and away from the original's tests, with more than that needs a separately isolated
environment; do not claim the default provides it.

See [the complete CLI workflow](../../../docs/graph-rewrite.md) and the
[verification/recovery operations](../../../docs/reliable-workflows.md).

For core selection, `required` means a permanent foundation, never a temporary full-scope request. Review composite entrypoints by user workflow (for example, inference versus training CLI), preserving real dependencies without forcing unrelated commands to remain. `--scope all` explicitly retains the full feature set; changing the code target never changes scope. Only retained behavior is accepted and repaired.
