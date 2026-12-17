# Capability planning and scoped verification

Use this planning step for every graph-based rewrite, whether the user keeps all
capabilities or explicitly selects a smaller feature edition. Planning chooses
functional scope; the implementation always follows
[the rewrite workflow](graph-rewrite.md). A target percentage or HTML
selection never authorizes removing further features after submission.

## Author the semantic map

Call `discover_capabilities(path)` for read-only inventory and test evidence. For a large repository of TypeScript or JavaScript pass `output`, a new `.json` file outside the repository (in the working root), and read the lists from that file: the answer then names the file (`output_path`), counts each list (`summary`) and leaves the lists out (`left_out`). Without `output`, an answer that has `cut` lists only the first 1000 import rows and import risks of TypeScript and JavaScript files and says how many there are; every other list is whole. Read
the README, entry points, configuration, registration, representative callers,
implementation, and original tests. The host agent decides what each capability
means. nanolize does not infer complete semantics, import target modules, or call an LLM.

Use a tree of user-recognizable workflows, with implementation details only where
they explain dependencies or scope. Add cross-dependencies for shared mechanisms
and runtime registration. File paths must identify actual implementations; a
capability label alone does not establish ownership. Explain uncertain mappings
and coverage rather than hiding them under a size target.

The manifest has `schema_version: 1`, `name`, `goal`, `capabilities`, and `checks`.
Each capability has:

- `id`, `label`, and `parent` (`null` for a root).
- `required` for the core the user needs, plus an optional `description`.
- `paths`: repository-relative file or directory selectors, without globs or
  traversal. Files may be shared across nodes and count only once.
- `depends_on`: other capability IDs, including runtime-derived dependencies.
- `evidence`: repository-relative locations supporting the mapping.

Each check supplies the existing baseline fields (`name`, `argv`, `compare`,
`timeout`, optional `inputs` and `stdin`), plus `capabilities` and `role`.
`capabilities: []` means the check always applies. `role` is `original`, `adapted`,
or `contract`; distinguish existing evidence from newly supplied contracts.

See the [runnable manifest](../../../examples/capability_project/capabilities.json)
for a required counting workflow, optional reporting workflow, shared dependency,
and three original check groups. The example runner substitutes its interpreter
into the check argv; real projects need their own environment and commands.

## Review explicit scope and the independent source/configuration token target

`plan_capabilities(path, manifest, retain_percent=50, locked=None, excluded=None)`
starts with every capability selected. Explicit exclusions remove optional
capabilities, their descendants and affected dependent optional modules. Required
nodes, pins, necessary ancestors and dependencies remain protected. Inspect the
resulting dependency-valid scope before submission. For a real project give the
manifest as a file (`manifest_path`) and have the plan written to one
(`plan_output`): both are too large to pass as arguments, the answer then leaves
the plan's large parts out and names them (`left_out`; read such a part from the
plan file), `summary` counts the capabilities, the files, the checks and what
the plan asks the host to do (checks to adapt, selected capabilities without a
check, warnings: these lists stay in the answer unless they are long), and
`audit_check_scope` and `capture_capability_baseline` take the file as
`plan_path`. The audit answers its status, every issue and counts, without a row
for every import of every test file; `check=NAME` adds the rows of one check.

The percentage sets the desired final implementation size relative to the
**entire original production source inventory**, including native/CUDA source,
comments and blank lines, excluding tests. Shared files count once. Map all
production source before execution; unowned code must not disappear under a
claimed selected scope. The original source associated with a capability is
measurement evidence, not a prediction of how many rewritten lines it needs.

The size target never removes capabilities. Plans are always rewrites of an explicit
scope; saved plans from older versions must be replanned. Rewrite
attainability is unknown until implementation. Report a missed target with the
same frozen scope; do not weaken the core or exclude additional functions.
Deleting tests, minifying or wrapping the original implementation is not an
independent simplification.

Generate a view through `html_output` or CLI `--html`. The graph/tree shows
selected and removed modules, dependencies, required locks, pins, exclusions and
coverage. There is no mode selector. The slider changes only the final source
target. The self-contained local HTML never modifies target code by itself.

New selection JSON uses schema 3 with `schema_version`,
`manifest_sha256`, `retain_percent`, `locked` and `excluded`. Pass it through
CLI `--selection` to recompute the official plan. File lists and commands are
not accepted as selection authority. Old schema-1/2 submissions need a fresh
review, while historical frozen evidence remains readable under its original
planning semantics.

## Temporary public preview

The normal selection workflow uses `start_execution_review`: a live page with a
working Submit, served on the user's machine only and opened by the link the
receipt gives (it carries the page's key). `public=True` publishes the page
without ChatGPT sign-in when the user asks for that. A public review's tunnel has
no fixed TTL, but depends on the running service and host; do not promise
permanent availability.

`share_capability_preview(html_path, ttl_seconds=3600, cloudflared_path=None)` is
a separate tool for explicitly requested temporary static snapshots. Use the
existing sharing authorization without adding another approval gate. It does
not replace the default live review or provide its execution backend.

The input must be a nanolize-generated capability HTML artifact. The public snapshot
removes the repository root, execution commands, and raw check output. Capability
labels, descriptions, and relative file paths can remain visible to anyone with
the URL. The preview serves a single generated page, not the target tree or a
directory listing. Do not substitute a generic directory server or publish a
raw verification report.

`cloudflared` must already be installed or supplied by path. nanolize does not download
it at runtime; if missing, report the actionable installation guidance from the
tool and retain the local HTML fallback. Installation instructions are available
from [Cloudflare](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/).

The default TTL is 3,600 seconds and the maximum is 86,400. Report the returned
URL, preview ID, and expiry only after successful creation. Use
`capability_preview_status(preview_id)` to check the managed preview and
`stop_capability_preview(preview_id)` when the user asks to close it. Access ends
at expiry or manual stop and can fail sooner if the worker or tunnel stops.
[Quick Tunnels provide no uptime guarantee](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).
Do not describe a URL as permanently hosted or promise it remains reachable for
the entire requested TTL.

This explicit snapshot has local JavaScript interactions. Slider, pin and
exclusion changes do not call an agent, execute checks or edit code. It exports
selection JSON; report snapshots remain read-only. For a working Submit, use
the default live review. An optional owner-configured execution portal is also
supported; it validates the originating page's operation-contract digest before
starting the fixed runner. Missing or stale identity cannot be replaced by the
current server identity. Preserve schema-3 explicit scope and target; reject
old schema-1/2 submissions with a refresh instruction.
See the [execution portal example](../../../examples/execution_portal/README.md)
and [execution and verification workflow](../../../docs/reliable-workflows.md).

```bash
nanolize share-preview /tmp/capabilities.html --ttl 3600 --json
nanolize preview-status PREVIEW_ID --json
nanolize preview-stop PREVIEW_ID --json
```

## Freeze before editing and verify the retained scope

Use the original code and reviewed plan with
`capture_capability_baseline(path, plan, allow_execution=True)`. Keep that baseline
fixed throughout the change. Only execute explicitly supplied check commands
already authorized by the user's task. Do not recapture after deleting code or
changing an expectation just to obtain a passing result.

Scoped capture executes only retained check groups. It freezes every original
test file and all declared check inputs, including retired and mixed groups,
without executing those retired or mixed commands.
It also freezes the test-file set: adding or removing a test afterward marks the
scope unverified and prevents running the changed suite. Add characterization or
adapted tests before capture, and establish that their retained checks pass on
the original implementation. This stricter scoped policy does not change the
legacy verifier's separate handling of additional tests.

### Leaf test validity (on by default)

The CLI and MCP baselines and reviews record by default whether each selected leaf's
tests are valid evidence. A `check_validation` policy (`repetitions`, `light_seconds`,
`budget_seconds`, `strict`, `knockout_scope`, `provenance_ref`, `coverage_exemptions`,
`max_workers`, `design`, `runner_argv`, `scenarios` ("designed", "all" or false:
how far test designers also write scenario files, whose output on the original is the
oracle), and `test_template` for a job none of
whose retained checks is a pytest check: the command that runs one designed test file;
set `max_workers` to 1 when checks share ports or files) changes how,
and `false` turns it off:
pytest checks write a case report at run time (other commands can put `{junit_path}` in
their argv), light passing checks repeat,
and each leaf's exclusively owned Python functions are knocked out in a private export
after a pristine control run (while a module is being imported the functions run as
written, whichever module calls them, so the project still imports; called from a test or
a program's entry they raise). An export is a Git repository of its own and is lent what a build left in the checkout:
the native binaries, the links to directories of the project and, in a controller job,
the files, links and directories that the owner's preparation recipes left beside the
source (the baseline records them as `prepared`), so a check that asks Git for its files
or head, imports a built extension or a generated module, or reads data through such a
link, runs there; one that still passes only in the checkout is reported as
`check_not_reproduced_in_export` and is a valid test of no leaf. A valid test maps to the leaf itself, uses no private
target names, passes and repeats on the original, delivers any case report it asks for,
runs its cases and fails by behavior under that knockout; a knockout that only breaks
importing is no evidence, nor is one in which the test runner itself broke before a case
had failed (`knockout_runner_error`) (`import_only_knockout_failure` for one check; a leaf whose
knockout breaks importing for every check is `knockout_breaks_import`: it stays without a
valid test and is named in a finding of its own; a test is still designed for it, once
more only while its own designed files do not break importing too). A leaf with no exclusively owned Python functions cannot be
knocked out, so its tests count without that step and the leaf is warned as
knockout-not-assessable. Each kill is confirmed by one re-run: alone, or, where the job runs
several checks at once (as in parallel mode) and the check observed the same beside others as
alone, beside the other leaves' kills, and alone only where that run does not show the same
failed cases; pairs the budget never
reached are reported as `knockout_not_assessed`, never counted, and a pair whose knockout could not
run (a heavy check, one that does not reproduce in the export, a failed or timed-out control) as
`knockout_not_run`: nothing is known of that test's strength. Owner exemptions also cover leaves
that have no check.
`validity.assignment` shows which leaves each existing test (and case) really depends
on where every check is knocked out against every selected leaf (`knockout_scope`
`all`, the default of a baseline captured by itself: every declared pair before any other).
A job knocks each check out against the leaves it declares (`declared`, a job's default
unless its owner names a scope): whether a leaf has a valid test, what a delivery owes
and what the report says of a leaf read those pairs alone, and the others are most of a
matrix. Under `declared` the assignment covers the declared pairs, no dependency on an
undeclared leaf is reported, and `knockout_breaks_import` means that every check that
declares the leaf failed while importing; `provenance_ref`, by default the
merge-base of HEAD with its upstream branch or `origin/HEAD`, checks that `original`
checks are unchanged upstream files, not inline programs. `leaf_coverage` lists leaves without a valid test; the default policy
only warns, while a strict one stops a job at freeze until each is covered or exempted
with a reason. Parent nodes
are not covered by this policy. While freezing, a job designs structured tests for
selected leaves still without a valid test (policy `design`, on by default: pytest files
for a leaf of Python source, vitest or Jest files for one of TypeScript or JavaScript
source, files of its own language for one of C, C++, Rust or Go source where the job has
a build shell for it), and for the leaves of C, C++, Rust and Go source that it has a
build shell for and whose tests are valid only without knockout evidence (the leaf's own
checks pass, and no knockout of its code can be shown under them, or only the weaker
one, of a product that a preparation builds: such a leaf gets a designer once, and its
own checks keep counting; the same policy turns this design off too), keeping only
valid ones, committed on the job's own branch; it then captures the baseline again, as a
step of its own. A build shell is what the manifest's `build_shells` names (for Rust and
Go the job reads one from the package file at the project's top where the manifest names
none): [build shells](../../nanolize-run/references/build-shells.md) says when and how to
write it. The shell is needed and is not enough for a designer of a leaf's language to be
started: the trial before the review says for which leaves one is
([nanolize-run](../../nanolize-run/SKILL.md), stage 01, step 11:
`designed_tests.compiled`). The template for one pytest file comes from a retained pytest check, the
command for a vitest or Jest file from a retained check that starts that runner.
`design_leaf_tests` does the same by hand for the first kind alone, the selected leaves
without a valid test, on a new `nanolize/contracts-<id>` branch (ask
the user first; a review runs on the checked-out commit, so with consent switch the clean
checkout to that branch). It needs the manifest's knowledge library. No sentence about what
a test checks is written for the author: the author reads the original's source of the
capabilities it works on, and a failing check tells it the check's number, its
capabilities, the error and the values a failed assertion compared, never a test's name.

After independent authoring and verifier-owned integration, call
`verify_capability_scope(path, baseline_path, allow_execution=True)`.
Selected public behavior, interfaces, frozen check files and declared inputs
remain part of the contract. Internal original filenames need not be preserved. Do not delete original tests merely because a feature was
retired. Check assignment determines its status:

| Association | Treatment |
| --- | --- |
| All associated capabilities retained, or no association | Retained check |
| All associated capabilities removed | Retired check, out of scope |
| Mix of retained and removed capabilities | Needs adaptation, not a passing original check. A check the conversion added for the tests it recovered (`test_nanolize_recovered_*.py`) is retired instead: nobody wrote it, so nobody could adapt it, and its tests use what was removed |

Containers with no source files do not need a check of their own. A retained
capability owning source needs eligible mapped evidence or remains unverified.
Adapted checks and new contracts are counted separately from original checks.
Changing frozen verification inputs, losing selected behavior, or failing to
execute sufficient evidence must not become a green result.

Report capability results (`passed`, `regressed`, `unverified`, `out_of_scope`),
check-group totals and outcomes, and requested versus actual source size.
Added production source counts toward the actual candidate budget. A check group
may contain many assertions or test cases; do not present group totals as unit
test counts. A passing retained contract does not restore retired functionality
or prove global semantic equivalence. CLI `scope-verify` succeeds only when
`status` is `checks_passed` and `budget_status` is `met`; report an unmet budget
even if behavior checks pass.

## CLI equivalents

```bash
nanolize discover /path/to/repo --json
nanolize plan /path/to/repo --capabilities capabilities.json --retain 50 \
  --output /tmp/plan.json --html /tmp/capabilities.html --json
nanolize plan /path/to/repo --capabilities capabilities.json \
  --selection /tmp/selection.json --output /tmp/reviewed-plan.json --json
nanolize scope-baseline /path/to/repo --plan /tmp/reviewed-plan.json \
  --allow-execution --json
nanolize scope-verify /path/to/repo --baseline /path/to/scoped-baseline.json \
  --html /tmp/final.html --allow-execution --json
```

Run `python examples/run_capability_demo.py` from the installed nanolize checkout for a
no-model demonstration. It only edits its own newly created temporary project,
keeps all original check files, restores the valid candidate after demonstrating
a regression, and leaves its generated HTML available for review.
