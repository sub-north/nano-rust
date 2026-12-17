# Functional reports after nanolize

After candidate verification completes, nanolize generates a static report using the
same functional graph and tree as planning. It adds before/after source counts,
compression, verification status and evidence without changing graph structure.
A failed or partial outcome remains visible; a report is not a claim of complete
behavioral equivalence.

## Generate and publish automatically

Keep the normal reviewed capability manifest, authorized runner and verification
configuration. Add a dedicated report repository when starting the live review:

```bash
nanolize review /path/to/original --capabilities /path/to/capabilities.json \
  --state-root /path/to/private-state --base-ref HEAD \
  --installation-checks /path/to/install-checks.json \
  --report-repository OWNER/REPORTS --allow-execution --json
```

The owner needs Git, an installed GitHub CLI and an authenticated `gh` account
with access to create or update the named repository and its Pages settings.
`--report-repository` authorizes publishing the generated report. If the named
repository does not exist, nanolize creates it as public. An existing private
repository is refused; its visibility is never changed. The default publication
branch is `gh-pages`; use `--report-branch` to choose another.

Each report receives an immutable directory within that repository. Earlier
reports remain available, and retrying the same report reuses its directory.
An existing conflicting Pages configuration or different content at the same
prefix is not overwritten. Use a dedicated reporting repository.

Without `--report-repository`, the report is generated locally and no hosting is
attempted. Report hosting is independent of `--publish-remote`, which controls
candidate source-branch pushes and retains its existing verification gates.
Failed or partial verification may therefore produce a public report without
publishing the candidate branch.

## Map the rewritten source

The authoring runner emits `nanolize-report-mapping.json` alongside its implementation:

```json
{
  "schema_version": 1,
  "capabilities": {
    "training": ["src/package/training.py", "src/package/state.py"],
    "checkpointing": ["src/package/state.py"]
  }
}
```

Keys are capability IDs from the reviewed graph; values are candidate-relative
source paths. Shared files may appear in multiple capabilities. The verifier
keeps this mapping as report metadata rather than product source. For manual
reports, pass the same JSON through `--mapping`.

A job saves the mapping as it holds for the candidate. A file the author wrote
and mapped that integration left out of the candidate (a file other tools run
or obey, such as `.devcontainer/devcontainer.json` or a CI workflow) leaves the
saved mapping, and the job's private `report-mapping.json` names it under
`left_out`. A path that no draft holds stays in the mapping, and the report is
refused for it as for any mapping that names a file the candidate does not have.

A mapping records code ownership, not semantic equivalence. Missing mappings
stay unknown instead of becoming zero lines. Module source counts use unique
mapped files within each node; shared code means different nodes cannot be
summed. The overall source count is independently deduplicated. Steps clearly
link to their owning module's evidence without inheriting a pass, failure or
execution claim.

## Generate or publish an existing result

`report` and MCP `create_run_report` default to repairing completed behavior
failures before rendering. No extra execution flag is required for `report`;
`--no-repair` or MCP `auto_repair=False` explicitly disables repair. This uses the
same fixed original contract as standalone verification; missing semantic or
frozen context blocks repair with a reason. Resource gaps, skipped checks and
timeouts remain unverified and do not cause code changes. See
[standalone repair](reliable-workflows.md#standalone-verification-and-report-repair).

Use a new output directory and records bound to the current candidate:

```bash
nanolize report /path/to/candidate --verification /path/to/verification.json \
  --installation /path/to/installation.json \
  --mapping /path/to/candidate-mapping.json \
  --site /path/to/new-report-site --output /path/to/run-report.json --json

nanolize report-publish /path/to/new-report-site --repository OWNER/REPORTS \
  --allow-publication --output /path/to/publication.json --json

nanolize report-status /path/to/publication.json \
  --output /path/to/publication-checked.json --json
```

The initial record must match the source, revision, frozen tests and declared
inputs before repair starts. A repair creates an isolated result branch, keeps
the caller's checkout and original failure record, and reruns every retained
check. The report binds to the resulting verified candidate. Old installation
evidence cannot be attached to changed source; rerun its explicit recipe or
keep the absence visible. A blocked or exhausted repair retains the real failures
and gaps instead of manufacturing a successful report.

For an unchanged historical candidate, add `--no-repair` to render its saved
evidence without invoking a runner. Optional repair controls are
`--repair-runner runner.json`, `--repair-state-root`, `--max-attempts`,
`--job-timeout` (default 7,200 seconds) and `--runner-timeout` (default 3,600 seconds);
there is no default attempt-count cap.

Omit `--installation` when it was not run; the absence stays visible. The MCP
interfaces are `create_run_report(site_output=..., mapping=...)`,
`publish_report_site` and `report_publication_status`.

The generated site contains public presentation data and summarized evidence,
not the original source checkout, raw verification logs, private paths, command
arguments or credentials. `nanolize-report-site.json` lists the exact publishable
files and hashes. Hosting refuses modified assets and uploads only that list.
The original private evidence remains local. This is a read-only report snapshot:
it does not display a Submit button or execute work when someone opens it. The
selection page is the separate live `review` service, local unless it is
started with `--public`.

## Read publication status

`pending` means deployment has not yet been verified. It may include an
`expected_url`; that field is not a working-link claim. It says what it waits
for in `reason`: `github_pages_not_enabled`, `github_pages_address_unknown`,
`github_pages_site_not_public`, `github_pages_build_not_finished`,
`github_pages_latest_build_failed` (the newest build failed and is of another
commit) or `report_not_served_at_expected_url` (the address answers with
something else, or not over HTTPS yet). A site GitHub reports as `http://`, as
it does for a new project site of an account with its own domain, is checked
over HTTPS all the same. `failed` has a `reason` too. `published` includes
`url` only after GitHub reports a completed build and an anonymous HTTPS fetch
matches the generated report. Job-status queries can refresh pending hosting;
`report-status` provides the same read-only check for saved receipts.

Hosting failure does not remove the local site or turn failed checks into
passes. The report preserves selected and retired capabilities, verification
gaps, installation status and the source revision. Check-group counts describe
the supplied checks, not the number of original unit-test cases.


## Graph-first presentation

The report is a single native page: independent behavior and measured code-size outcomes, followed immediately by the interactive capability graph. Detailed size attribution and repair history are in the disclosure below the graph. Use the report URL directly rather than nesting its full document in a fixed-height iframe. Verify initial canvas visibility, node interaction, zoom and fullscreen on desktop and mobile. The code target is advisory for new plans: report an unmet target honestly without replacing a passed behavior verdict or triggering size-only repair.

For a job whose owner turned performance acceptance on, and only for such a job, the report's data also holds `summary.performance` (the same object is its `performance`): how many designed benchmarks were criteria, how those came out against the original on the delivered code, where they were measured, for how many of them the processor time decided (`by_processor_time`: on that machine the seconds of equal code varied more than the tolerance, and such a benchmark does not hold the delivered code to the time it waits) and how many performance repairs were used. The disclosure below the graph says this in a paragraph, and a capability's verification tab gives the counts of its own benchmarks (`performance` on its node). These are numbers and status words; no benchmark's file, function or sentence is published. A delivery that did not hold the original's performance says so there as a gap, never as a failure.
