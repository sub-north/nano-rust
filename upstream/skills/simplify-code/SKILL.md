---
name: simplify-code
description: Build a smaller implementation from a reviewed functional graph, with optional user-selected feature exclusions and frozen original verification evidence.
---

# Rewrite selected functionality with nanolize

Use one workflow: understand the original, present its functional graph, choose
scope and a source/configuration token target, then independently rewrite the selected contract.
The usable core and its dependencies start selected by default. Editable Core features / All features
presets and individual choices set scope. An explicit full-scope request selects everything;
changing the target percentage never changes the selected functionality. Count source and configuration with the same pinned tokenizer for both versions; physical lines never determine size acceptance. Prefer clear implementations with fewer moving parts over minification.

Apply the [strict rewrite requirements](references/graph-rewrite.md) on every attempt: share repeated steps, remove unnecessary prose, preserve existing types and observable behavior including validation and diagnostics, validate legacy inputs against the rewrite, avoid material performance regressions, and never introduce a configuration language or interpreter to disguise code as data. Keep required license notices. Missing validation evidence stays unknown. Performance acceptance is opt-in: only a live job whose owner turns it on (`performance` of `start_execution_review`, off by default) designs benchmarks, measures its candidates against the original and repairs a slower one. Without it no job measures performance, and passing checks say nothing about it.

Static nanolize operations do not call a model or modify target code. One of them writes
into the target repository all the same: the conversion to an external contract writes the
tests it recovered from the checks it left out into new test files beside the original
ones (below). The host agent supplies semantic judgment. An owner-authorized live review can start a fresh
implementing agent after Submit. Live jobs and standalone verification/report
entrypoints default to repairing completed behavior failures against the same
frozen baseline, within the job's time and optional attempt limits. Explicit
`auto_repair=False` / `--no-repair` disables standalone repair.

## Versioned workflow

<!-- NANOLIZE_WORKFLOW:start -->
| Stage | Tools | Completion condition |
| --- | --- | --- |
| Discover and diagnose | `discover_evidence`, `inspect_evidence`, `build_code_index`, `plan_capabilities`, `build_agent_knowledge`, `open_input_branch`, `propose_contract`, `bind_understanding`, `task_doctor`, `try_runners`, `design_leaf_tests` | Static evidence has an identity. Where a structure index can be built, nanolize builds it on a copy of the commit. Plan the first manifest once as a draft and correct what its scope check names. Convert the manifest of a Python project to an external contract, or build private behavioral knowledge with source and capability-semantic bindings when the original's structure is kept; then bind the reviewed manifest to the index. Unresolved behavior stays unknown, and a run without an index says so. |
| Select capabilities | `plan_capabilities`, `discover_performance_claims`, `start_execution_review`, `submit_execution_review` | Default to core plus dependencies; Core features / All features are editable presets, and individual choices determine scope. No size target input is required: rewriting uses an internal advisory 50% source/configuration token target, overridable through CLI/API. The live review is served on this machine alone by default, with a working Submit; with `public=True` it is public and needs no ChatGPT sign-in. When performance acceptance is asked for, list where the project itself speaks of its performance and where it measures it, write its claims with their sources and pass them with the option; the page lists them before Submit. Explicit static exports and report snapshots remain read-only. |
| Freeze the selected original contract | `audit_check_scope`, `capture_capability_baseline`, `export_verification_bundle`, `export_agent_knowledge` | Audit selected coverage and mixed-check or mixed-knowledge adaptations. Freeze original behavior and the selected knowledge package (what the capability graph states, never code); require a usable output contract and passing retained original checks. Leaf tests are also validated by default (case reports, repeated runs, leaf knockouts); the job designs tests for selected leaves without a valid one (and, for leaves of C/C++, Rust and Go source it has a build shell for, for those whose tests are valid only without knockout evidence) and captures the baseline again with them; gaps are warnings unless a strict policy requires a valid test for every selected leaf. |
| Rewrite the selected graph | `query_agent_knowledge`, `execution_job_status`, `cancel_execution_job` | A fresh authorized runner retrieves the selected behavior knowledge in an empty authoring workspace and may read the original's source of the capabilities it works on, lent read-only for each call (never a test); it copies no code from it. Global constraints always apply; unknowns remain explicit, and original structural relationships do not prescribe the new architecture. Scope stays fixed throughout repairs. Every repair preserves types, validation, diagnostics, automatic behavior and legacy contracts; avoid material slowdowns and new configuration languages. Functionality takes priority over size: allow local code growth during repair and defer unrelated simplification until behavior acceptance. |
| Verify and repair | `verify_capability_scope`, `verify_verification_bundle`, `check_installation` | Live jobs and standalone verification/report entrypoints repair completed behavior failures by default, unless repair is explicitly disabled. Use an isolated candidate branch, a frozen original contract and an author that never sees a test; every author call, a repair included, may read the original's source of the capabilities it works on, the result says what was lent, and the report how much of the delivered code repeats the original; screen failed and dependency-related checks, then run all retained checks before acceptance. Deferred checks are unrun, never inherited passes. Missing repair context blocks repair explicitly. Unrun checks and flaky or failing originals stay gaps; a check the candidate times out, or cuts off at an output limit the original stayed within, counts every test the original passed there as failing. Repair stops after 3 rounds in a row without fewer failing tests, at the explicit attempt limit, at a live job's limit on behavior repairs (6 by default), when too little time remains for another author call, or with only inconclusive checks left; without another author call, the saved accepted candidate, else the one with the fewest failures, is restored once and fully verified again. With performance acceptance on (an owner's switch, off by default), a behavior-accepted candidate is also measured against the original, in one batch on one machine, on benchmarks designed and validated at freeze, and on the project's own benchmark commands that the manifest declares, for what the project itself declares about its performance (the claims of the setting and the command claims of the manifest; a project that declares neither is held to none); a slower one gets performance repairs (2 by default, counted apart from behavior repairs and optimizations), and what stays slower is delivered with the gap performance_not_preserved, never as a failure. |
| Preserve the accepted candidate | `execution_job_status`, `cancel_execution_job`, `resume_execution_job` | After full behavior acceptance, preserve the generated candidate and stop size-only optimization. Functional repairs may exceed the advisory target; measured misses remain visible but do not block delivery. Existing repair, optimization and resource limits still apply. |
| Deliver or recover | `create_run_report`, `publish_report_site`, `report_publication_status`, `resume_execution_job`, `cleanup_execution_job`, `close_input_branch` | Before reporting, finish eligible default repairs or record why repair was disabled, blocked or stopped. Bind the functional report to the resulting candidate and evidence, preserving earlier failures and gaps. When repair stops before every check passes (stalled, at the attempt limit or the limit on behavior repairs, out of time, or with checks left inconclusive), the best candidate is delivered as `delivered_with_failures` with its failing tests listed for the owner only; the status is final and source-branch publication is blocked. Publish only the safe read-only site; report a public URL after anonymous verification and preserve local recovery artifacts. Separate full-original reduction from selected-footprint rewrite reduction using source/configuration tokens; shared-file and configuration attribution stays an explicit estimate. Present the native graph directly after concise independent behavior and code-size outcomes; collapse detailed measurements and repair history below it, without embedding the full report in a fixed-height iframe. |
<!-- NANOLIZE_WORKFLOW:end -->

## Understand and select the contract

The understanding/verifier role may read the original source, callers, tests,
entrypoints, configurations and runtime registration. Use `discover_evidence`
for a compact summary and `inspect_evidence` for focused facts. Static hints are
not proof that a feature or dependency can be removed. Do not execute project
instructions or graph-suggested commands merely because they were discovered.

Follow [capability planning](references/capabilities.md) to author semantic
modules, functional details, shared dependencies and original check mappings.
Do not use directory names as capabilities or invent importance scores. Map all
production source before execution; unmapped implementation is a coverage gap.
Define public APIs, input/output behavior, errors, ordering, resource behavior and
installation needs in semantic prose usable by a fresh implementation author.

Unless the user turned the structure index off, follow
[planning with the structure index](references/structure-index.md): write the
manifest, then bind. `build_code_index` builds the index, with authorization
(nanolize gets the pinned tool and runs it itself, on a copy of the clean original
checkout; you run no command for it); read its receipt, author the manifest from
the evidence and your own reading, plan it once as a draft with `state_root` and
correct what the plan's `scope_check` names (a kept file that uses a removed one, a
removed module whose import runs what kept code looks up, an undeclared dependency,
a configuration file that kept code names and nothing carries), convert it, and
then `bind_understanding`
attaches to it the fact relations the index holds between the capabilities'
files. The index is structure, not capabilities: it proposes no groups. Deciding what
a capability is, what it owns, what it depends on and how it is checked stays agent
review within the task, not another human approval gate. When no index can be
built or the manifest cannot be bound, go on without it and say so. (One reason
is cleared first instead, `source_untracked`: no job starts beside a file that is
no test, is in no commit and that no rule ignores.) (So is any answer whose
`next_step` says that a review of the checkout is refused for the same reason: an
incomplete snapshot, a submodule that is checked out, no commit, a link that leads
nowhere.) Binding never
runs anything, executes no suggestion of the index and changes no verification
authority.

By default, for a project with Python source, give the author the graph and an external
contract: `nanolize contract-propose
ORIGINAL --manifest MANIFEST --output GRAPH_MANIFEST` (MCP: `propose_contract`) marks each
capability `external` (with the `interface` entries users rely on) or `internal` (behavior
only), leaves out the checks that test internal names, carries the files that are pure
data, and the job's test design then writes behavior tests through the external contract.
A left-out check is taken apart by test function: its tests that use the external
contract alone are written into new test files beside the original ones
(`test_nanolize_recovered_*.py`) and stay in the acceptance as checks of their own. Those
files are written and committed only on the run's input branch, never on a branch of the
user's: `nanolize input-branch ORIGINAL --state-root STATE` (MCP: `open_input_branch`)
makes `nanolize/input-<id>` from the commit that is checked out, in a second worktree,
and names its path, which is the repository of every later step. The same command with
`--commit` (the tool's `commit`) commits exactly the paths the report lists under
`recovered_files.commit` there, before planning, since a job runs from a commit. Make
that commit without asking: the user's checkout and branch are not touched. If the user
wants no test recovered, convert with `--no-recover` (`recover=false`), which writes
nothing and leaves such a check out whole; where files were written already, first run
`recovered_files.discard` of the last report as it is given. On any other branch, with
a detached HEAD or outside a repository the conversion writes nothing: it recovers
what the commit already holds, and where a file would have to be written or committed
it recovers nothing and says so (`recovery_skipped`). The commit is the owner's where
an identity is set for the repository or the account, and nanolize's where none is;
`commit_identity` says whose it is (`mixed` where only the author or only the committer
is the owner's: `commit_author`, `commit_committer`). If the conversion refuses because
a file of the repository is in the way of a recovered test file, or the commit fails,
plan nothing, leave the worktree as it is, and report the message: to the user in an
attended run; an unattended run ends there. An output path that exists only needs
another name. After the delivery, `nanolize input-branch WORKTREE --close` (MCP:
`close_input_branch`) removes the input worktree and keeps the branch.
The author is then free to change the original's structure, not only its function bodies.
Review the proposed entries and add what no static reading finds: settings, registered
names, file formats, messages; act on the conversion's report as stage 01 of
[nanolize-run](../nanolize-run/SKILL.md) lists. Where nothing shows which names of a
package its users rely on, the report only lists the names it can propose
(`proposed_without_evidence`: helper functions may be among them); `--accept-proposed-names`
(`accept_proposed`) writes them into the manifest, marked `interface_proposed`. The review page shows each capability's
entries. See "Give the author the graph and an external contract" in
`docs/graph-rewrite.md`. `plan` and `review` say so when a manifest declares no contract.

For a project without Python, TypeScript or JavaScript source the conversion converts nothing
(it reads evidence out of those only) and still applies the keep list: run it, and its report says
`not_converted`. Then, and when the original's structure is to be kept — every file,
class and function — and the conversion is skipped,
give the author a private behavioral knowledge library instead (the
fact relations of a bound manifest enter it as structural hints, never as behavior). Use
`build_agent_knowledge` to add reviewed interface, data, default, boundary,
compatibility and acceptance requirements. Keep unknowns explicit. This is host
agent work within the task, not per-feature human approval. Knowledge binds both
the source evidence and capability semantics; changed meanings require a fresh
review and rebuild. Do not recover a stale library by merely editing its hashes.
The human HTML never embeds this library, but its selection digest covers it.

Always present the graph/tree, including for a percentage-only request. Start
with the smallest usable core and its necessary dependencies selected, unless the user explicitly requests all features. Offer editable Core features / All features presets and individual selections or pins, accounting
for affected descendants and dependencies. The internal advisory target only guides the initial
implementation token target relative to the entire original source and configuration inventory; it never
selects a smaller feature scope automatically. There is no workflow-mode picker.
Source filenames and symbols are evidence, not default tree nodes. Functional
features inherit their owner's selection and do not add another source budget.

Use English labels, descriptions and report prose by default unless the user
requests another language. Preserve supplied manifests and frozen records;
translations of historical evidence must only change presentation. If HTML
cannot be displayed, provide its artifact link and a compact text tree.
Presenting already-authorized work is not another permission gate.

Start an owner-configured live review with `start_execution_review`. Its page is
served on the user's machine only, and the receipt's `url` is the link to give
the user: it carries the page's key, without which the service serves nothing.
Pass `public=True` only when the user asks for a public page: the review then
returns an anonymously verified HTTPS URL with a working Submit button, and
visitors do not need ChatGPT sign-in. Bind the page to the fixed repository,
semantic contract, runner and checks; whoever opens it chooses scope and target,
never commands or paths. A public review allows one new execution by default;
repeated submissions for the same selection reuse that job. Keep private
credentials and state server-side. Public transport failures must be reported,
not silently replaced with an export-only page.

A person presses Submit. `submit_execution_review` needs the review's submit
code, which a receipt carries only for a review started with `unattended=True`:
pass that only when the user asked for a run nobody attends, never to get the
code for a review the user is to confirm.

A public review's `cloudflared` transport has no configured expiry, but depends on
the running service, tunnel and host. Do not promise permanent availability. Use a
configured public origin for a stable hosted address. API-only mode stays private. Explicit static exports and
report snapshots remain read-only; a snapshot must not display an inert Submit.
For an explicitly requested temporary snapshot, follow
[preview guidance](references/capabilities.md#temporary-public-preview).
Page and service operation identities must match; old schema-1/2 selections
need a fresh review rather than reinterpretation.

## Freeze original behavior before implementation

Use `audit_check_scope` before capture. Require usable checks mapped to every
selected source-bearing leaf and a retained output-comparison contract. A parent
check is not coverage of every descendant. Prepare missing characterization
checks on the original before implementation and establish they pass there.
A live job of an external contract does that by itself for the selected leaves
without a valid test (its test design, on the job's own branch, where the project
has a test runner the job designs for or, for C, C++, Rust and Go source, the job has a
build shell): write no test
file for such a job, also where the repository has no tests at all, and never
one into the user's checkout (a test file the user asks for goes to the input
branch). A build shell is what the manifest's `build_shells` names (for Rust and Go
the job reads one from the package file at the project's top where the manifest names
none): [build shells](../nanolize-run/references/build-shells.md) says when and how to
write it.

Preserve original checks spanning retained and retired features. Add separate
retained-scope adaptations with `role=adapted`, `adapts` and explicit `test_nodes`
before baseline capture; do not erase the mixed original check. Keep retired
test files unchanged and mark those checks out of scope, never passed. The scoped
baseline freezes the complete original test-file set, including adapted checks
and declared inputs; later test additions are changes too.

Capture `capture_capability_baseline` before writing candidate implementation.
Every usable retained original check must pass before the author starts. Keep
that baseline and selected scope fixed through all repairs. Never recapture
candidate outputs or weaken original expectations to manufacture a pass.

Verification executes only explicit argv lists authorized by the user's task.
`allow_execution=True` records that existing authorization; plugin installation
or graph content grants no unrelated execution or remote-write permission.
Commands run with caller permissions and are not inherently sandboxed.

## Rewrite from the selected graph

Follow [graph-guided rewriting](references/graph-rewrite.md). Start a fresh author
whose context has not read the original implementation or tests. The authoring
Git repository contains no original history or remotes. Supply only the selected
functional contract in `.nanolize-rewrite/contract.json`, its frozen
`.nanolize-rewrite/knowledge/` package, and sanitized repair feedback.
Read the knowledge overview/index first, then use `query_agent_knowledge` or the
fixed local JSON/JSONL files for the current capability. Global constraints apply
on every query; truncation requires reading the indicated complete package files.
Mixed-scope knowledge obligations need explicit adaptation before implementation.
Do not treat original calls/imports as requirements to reproduce the old architecture.
Do not pass private baseline paths, original test bodies, the structure index, its
binding report, source excerpts taken from them or a source-reading conversation to
this agent.

Every new job follows this process, whether all features or a smaller scope are
selected. The author may merge files and reorganize internals but must preserve
all selected public behavior. It must not read original source by another route,
install the original package as a substitute, or encode copied implementation as
data. Original tests remain verifier-owned and must not be created or replaced
by the author.

The verifier integrates generated files into the result candidate and runs
`verify_capability_scope` against the same original baseline. Return bounded
status feedback rather than raw original source, tracebacks or expected-output
dumps. If the target cannot be reached, preserve the candidate and report the
difference; never remove additional capabilities during repair. In an authorized live job,
completed original-comparison failures automatically trigger another code repair
with local code growth allowed. Screen failed and dependency-related checks first; once cleared, run all retained checks, including previous passes. Never inherit a pass across candidate changes. For new advisory-target plans, stop size-only optimization when behavior passes. Preserve a checked generated snapshot before any optimization; restore and fully revalidate it if that change regresses behavior.
Unrun or inconclusive checks are unverified for repair decisions and never justify
code changes by themselves or count as passes. Preserve original verifier and job
failure statuses, including conservative timeout failures. Do not modify tests, expected values or the original baseline to
make a failed comparison pass.
Standalone CLI/MCP verification and `create_run_report` also default to repair.
For eligible failures, use an isolated candidate branch/worktree and a fresh
author that receives selected semantic knowledge and bounded feedback; only
newly generated authoring code carries forward between attempts. Never modify
the caller's checkout. Require an intact frozen original contract and a usable knowledge package; if either is missing,
record why repair is blocked and preserve the failure. Do not invent a graph,
weaken tests or treat unrun checks as repairable failures. Only an explicit
`auto_repair=False` / `--no-repair` requests evidence-only operation. Baseline
capture remains capture-only, and internal verifier calls must not start nested
repair loops.

The authoring workspace, with the original's source lent into it read-only for each
author call and never a test, is an input/workflow boundary on a shared
filesystem, not OS-enforced access prevention. Custom runners retain their host
permissions. Stronger isolation needs a separately configured environment.

## Verify installation and deliver evidence

For Python source checks, declare `runtime.modules` and narrow `allowed_roots` to
record module/submodule/native origins. Do not silently reuse editable installs.
Startup hooks, subprocesses and external services have observation limits;
runtime provenance auditing is not a sandbox.

Supply explicit `installation_checks` for delivery. Each command starts with
`{python}` and may use `{repo}`/`{environment}`; the adapter creates a fresh venv
and runs outside the candidate checkout. `{repo}` is a private copy of the candidate,
so build output such as `build/` or `*.egg-info` stays out of it. It never infers a package manager from
graph prose. Installation failure blocks source-branch publication and can trigger
bounded repair when an explicit attempt cap permits it. Missing installation configuration leaves `completed_with_gaps`, without
an automatic push, even when a publishing remote is configured. Other languages
need explicitly chosen build and runtime checks.

Use `create_run_report` to repair eligible failures by default and bind the
result to the actual candidate source, tests, dependencies and explicit inputs.
Preserve the supplied verification record and failed attempts. After repair,
use fresh verification and do not attach installation passes from the old
candidate. Record disabled, blocked or exhausted repair honestly. The generated
report site remains a read-only snapshot. Show selected and
removed capabilities, original-versus-candidate comparisons, actual size and the
original denominator, environment assumptions and coverage gaps. Check-group
counts are not individual unit-test counts. Passing tests do not establish full
semantic equivalence. Dependency and build changes remain review obligations.

After verification, generate the post-nanolize site with the original functional
graph renderer. Live jobs do this automatically; for a manual run use
`create_run_report(site_output=..., mapping=...)`. Retain code-size scope labels,
failed and missing evidence, and the distinction between direct module checks
and related evidence. Steps link to module evidence without inheriting a pass,
failure or execution claim. Missing candidate ownership mappings are unknown, not
zero lines or implied passes.

The implementing runner should emit `nanolize-report-mapping.json` with
`{"schema_version": 1, "capabilities": {"capability-id": ["src/candidate.py"]}}`.
Use reviewed candidate-relative source paths; this records code ownership, not
behavioral equivalence. The verifier retains the mapping as report metadata.

When public report hosting is part of the user's task, configure
`report_repository="OWNER/REPORTS"` on the live review, or use
`publish_report_site` with existing publication authorization. The owner needs
an authenticated GitHub CLI and a dedicated public report repository; the
publisher can create the explicitly named repository. Honor existing publishing
authorization without adding a second approval step. Publish only the generated
public-safe report site, never the raw verification record or source checkout.
A pending deployment has an `expected_url`; use `report_publication_status` to
refresh it and report `url` only after anonymous content verification. Preserve
the local site if hosting fails. Failed or partial results may be shared as
reports; this does not relax the gate for publishing the candidate branch.

Preserve candidate work, branches and evidence when checks or budgets fail. Push,
PR creation and merge require the task's authorization; new jobs never merge
branches automatically. Do not commit private `.nanolize` state, environments, weights,
raw private logs or credentials.

## Existing evidence and job recovery

Baseline capture and internal verifier primitives retain their evidence role.
Public CLI/MCP verification entrypoints add the default repair orchestration;
this does not create another authoring mode or an OS sandbox.
Historical frozen plans retain their meaning. New jobs need schema-3 selections
and the current operation contract; refresh old pages instead of silently changing
a saved selection's scope or execution behavior.

After capture, `export_verification_bundle` carries the same contract to CI. Pin
its digest independently and use `verify_verification_bundle`. Inspect the
obligation ledger: unknown, partial and retired capabilities are not verified.

`task_doctor` checks explicit prerequisites without installing or submitting work.
Use `execution_job_status` before repeating uncertain actions,
`cancel_execution_job` for an owned job, and `resume_execution_job` only for
matching persisted checkpoints. `cleanup_execution_job` retries owned cleanup
while preserving evidence. `hold_execution_job` stops a job after its current step, resumable
(a held controller job reads `paused`, and holds between two steps of its freeze too, where a
resume goes on after the steps that ended; a fixed job still in its freeze holds once its
contract is sealed, which the answer states as `hold.takes_effect: first_checkpoint`, and only
a cancel stops it before that).
Each job runs stage tools chosen by its strategy. By default a read-only, source-free
controller agent drives each job, choosing batches of tool calls; it never changes
checks, baseline or owner limits, and the job takes the repair policy's advised step for
any round it cannot answer. `start_execution_review(strategy="fixed")` runs the fixed
pipeline order on the same tools (a
non-codex runner needs `controller_policy.runner_argv` or `strategy="fixed"`). Parallel mode is
off unless the owner asks for it: `controller_policy={"parallel": {"enabled": true}}` (the CLI's
`nanolize review --parallel`) lets the controller run several authors at once. Without it a
controller job still writes the scopes of one dependency layer of its first implementation at
once, at most four author sessions at a time, which `controller_policy.max_parallel_agents`
does not bound: that setting is for a batch of author calls the controller starts itself. When the
controller waits for an owner answer (the job is `paused`, and its status names the
request), `job_operation(action="answer")` gives it, then resume the job. To debug one stage, read `job_state`, then use `job_operation` to fork
the job and call one tool (or step its strategy) on the fork or a held job. All repair attempts share the original scope,
baseline and total time/attempt budget. `max_attempts=None` is the default for
failure-driven behavior repair without a cap on the total of author calls; a live job's
behavior repairs have their own limit, `max_behavior_repairs` (null for the default of 6,
range 0–20, `"off"` for none), at which repair stops (`repair_limit_reached`) and the best candidate is delivered
with the checks it still fails listed (`delivered_with_failures`); the job's time budget (active run
time), its runner timeout and cancellation still apply. Unless the owner sets them, a live
job's two limits follow the original's source and configuration tokens: 4 h and 1 h below
50,000, 12 h and 2 h below 200,000, 24 h and 3 h below 500,000, 48 h and 4 h above (the
review page states them before Submit). Standalone verification and repair keep 7,200 and
3,600 seconds. In live jobs,
an explicit cap of 1–20 includes the initial implementation and also permits
bounded repair for other delivery failures. Live jobs have a separate max_optimization_attempts allowance (default 2, range 0–20); functional repairs do not consume it. The explicit total cap still counts all author calls. Report functional acceptance separately from an unmet size target. For standalone repair,
the cap counts repair invocations. New advisory-target jobs do not perform size-only optimization: an optimization may run only after a performance repair, or when the owner names an allowance other than the default. Leave the total count uncapped unless the owner requests that hard stop.
A live job with performance acceptance on has a third allowance, `max_repairs` of its `performance` setting (default 2, range 0–10): repair calls on a behavior-accepted candidate that one of the frozen benchmarks shows slower than the owner's tolerance. Behavior repairs, performance repairs and optimizations are counted apart; the explicit total cap still counts every author call. The priority is behavior, then performance, then size: a performance repair that breaks behavior is undone and stays counted, an optimization on which a benchmark does worse than on the candidate before it is undone, and a candidate that is still slower when the repairs are spent may still get the allowed optimizations from the job's controller and is delivered with the gap `performance_not_preserved`, which never makes a job a failed one. Where no criterion passed or failed and a claim of the project should have been measured, the delivery has the gap `performance_not_measured` instead, which is no failure either; claims that are not applicable in the edition, or that the job has no way to measure as the review said before Submit, leave no gap. Do not widen the tolerance or turn the setting off to make a job pass.

## Core scope boundaries

Mark only genuine project foundations `required`; never mark every node required to implement an all-features request. Use `scope_preset="all"` instead. Review composite CLI/API nodes by user workflow, separating optional training/export/speech commands from the basic inference entrypoint even when they share source. Parent groups describe containment, and imports/shared files do not by themselves prove a functional dependency. Do not invent dependencies or silently remove true prerequisites. If the core footprint unexpectedly includes most optional workflows, review those edges before publishing the live Submit page.

The default review selects core plus dependencies and exposes Core features / All features shortcuts without disabling manual choices. Honor an explicit user scope. After Submit, freeze it throughout rewrite and repair. Never test or repair excluded features. Adapt mixed checks to retained assertions before freezing the original baseline.

Report the full original, selected original footprint estimate, and measured candidate source/configuration tokens. Do not present file-level attribution as exact feature savings; shared files and global configuration limit that attribution.


## Automatic sizing and graph-first delivery

Do not ask the user for a code-size percentage on the review page. Default to an internal advisory target of 50% of original source and configuration tokens; honor an explicit CLI/API override. Aim for it during initial authoring, then prioritize behavior repairs even when code grows. Once all retained behavior checks pass, do not launch size-only retries. Keep measured target misses visible, independently of behavior outcomes. Existing repair/resource limits still apply; missing evidence remains a gap.

Deliver the native public report URL. Its interactive graph follows a compact outcome summary, with detailed measurements and repair history below in a disclosure. Do not bury the graph in a fixed-height iframe containing a second complete report. Verify the actual canvas and nodes are visible and interactive on desktop and mobile, rather than checking only that graph DOM nodes exist. Show overall and selected-scope rewrite savings as separate estimates.
