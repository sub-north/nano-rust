# Job tools, strategies and stage-by-stage debugging

An execution job is a sequence of **job tools**, one per stage step, chosen by a
**strategy**. The same tools run inside a job worker, from the CLI and from MCP, so
debugging one stage means calling its tool, not rerunning the pipeline.

```text
interfaces   cli_workflow (job-*, with control* aliases) · mcp_server (job_state, job_operation, hold_execution_job) · run page
lifecycle    execution.ExecutionController, execution._worker → job_runner.run (owner requests: job_runner.serve)
strategies   strategies/controller.py (default) · strategies/fixed.py (plugin's pipeline order) · strategies/advice.py
tools        job_tools/{freeze,contract,authoring,workspaces,verify,acceptance,decide,deliver,manage,history}.py,
             registry and invoke in job_tools/__init__.py, background operations in job_tools/background.py
memory       controller_memory.py (issues, the handoff and each author call's repair context, rebuilt from the ledger)
state        checkpoint.json + rewrite-progress.json (with the state head) + job records (as in plugin) · operations.jsonl ·
             job_tools/ledger.py (artifacts/, candidates/) · plans/ (one plan per contract) · baselines/ · requests/
worktrees    worktree (the candidate, on the job's branch) · original-worktree (controller jobs: the original)
kernels      plugin's stage code: execution, rewrite, rewrite_stages, capability_verification, baseline_guard
```

Each tool is a thin wrapper: plugin's stage kernel does the work, the wrapper records it.
A domain failure (a check that fails, an integration that is refused) is the tool's result.
Cancellation, an exhausted budget, an integrity error and a bug are raised and handled by the
job lifecycle.

## Tools

The registry holds one tool per name (`job_tools.TOOLS`, `lookup(name)`, `tools()`,
`catalog(state)`), and every job has every tool, with one exception: a tool may say which jobs
have it (`Tool.available`, read through `job_tools.offered`). `compare_performance` belongs to
performance acceptance, which an owner turns on for a job, and it is a tool of the jobs that
hold their candidates to the original's performance (`performance.held`): the option is on and
the project declares performance. A job without that switch reads nothing about it: its
controller is neither shown the tool nor may call it (an answer that names it names an unknown
tool). The same holds for a job whose owner turned the option on for a project that declares no
performance (scope `declared` and no claim): nothing can be measured there, so its agents read
what those of a job without the switch read, and its result says `not_declared`, which is
neither passed nor a gap. The registry, the catalog and a call by hand still know the tool;
called by hand it answers `disabled` on a job without the switch and `not_declared` on a job
whose project declares nothing, and saves nothing in either. Two strategies choose among the
tools:

- `controller` (`strategy="controller"`, the default for new jobs): a source-free agent chooses
  every call (see the controller loop).
- `fixed` (`strategy="fixed"`, and every job saved without a strategy): plugin's pipeline order
  on the same tools, with options only it takes (see the fixed strategy).

| Stage (run page) | Tool | What it does |
| --- | --- | --- |
| Freeze contract | `create_workspace` | The job's worktrees and branch, the plan of the reviewed selection and its readiness audit; nothing is prepared or run. A controller job's result names the readiness verdict, the leaf test policy and the freeze steps |
| | `prepare_environment(target, check_names)` | The owner's preparation recipes (`prepare-N` ids, every one by default) in the original's worktree (`target` `original`, the default) or the candidate's; a failing recipe is the result. Blocked when no recipe would run |
| | `capture_baseline(force)` | The original baseline on the original's worktree (leaf test validation when configured); a saved one of the job's plan is reused while its fingerprint holds, `force` captures again; a saved one of the plan before a settle is captured again or, in parallel mode with `widen`, taken for the settled plan where a capture would read the same of it (`rebound`, no check runs). After a design that committed files it is the capture the job owes. Says whether it is a usable oracle and why not |
| | `design_leaf_tests(leaves)` | Tests for selected leaves without a valid test (or the named ones among them), committed on the original; it ends there and captures nothing (`recapture_owed`: the next step is `capture_baseline`, and the seal is refused until then). A controller job may call it again before the seal, for what is still open; the result says leaf by leaf what it designed |
| | `settle_untested` | Before the seal, once in a job: applies the owner's policy for what cannot be verified on this machine (the manifest's `untested_capabilities`: `keep`, the default, `rewrite` or `drop`) to the selected capabilities the baseline leaves without a valid test. It keeps them as the original's (always where the test environment is the cause, and where code or a check that stays needs them: `needed_by_kept`), leaves them out of this edition, or leaves them to be rewritten (`not_run`, also with nothing to settle); what it decided is the job's own record (`untested-settled.json`), which every later plan of the job applies. The job then plans again, and `capture_baseline` (`force`) captures once more (in parallel mode with `widen`, after a settle that left nothing out, `capture_baseline` without `force` takes the baseline the job has for the new plan where a capture would read the same of it, `rebound`, and runs no check; it captures otherwise); a capture that finds a staying check failing without what was left out keeps that too (`kept_for_checks`). In the plan the job then has, a capability it keeps whole is no selected leaf that lacks a check (the readiness audit lists it under `exempted_source_leaves`, never as covered), so a kept leaf that no check maps does not leave the capture after the settle without a usable oracle; one its host declared carried, and one kept only in part, still want their check. It stops the job when nothing would be left to rewrite. A capability its host carried before the review is not settled again, also one carried with `needed_by_scope` (the selected scope needs it). Never in a pair's draft job |
| | `seal_contract` | Checks the baseline (a controller job refuses one a comparison would not use now, and seals an unusable one and reports its problems), the authoring workspace, the verification bundle, the first checkpoint; a controller job's result lists the delivery-status caps (`caps`) |
| | `save_contract(reason, notes, check_names, environment)` | A diagnostic contract: a subset of the requirements' checks with notes for the author; never fewer requirements for delivery |
| | `request_revision(revision, wait)` | Propose appended checks or a replacement knowledge library; validated statically, saved, grants nothing; with `wait` a job its owner attends (`owner_attends: true`) pauses until the owner authorizes, any other job only records the request |
| Rewrite | `run_agent(role, instructions, capabilities, issue_ids, scope, charge)` | One author call in the authoring workspace; it only writes drafts. Roles `implement`, `repair`, `optimize`, `reviewer` (whose report comes back as `review` in the result); `scope` names one of the context's `scopes` (its capabilities are the call's). For the length of the call the author is lent the original's files of the call's capabilities, of their declared dependencies and of their ancestors, read-only (a call that names none: of the whole selection); `charge="after"` is the fixed strategy's |
| | `save_candidate(reason, restore_drafts)` | Integrates the drafts (protected files, import shadowing), commits and archives them as the next candidate; when integration refuses them, `restore_drafts` puts back the drafts from before the latest author call. In a controller job `unchanged` says whether the new candidate holds exactly the files of the code the job held before. An author's drafts that repeat the original beyond the owner's limits are refused first (`reproduces_original`; each file is sent back at most `max_rewrites` times, and only while an author call can follow; `original_overlap` in [graph-rewrite.md](graph-rewrite.md)) |
| | `restore_candidate(candidate_id, reason, discard_drafts)` | A saved candidate's files as the drafts, saved as a new candidate |
| | `merge_candidate_parts(parts, reason, discard_drafts, on_conflict)` | Files of saved candidates, saved as a new candidate: each part names its candidate's files by `paths`, or by `changed_since` a candidate (every file its candidate added or changed since that one). Parts that name one path are refused, or with `on_conflict` `first` the earlier part keeps it (`conflicts`); a merge deletes no file (`deleted`) |
| | `select_candidate(candidate_id, reason, discard_drafts)` | The candidate to deliver, with the reason (restored first when it is not the current one) |
| | `list_candidate_files(candidate_id)` | A saved candidate's files from its archive, each with its bytes and lines, at most 2000, and the totals; never their content (read-only) |
| | `compare_candidates(a, b)` | Two saved candidates' files: those only one has, those that differ (lines added and removed from a to b, or binary) and how many are identical; never their content (read-only) |
| | `create_implementation_workspace(reason, candidate_id)` | An independent authoring workspace, empty or with a saved candidate's files |
| | `run_workspace_agents(requests, max_parallel)` | Author calls in up to 20 workspaces at once, each request with its role and guidance or a `scope` (whose author is told that other scopes are written at the same time); each call's result carries `run_agent`'s fields |
| | `run_parallel_agents(requests, group, base, reason, discard_drafts)` | A controller job's parallel group, only in its owner's parallel mode (`strategy.parallel`; blocked while it is off, but for the mainline's split of one layer of a first implementation): 2 to 20 author requests of one role (`implement`, `repair` or `optimize`, each with a `scope` or capabilities), each in a new workspace from `base`, at most `max_agents` at a time, as one author call (a `repair` group also one repair round); each workspace's changed drafts are saved as a candidate. `split` merges base's files and what the requests changed into one new current candidate (the earlier request keeps a shared path: `conflicts`, `rerun`; nothing is deleted: `deleted`), replacing the drafts (`discard_drafts`); `speculate` (at most `speculation` requests) keeps the versions side by side (`candidates`). Ends `done`, `partial`, `rejected` or `no_candidate` (see Parallel groups) |
| | `get_workspace_status(workspace_id)` | Every workspace, whether a running batch holds it, and every call made in it (read-only) |
| | `save_workspace_candidate(workspace_id, reason)` | A workspace's drafts as a candidate, without changing the current one |
| | `import_draft` | Only in the main job of a pair (see Two jobs), once its contract is sealed and before any author call of its own: waits for the draft job's first implementation, checks it against what the draft job sealed, puts its files into this job's own workspace and saves them as an author's drafts are saved (measured against the original, integrated, committed: one author attempt of mode `initial`). Ends `imported`, `rejected` (the save refused the files: `rejected_paths` for what integration refused, `original_overlap` for drafts over the owner's limits; the drafts stay for an implement call) or `unavailable` (`why`: the draft job `failed`, was `cancelled`, is `paused`, `timed_out`, has `no_candidate` or does not match (`mismatch`); the job then writes the first implementation itself). One sealed transition, made once |
| | `finish_draft` | Only in the draft job of a pair: seals its current candidate as what the main job imports (the first implementation of every scope; in parallel mode the candidate the job holds when it ends, see Two jobs) and ends the job as `draft_ready`; called again it only says what is sealed |
| Verify & repair | `run_checks(check_names, stop_at_first_failure, timing)` | The checks it names as they are (`check-N`, `candidate-check-N`); without names a controller job's runs the owner's delivery checks (`not_run`, `not_configured`, without any), a fixed job's every retained behavior check and delivery check; every one runs, whatever fails, unless `stop_at_first_failure` ends the run at the first delivery check that does not pass (`stopped_at`); `timing` adds each one's duration |
| | `compare_behavior(check_names)` | One comparison with the original baseline: every retained check, or the named ones (targeted); blocked while the contract in force owes a freeze step. A controller job's result names the checks it left unverified (`unverified`), the capabilities a full comparison left unverified when nothing else keeps it from passing, and why (`unverified_capabilities`, `unverified_causes`), the size it measured (`size`) and whether a screen found nothing to repair (`cleared`). In a job with performance acceptance on the comparison also runs the contract's count checks, which are no behavior checks and fail no comparison; a controller job's result says how many there are and which did not pass (`count_checks`: `total`, `failed`, `failed_total`, `failed_capabilities`, `not_established`) |
| | `check_installation` | Fresh-environment build, install and smoke checks (`not_configured` without installation checks) |
| | `compare_performance` | Only in a job with performance acceptance on whose project declares performance (`disabled` in a job without the option, `not_declared` where the project declares none; nothing is measured or saved in either): the behavior-accepted current candidate measured against the original on the frozen performance benchmarks, both in one batch on one machine; before behavior acceptance it records why not and nothing runs, and where the job froze nothing to measure against it says that instead, whatever the candidate's evidence shows (`no_criteria`, or `not_evaluated` with `no_contract`, `design_not_run` or `contract_not_readable`: never `behavior_acceptance_pending`, which is said only while a frozen criterion waits for the acceptance). It runs no count test: what those showed is read from the full behavior comparison of the same code. Its outcome is `passed`, `failed`, `inconclusive`, `no_criteria` (the contract has no criterion) or `not_evaluated` with the reason; in a job that measures what the project itself declares the result also lists the claims by id with how each ended (`claims`) A job whose manifest declares the project's own benchmark commands (`performance_commands`) measures those too, the original and the candidate in turns (`commands`: each number with how it ended and how much worse the candidate is; the two medians are in the owner's record and on the run page), and measures them alone for a candidate whose full comparison showed no failure and left gaps: the result then says `behavior: not_fully_verified` and is information (its outcome is `inconclusive` whatever the numbers showed: no acceptance, no repair, and a gap that is not closable, so it holds no delivery back), stands for that code while the gaps do, and is no comparison of the candidate once it is accepted. A command whose program is built (`build`) is built on both sides in the batch before it runs, the original twice; the result's `commands` rows say how each side's build ended (`builds`: `built`, `failed`, `timed_out`, `not_started`, `over_limit`, with the seconds; `products_removed` where the candidate held products of the original's build), which capabilities the claim names and on how many processors it ran, and for each number what the original's two builds differed by (`noise_percent`) and what the candidate was allowed with it (`allowed_percent`, `widened`). A criterion ends `error` with `build_failed` where the benchmark program did not build on the candidate: nothing was timed, it counts as a failed criterion, and a performance repair's author is told the lines of its own files that the compiler named and how many names the linker missed. It ends `error` with `over_limit` where the candidate's run was ended because its processes became too many or held too much memory; `inconclusive` with `original_build_failed` where the original did not build in that batch. A designed benchmark of a compiled language whose build gave no program on the candidate ends `error` as well, and the `error_type` of its entry under `failed` says why: `build_failed`, `build_timed_out`, or `toolchain_unavailable` where the programs that build it were not there where the measurement ran. |
| | `run_benchmark(check_names)` | The named checks, run as `run_checks` runs them, with each one's duration and the limits of such a number |
| | `audit_coverage` | The coverage audit of the original requirements (static) |
| | `measure_code` | The worktree's size against the original and the target, and its structure |
| | `evaluate_acceptance(profile, adopt)` | The gaps between the evidence of the current code and acceptance (`behavior` or `delivery`), each with whether it is a failure and whether a tool can still close it (`closable`); read-only. `adopt=true` is the fixed strategy's |
| | `record_unknown` · `request_clarification` | An open question for later rounds and the owner (`recorded`, with its status; an update keeps what it does not pass; the call refuses nothing, but a question left `blocked` is the delivery gap `unresolved_unknowns`, and the delivered result lists every question left `open` or `blocked`); a question to the owner (with `wait` a job its owner attends, `owner_attends: true`, pauses until it is answered; any other job only records the question) |
| | `flag_check(check, reason, evidence)` | A check (`check-N`, `candidate-check-N` or `installation-N`) suspected of over-constraining the rewrite, recorded for the owner: `flagged_checks` in the context, the run page and the delivered result. It changes no verdict |
| | `get_run_state` · `get_operation_status` · `get_operation_history` · `get_feedback_history` | Queries of the job's state, operations and issues (read-only) |
| | `get_knowledge(capability_id, query, limit)` | Records of the frozen behavior knowledge: every global requirement, and the contracts of one capability (or all) that contain every word of the query, at most `limit` (read-only; blocked before the contract is sealed). A controller round's workspace also holds each selected capability's records whole (`knowledge/<capability_id>.json`) |
| | `cancel_operation(operation_id)` | Ends one background operation: only its own processes; the job returns to its last checkpoint, drafts stay |
| Deliver | `deliver(reason, require, adopt)` | The current candidate, with the status its delivery acceptance report gives; it selects the current candidate when none is selected, and `require` (`any`, `no_failures`, `best_reachable`, `succeeded`) holds back a delivery that falls short, unchanged. `adopt=true` is the fixed strategy's |

A tool's `requires` states what its stage needs, so any caller can call any tool; one whose
state is not met, or whose parameters this state refuses (`job_tools.Refused`, raised before
anything changes), returns `{"outcome": "blocked", "reason": ...}`. The freeze tools run once
each, in the job's order (`freeze.order(config)`); in a controller job `prepare_environment`
runs any time after `create_workspace`, `capture_baseline` as often as asked and `design_leaf_tests`
as often as asked before the seal. The order is `create_workspace`, [`prepare_environment`],
`capture_baseline`, `design_leaf_tests`, `capture_baseline` again when the design committed files,
`seal_contract`; no step writes test facts (an author reads the original's source). A
controller job's order leaves out the step its leaf test policy turns off (`freeze.switched_off`):
`design_leaf_tests` without `check_validation` or with its `design` false. It stays callable where
the order would have it and returns `not_run`, no step waits for it and the default freeze skips
it (a fixed job's order keeps every step). The evidence and candidate tools need the
sealed contract (the first checkpoint); evidence runs in any order, again and before the first
candidate, and an author call also needs an attempt and the owner's tokens left (in a controller job
also author time: `run_agent` and `run_workspace_agents` name what is spent before the call, with the
words of the refusal). In a controller job `compare_behavior` also needs a contract in force that owes no
freeze step (`contract.pending`), and `deliver` a full comparison of the current code and no
diagnostic contract (the reasons are `acceptance.UNDELIVERABLE`'s). A delivered job runs
only queries and `cancel_operation`: every other call is blocked ("The job was delivered; only
an owner's authorization (job-authorize) reopens it"), also one chosen or queued before a
background `deliver` ended.

**What a controller does not see.** A controller job's agent gets every tool its job has but 9, whose
answers its round already holds or another tool now returns (`strategies.controller.HIDDEN_TOOLS`):
`get_run_state`, `get_operation_status`, `get_operation_history`, `get_feedback_history` and
`get_workspace_status` (the round's context and its workspace's `history.jsonl` and `issues.jsonl`),
`measure_code` (`compare_behavior`'s `size`), `audit_coverage` (`capture_baseline`'s `usable`,
`problems`, `leaves_without_valid_test` and `knockouts_not_evaluated`, and `seal_contract`'s `caps`,
also in the context), `evaluate_acceptance` (the context's `acceptance`, with `not_criteria`,
`known_unstable` and the baseline problems' texts, and `deliver(require)`) and `run_benchmark`
(`run_checks(check_names, timing=true)`). Its tools table and answer schema leave
them out, and an answer that calls one is invalid for that call, with where the same is now. The
registry, `job-call`, MCP `job_operation(call)`, the fixed strategy, the advice and the run page keep
every tool: the owner calls each of them as before, and the run page shows those calls.

**Queries** are the tools whose only effect is `read_state`: `get_run_state`,
`get_operation_status`, `get_operation_history`, `get_feedback_history`, `get_knowledge`,
`get_workspace_status`, `list_candidate_files`, `compare_candidates`, `audit_coverage` and
`evaluate_acceptance`. **Neutral** tools (the queries, the questions, `flag_check`, the workspace
tools, `request_revision`, `measure_code`, `cancel_operation`) leave the candidate's state alone,
so job sequencing (`JobState.last`) skips them.

## The journal

`operations.jsonl` is append-only. Its lines:

- `session`: each worker launch and each fork;
- `op`: each tool call: tool, caller, parameters, status, outcome, a small result, duration, the
  `ref` of the controller round and call index that chose it, the `candidate` it ran on, the
  `artifacts` it saved and their `binding`, and the operation's `id` when it has a start line or
  a request id;
- `start` (controller jobs): written when a tool begins, before it runs, for every call but a
  query: `{kind: start, seq, op: <the call as its op line will repeat it>, process}`; a
  background call's `op` says `background: true`;
- `saved` (controller jobs): `{kind: saved, seq, op: {id, artifacts}}`, written by a tool before
  it seals a state head that names an artifact it saved (`save_contract`), so the artifact stays
  on record when the worker dies before the op line;
- `decision`: each controller round (and one per change of reason while the controller is not
  asked);
- `owner` (controller jobs): an owner write that saves ledger artifacts (`job-authorize`). It is
  in the history and the ledger index, never the job's last step.

Start and saved lines keep everything under `op`, so readers of `op` lines (the run page's
counts, diagnostics) see every finished operation once. An operation's id is `op-<seq>` of its
first line (its start line, else its op line), or the request id its caller gave. Until its op
line exists, an operation with a start line is `running` while the session that started it lasts
and `interrupted` once that ended (a later launch, or its process is gone); it carries the
artifacts its saved lines named, and nothing is ever written on behalf of a dead worker. Op lines
have the status `ok`, `blocked`, `error`, `stopped` or `cancelled` (a background operation
`cancel_operation` ended), or a controller receipt: `invalid`, `skipped`, `not_triggered` (a call
whose condition was not met) or `interrupted` (a query a killed worker may have run). A crash can cut off only the last line; the next append
drops it. In a controller job every other line must be an entry numbered by its position, and
anything else is an integrity error.

**Request ids.** A caller may name a call: `job-call --request-id ID`, `control JOB TOOL
--request-id ID`, MCP `job_operation(action="call", request_id=...)`, `invoke(...,
request_id=...)`. An id is 1 to 100 characters of `A-Z a-z 0-9 _ -`, never starting with `op-`,
and it is the operation's id. The same id with the same tool and parameters returns what the
journal recorded and runs nothing (a refusal too; `{"outcome": "running", "operation_id"}` while
it runs; a large query result is read back whole from its `result` artifact). The same id with
another call, or for an operation that raised, was cancelled or was interrupted, is an
`IdempotencyConflict` (a `ValueError`): there is no result to return, and a new attempt takes a
new id. In a controller job an id is on record from the start line, so a named call that died is
found again; a call without a start line (a query, any call of a fixed job) is on record only
when it ends.

## The run ledger

Every job keeps a ledger (`job_tools/ledger.py`). In a controller job it is what the owner and
the agent work with; a fixed job keeps it as an internal detail no deliverable, public record or
page reads (see the fixed strategy).

**Artifacts.** Every observation and record is an immutable file `artifacts/<kind>-<n>.json`
(n counts the job's artifacts, so ids sort by time), named with its sha256 on the line of the
call that saved it; a read verifies the digest, and changed bytes are an integrity error. The
stage's own record files (`attempts/<n>/...`, which the run page reads) are written beside it.

| Kind | Saved by |
| --- | --- |
| `agent` | author calls (`run_agent`, workspace authors); refused saves, restores and merges |
| `review` | a reviewer's call that left a report (`run_agent` and `run_workspace_agents` with role `reviewer`) |
| `candidate` (`candidate-<n>`) | every save, restore, merge and workspace save |
| `checks`, `verification`, `installation`, `measurement` | `run_checks` and `run_benchmark`, `compare_behavior`, `check_installation`, `measure_code` |
| `performance` | `compare_performance` (only a job with performance acceptance on whose project declares performance has any; what the count checks showed is in the `verification` artifact of the comparison that ran them, under `count_checks`) |
| `preparation`, `baseline` | `prepare_environment`; `capture_baseline` and `design_leaf_tests` |
| `delivery` | `deliver` |
| `contract`, `revision_request` | `save_contract` (and `job-authorize`), `request_revision` |
| `authorization`, `delivery_record` | `job-authorize` |
| `result` | a query whose result exceeds 16000 characters |

A line that saves artifacts carries the binding they were observed under. Evidence kinds
(`checks`, `verification`, `installation`, `performance`) count only while that
binding is the current one or, in a controller job, names the same code (see Bindings); the
others are found by id or kind in the index (`ledger.index`, `ledger.get`).

**State head.** The `run` field of `rewrite-progress.json`, sealed by every checkpoint with the
rest of the progress, so recovery restores it:

| Field | Meaning |
| --- | --- |
| `candidate` | the current candidate (the worktree's), None before the first |
| `selected` | `{"id", "reason"}` of `select_candidate`; None again after an authorization |
| `delivered` | whether `deliver` delivered |
| `contract`, `requirements_contract` | the contract in force and the one that carries the requirements (`initial` before any change) |
| `owner_revision` | the latest authorization in force, `initial` before any |
| `awaiting` | `{"kind": "authorization", "id"}` while a revision request waits |
| `original` | `{"commit", "tree_sha256"}` of the original's worktree (controller jobs) |
| `environment_revision`, `original_environment_revision` | how often the candidate's and the original's environments were prepared (0 at first); a preparation that runs a recipe advances its target's, an authorization both |
| `records` | candidate records saved before the journal line that names them (a crash in between keeps the candidate) |

Before the first checkpoint the head lives in `rewrite-progress.json` only, and `seal_contract`
seals it.

**Bindings.** An observation's line carries what it was observed on (`ledger.binding`): the
candidate, its commit and sealed tree, the contract, the owner revision and the candidate's
environment revision. A controller job also binds `original_environment_revision` (a comparison
observes the original too), `content_sha256` (the digest of the candidate's files without its
commit: the same bytes saved again by a restore are the same code) and `environment`, a digest of
the interpreter (by its real path) and of each check's environment fingerprint and executable
(the contract's checks, then the owner's delivery and installation checks). It is a digest
because the controller sees bindings and never check names or paths. `ledger.latest(state,
kind)` is the newest artifact of a kind whose binding equals the current one, saved by an
operation that returned; evidence of another candidate, contract, owner revision or environment
never stands in for this state. `ledger.latest(state, kind, candidate=ID)` is the newest one
observed on that candidate, whatever its binding.

**Evidence of the current code.** `ledger.current(state, kind)` is what acceptance, delivery,
the advice and an author's feedback read. In a controller job it is the
newest such artifact of the same code (`ledger.same_code`): bound to the current binding, or to
another candidate's binding that differs only in the candidate's id, commit and sealed tree and
names the same, known `content_sha256`. Of a comparison only a full one counts, of a `checks`
run only one that ran every owner delivery check (`all_passed` not null). So a restored candidate
with the files of one already observed, or a save of unchanged drafts, keeps that evidence while
the contract, the owner and environment revisions and the check environment are unchanged, and a
screen, a partial run or `run_benchmark` never displaces a full comparison or a complete run. An
owner who sets `controller_policy` `evidence_reuse: false` keeps every observation to exactly the
binding it was made under (`ledger.reuses`): only the full-comparison and complete-run rules stay. In
a fixed job it is `ledger.latest`, unchanged. The advice and an author's feedback read a screen
of exactly the current binding while the code has no full comparison (`ledger.compared`), as
plugin's pipeline decides a repair on a screen that found something, and the advice judges a
candidate the job has left on what it was judged on then (`ledger.of_candidate`).

**Progress check.** In a controller job the progress on disk must equal the progress the last
checkpoint sealed; `job_runner` checks it between steps and `invoke` before every call (also the
owner's). A difference raises `execution.ProgressChanged` (a `CheckpointInvalid`), with no
journal line: every tool seals what it changes before it returns, so nothing is excused. A
worker records it as resumable, and recovery writes the sealed progress back. While a background
operation runs, a query skips the check (the operation may be between a progress write and its
seal); the next call that changes the job makes it.

## Candidates

Every candidate is archived in `candidates/<id>/` (its generated files, verified against the
record's digests and modes whenever read or restored) with its record:

```json
{"id": "candidate-3", "attempt": 3, "contract": "initial", "commit": "<git head>",
 "made": {"by": "restore", "mode": "restore", "restored_from": "candidate-1", "reason": "..."},
 "archive": {"attempt": "candidate-3", "files": {"core.py": "<sha256>"}, "modes": {"core.py": 420}}}
```

`made.by` is `author` (with the author call's `mode`: `initial`, `behavior_repair`,
`delivery_repair`, `task_optimization` or, in a job with performance acceptance on,
`performance_repair`), `restore` (`restored_from`), `merge` (`parts`:
`[{"candidate_id", "files"}]`, with `changed_since` where a part named its files so) or `workspace`
(`workspaces`: `[{"workspace_id", "files"}]`, with the mode of the workspace's last call; `commit` is
null until it is restored or merged). A parallel group's candidates also name it (`group`:
`{"operation", "kind"}`, `kind` `split` or `speculate`, and for a workspace's candidate the
`request` it saved); a split's merge is of its authors' mode, and each of its parts names its
`request`. A save
writes the record before the checkpoint that holds the candidate and seals its digest in the
head's `records` until a journal line names it. Rejected output makes no candidate.

- `run_agent` writes drafts only. In a controller job it is counted and sealed in a frozen
  checkpoint before the author starts and never given back (a stopped, cancelled or killed call
  stays counted); the sealed `author_call` (`{"attempt", "mode", "status", "exit_code",
  "seconds", "usage"}`, `usage` being what its runner sessions reported, which the candidate of its
  drafts reports in `runner.json`) makes an interrupted call `incomplete` in the next author's
  handoff, and a call stopped after it ended but before its receipt the previous attempt as sealed;
  the drafts an interrupted call changed are saved by `advice.step` like those of a call that
  returned. Its request is sealed as `author-calls/author-request-<digest>.json` (installed as
  `feedback.json` once the checkpoint naming it is committed); `attempts/<n>/drafts-before/` (`n`:
  the call's attempt) holds the drafts from before the latest call.
- `role` sets the mode: `implement` is `initial`; `repair` is `behavior_repair`, or
  `delivery_repair` when the comparison bound to the current candidate has nothing to repair but
  its delivery checks or installation failed; `optimize` is `task_optimization`. In a job with
  performance acceptance on, `repair` is `performance_repair` when the evidence bound to the
  current candidate shows behavior acceptance and its performance comparison failed: no role of
  its own, so a request has the form it always had. Such a call is charged to
  `performance_repair_attempts`, against the owner's `max_repairs`, and not to
  `repair_attempts`; a request for more than the limit leaves is refused whole, with the numbers
  ("The owner's limit on performance repairs does not allow this request: it needs 2, 1 is left
  (1 of 2 used)"), in an implementation workspace as in the job's own. Its
  author is told what was measured (see "What a repair is told" in
  [graph-rewrite.md](graph-rewrite.md#what-a-repair-is-told)). A `behavior_repair` of such a
  job, on code that no performance comparison measured, whose behavior comparison also showed
  count criteria failing is told those in the same feedback (`performance` with `status`
  `not_measured`, the `findings` and `counted`): it stays a behavior repair, charged to
  `repair_attempts`. Every other `repair` call
  (`behavior_repair`, `delivery_repair`) is charged to `repair_attempts`, against the owner's
  limit on behavior repairs, `max_behavior_repairs` (6 by default, 0 to 20, or no limit: `None`
  in Python, `"off"` in the MCP tool, where null is the default;
  `nanolize review --max-behavior-repairs N|off`), and refused the same way beyond it
  ("The owner's limit on behavior repairs does not allow this request: it needs 1, 0 are left
  (6 of 6 used)"). A call of role `implement`, an optimization and a performance repair are
  not counted against it. The job's configuration holds `max_behavior_repairs` only when its
  owner named another number than the default; a job that does not name it, as one made before
  the setting, has the default. A `reviewer`
  that changes a generated file, or whose drafts cannot be read before or after it, is rejected
  (`reviewer_changed_files`): its drafts go back to the readable ones from before the call and
  its output is kept in `attempts/<n>/rejected-output/`.
- A reviewer reports in one file, `.nanolize-rewrite/review.json` in its workspace (the control
  directory holds no generated file, so writing it changes no draft): `{"summary": text,
  "findings": [{"capabilities": [ids], "path": a draft file or null, "statement": text}]}`. The
  job removes what stands in that place before the reviewer starts and takes the file when it
  has ended, whatever the call's outcome, and the call's result says what came back: `review:
  {"status": "reported" | "missing" | "invalid", ...}`. `reported` carries the summary, at most
  30 findings, `findings_total` and the id of the `review` artifact that holds every finding
  (the artifact is the owner's: no job tool reads one, so a controller has the first 30, and
  the reviewer is told so); `missing` means the reviewer left no file; `invalid` gives a short
  reason and nothing of the file. The report is checked where it enters the job
  (`reviewer_report`): the file is opened as itself, never through a link, and is at most
  64 KiB of strict JSON; every text becomes one line without control characters or characters
  that are not seen, with every path into the job's directory or the original checkout named
  `<private>` (however the path is spelled) and any other absolute path `<path>`, cut to 1,000
  characters (summary) or 500 (a statement); a capability the job did not select is dropped,
  and a path that is no draft becomes null (a draft's path is handed on as it is, unless its
  name is no valid text or holds a control character); a
  text with a code fence, as written or once cleaned, makes the report invalid, because the
  controller reads no code and what it reads reaches the next author. A workspace reviewer's report comes
  back the same way in its call of `run_workspace_agents` and in the workspace's record.
- Refusals are observations. A rejected author call (a changed authoring repository, a
  reviewer's changes, a runner that exited non-zero without changing anything) or save (the
  integration refused the drafts) is the outcome `rejected` (journal status `ok`), sealed with
  its reason (`rejected_attempts`, `consecutive_rejections`, `attempts/<n>/rejection.json`).
  After a refused save the worktree stays on the candidate it held and the drafts stay, so the
  next `repair` call is told why (`rejected_output`); `save_candidate(restore_drafts=true)`
  instead brings back the drafts from before the latest author call (the refused ones go to
  `rejected-output/`). A save refused because the drafts repeat the original
  (`reproduces_original`) is the same outcome: the result carries the numbers and the functions
  to write again (`original_overlap`), the drafts stay also in the fixed pipeline, the next
  `repair` call is told them, and after that call the files are saved whatever they measure. A
  save repeated without an author call is refused again; the first such repeat of the job's own
  drafts is a used attempt but not one more of the rejections in a row that pause a job (the same
  drafts, refused for the same reason, with no author call of the job that ran in between). A
  further repeat counts again, and so does every refused restore or merge, whose drafts authors
  in workspaces were paid for. An unavailable runner (its account or rate limit, or
  the model service refusing or failing the session: an authentication error, an API error 401,
  403, 429 or 5xx) is recorded as a refused attempt and raised with what the runner said: the
  job stops, resumable, nothing counts as rejected output, and the call is given back to the
  owner's limit (its receipt says `unavailable`), so a job at its last allowed call waits for its
  owner instead of ending. It is
  read from the end of the call's log: an error event, the result of a failed session, or the
  last line of a runner that prints text when it begins as such a report does; never from what
  an author wrote. A workspace author's log is read the same way, and the job stops once the
  batch has ended.
- Every save, refused save and refused author call uses the next attempt number
  (`attempts/<n>/`); a candidate's id is `candidate-<n>`. Every new candidate, a restored or
  merged one too, needs evidence of its code: in a controller job what was observed on another
  candidate with the same files, contract, revisions and check environment is that evidence
  (`ledger.current`, unless the owner set `evidence_reuse: false`); anything else is observed again.
- `select_candidate` sets the head's `selected`; delivery reports `candidate_not_selected`
  unless the current candidate is the selected one. A controller job's `deliver` selects the
  current candidate itself when none is selected (`selected` names it with the delivery's
  reason and `by: "deliver"`), and one selected before stays: another selected candidate is
  still the gap. Selecting the current candidate does not check that the drafts still match it
  (its commit is what is delivered).
- **Unsaved drafts.** While an author call's drafts wait for a save (`authoring.unsaved`: the
  call's attempt is after the one the checkpoint sealed and the call has ended, by its result or
  without one, cancelled or its worker gone, after it changed the drafts; the advice saves such
  drafts next by the same test), a controller job's `restore_candidate`, `merge_candidate_parts`,
  a restoring `select_candidate` and a `run_parallel_agents` split are blocked, naming the call,
  unless `discard_drafts` is true: they would replace those drafts. `save_candidate` keeps them as
  a candidate first.
- **Merges.** `merge_candidate_parts` copies each part's files from its candidate's archive over
  the drafts, part by part, and saves the result; it deletes no file. A part names its files by
  `paths` (generated files of its candidate) or by `changed_since`, a saved candidate's id: every
  generated file the part's candidate added or changed (bytes or mode) since that one
  (`authoring.changed_since`). A part that names both or neither, an unknown candidate, a path that
  is no generated file of its candidate, parts that name no file at all and a file and a directory
  of one name are refused before anything changes. `on_conflict` `refuse` (the default) refuses
  parts that name one path, whatever the files hold, as before; `first` lets the earlier part keep
  the path, and the result's `conflicts` (only with `first`) lists each path a later part would
  have copied with other bytes or another mode, with the part that kept it and those that lost it
  (`path`, `kept`, `dropped`, part numbers from 1): the same bytes at one path are no conflict.
  `deleted` (only when a part names `changed_since`) lists each file such a part's candidate no
  longer has (`path`, `parts`), which stays as the drafts hold it. Each list names at most 2000
  entries, with its total beside it (`conflicts_total`, `deleted_total`) when there are more, and
  each part's `files` counts what it copied. A merge that names its parts by paths and leaves
  `on_conflict` at its default returns what it always did; none of this depends on the parallel
  mode.
- **The report mapping in a merge.** Every author writes `nanolize-report-mapping.json` at the top
  of its drafts for the files it wrote, beside what it found there, so candidates that wrote
  different files each hold a mapping with other bytes. Taken as a file, all parts but the first
  would lose it, and with it the entries of every file the others wrote. A merge therefore never
  copies it for a `changed_since` part and never lists it as a conflict or as deleted
  (`authoring.merged_files`): it combines the mappings (`authoring.merge_mappings`). The drafts keep
  theirs, and each part adds, in order, the entries its candidate's mapping holds beyond the mapping
  of the candidate it names in `changed_since` (a part named by `paths`: its candidate's entries
  for those paths, and its check targets). An entry is added once, a file only when the merged
  drafts hold it, and no entry is removed, as no file is deleted. A candidate without a mapping, or
  with a file that is none, adds nothing. Only a part that names the mapping among its `paths` has
  it copied as a file, by the rules of every other path, and then nothing is combined.
- `list_candidate_files(candidate_id)` and `compare_candidates(a, b)` read saved candidates'
  archives (verified as a restore verifies them): paths, bytes, lines and the lines a change adds
  and removes, at most 2000 paths a list, and never a file's content.
- Implementation workspaces (`implementation-workspaces/<id>/`) are authoring
  directories with the contract in force, its knowledge and the author's self-check. An author
  call in one is lent the original's source of its capabilities, read-only for the call, as a
  call in the job's own workspace is. Each call
  gets them again before its author starts, as the job's own workspace gets them at each change
  of contract (`contract.install_controls`): a contract saved or authorized since the workspace's
  last call is the one its author reads and its feedback describes. The self-check is the
  requirements' (`required-imports.json` lists what their checks import, also the checks an
  authorization appended, inspected statically on the original), whatever a diagnostic contract
  selects of them. A workspace's frozen inputs (`contract.json`, `knowledge/`, the verifier's
  paths) are sealed in the rewrite progress (`workspace_inputs`) whenever they are installed, at
  its creation and at each call, and compared before each call and save. A workspace made while
  the job's own frozen inputs are changed (which no checkpoint may seal; the job stops at its own
  next author call) is made from what the job froze all the same, and its inputs are sealed at its
  first call, which installs the contract in force first. A workspace call is
  `completed`, `failed` or `rejected` (its frozen inputs or repository changed, it left links, or
  a reviewer changed files; discarded to `<workspace>/rejected-output/`), an `agent` receipt with
  `source: workspace_author`, never an attempt directory. A failed or rejected call never touches
  another workspace's drafts; a workspace whose frozen inputs changed, during a call or between
  two, takes no more calls and cannot be saved. Workspace drafts are no candidate until
  `save_workspace_candidate` and not current until restored or merged. A batch is charged and
  sealed before any author starts, each request as one author call: a `repair` request is one
  behavior repair, or one performance repair where the job's current candidate is
  behavior-accepted and its measurement failed, so two workspaces that each repair are two,
  and a batch that needs more of a kind than the owner's limit leaves is refused whole; an
  `implement` request is neither. `max_parallel` above the owner's `max_parallel_agents` (parallel
  mode's `max_agents` while it is on; the context's `workspaces.max_parallel_agents` says which) is
  refused, and so is a reviewer for a workspace whose drafts hold a file that cannot be read (its
  drafts are copied before it starts): a call of another role there can remove it. A request may
  name a `scope` (an id of the context's `scopes`), resolved and refused as `run_agent`'s
  (`authoring.scope_capabilities`; the refusal names the workspace, and the batch is refused whole
  before anything is spent): the call is for that scope's capabilities, its `controller_request`
  and `scope_brief` name the scope, and its author is told that other scopes are written at the
  same time, to write only that scope and to create or change no package-level file the scopes
  share (the catalog's `author.scope.concurrent`, as `scope_brief.concurrent`). Where the
  requests of one batch name scopes of more than one dependency layer (`scopes.across_layers`),
  each of those authors that writes a first draft (role `implement`) is told one sentence more
  (`author.scope.concurrent.layers`, as `scope_brief.concurrent_layers`): the index of the files
  it is lent names docstrings and constants to copy also for a file of a scope it builds on, and
  where that scope is written at the same time, in a workspace of its own, the call that writes
  the file copies them. A repair, an optimization or a review of such a batch has no such field
  (it starts from a candidate that holds every scope's files, and what it restores may lie in a
  file no other call of the batch writes), and neither has a batch whose requests name one scope,
  or scopes of one layer. Known limit: the layers stand in for "lent a file another call of the
  batch writes"; a first draft of a batch of one layer that is lent such a file (a kept ancestor
  or a declared dependency in another scope of its layer) is told nothing more, as before. A request without
  a scope, `run_agent` and the fixed pipeline's sessions are told nothing of the kind.
  In a job whose owner switched the parallel mode on, and in no other, a first draft whose batch or
  split asks a first draft of other scopes too, of whichever layer, is told which they are
  (`scope_brief.written_beside`: their ids, `workspaces._beside`; a scope that a request of the batch
  repairs, optimizes or reviews is none of them, since its files are written and change little), and
  the index of the files it is lent names the lent files that
  are written without a sight of each other (`unseen`, `author.source_reference.unseen`; from the
  plan's `file_imports` and `scopes.includes`, `source_reference.unseen`): `imported_by_them`, the
  files of its own scope that files of those scopes import or include, whose declarations stay the
  original's, since their authors never see what this call writes (a file that only scopes written
  later import is not named: their authors find it in their workspace); and `imported_from_them`,
  the files that its own files import or include of those scopes, whatever the workspace
  holds of them (a first draft of each is written now, also where the scope was written
  before), and of scopes its
  workspace holds no file of (written later; a scope is written where a file is at one of its
  original paths), which it writes against as the original has them. A list names the files that the most files import
  first, at most forty of the call's own and twelve of the others', and counts the rest
  (`omitted_imported_by_them`, `omitted_imported_from_them`); the call's record keeps how many
  each holds in all.
  An `implement` call for a scope, by any of these tools and in each session of a fixed job's
  first implementation (`scope.json`), is also told the scope's share of the size target
  (`scope_brief.size`, `authoring.scope_size`): the target that is left for a workspace (the
  plan's, less what the verifier's own files count in every candidate), divided among the scopes
  in proportion to their original source (`scopes.size_share`: `share_tokens`,
  `scope_original_tokens`, `selected_original_tokens`, `target_tokens`), and what the workspace
  counted when the call started (`workspace_tokens_at_start`). Before, every such author read the
  whole project's target while the other scopes were unwritten. A share is told only while it is
  smaller than the scope's original: the target is a percentage of the whole original also where
  the selection leaves capabilities out, so it can hold more than all the selected source, and a
  share of it is then no size to write to. Such a scope's `size` has no `share_tokens` and says
  that the target does not bind the scope (no tighter target is put in its place); a scope without
  measured source is told no size at all; and where the verifier's files count as much as the
  whole target, or leave less than one token of it for the scope, `size` says that the target
  gives the scope no size to write to (`candidate_target_tokens`, `verifier_tokens`; never a
  share of 0), as the count command says of a workspace nothing is left for. The share only tells: the target
  stays advisory, a repair, an optimization and a review are told none, and no call is made,
  refused or repeated for a size.
- **Parallel groups.** `run_parallel_agents(requests, group, base, reason, discard_drafts)` is one
  operation of a controller job whose owner switched parallel mode on (`job_tools.parallel_mode`);
  while the mode is off it is blocked (`The parallel mode is not on (the owner's
  strategy.parallel.enabled)`) but for one call, which the mainline of every controller job makes:
  a split of `implement` requests that each name a scope and nothing else, from the current
  candidate, for one layer of a first implementation (`workspaces._layer_call`; four authors at a
  time, `job_tools.LAYERS`). It needs what `run_agent` needs
  (`authoring.authorable`). `requests` are 2 to 20 author requests of one role (`implement`, the
  default, `repair` or `optimize`; no `reviewer`, who writes nothing a group could save), each with
  `instructions`, `issue_ids` and `capabilities` or a `scope` (resolved as `run_agent`'s; a refused
  request names its number); `group` is `split` or `speculate`, a speculating group having at most
  `speculation` requests (so `speculation: 1` allows none); `base` is a saved candidate, null for
  the current one (no file before the first). All of it is refused before anything is spent. Each
  request gets a new workspace from `base` (its record names the group: `{"operation", "kind",
  "request"}`), its feedback as `run_workspace_agents` prepares it (a split's request for a scope
  with `scope_brief.concurrent`, and a first draft's also with `scope_brief.concurrent_layers`
  where the split's scopes lie in more than one layer, which a layer of the mainline's first
  implementation never does and a group of its parallel mode does wherever it holds more than
  one layer (`advice._waves`); a speculating group's without either) and its author; at most
  `max_agents` sessions run at once and the rest wait (`workspaces._batch`'s pool). The group is
  one author call: one author attempt (an `optimize` group also one optimization attempt, a
  `repair` group one repair round and one behavior repair of the owner's limit, or one
  performance repair where that is its mode in a job with performance acceptance on, however
  many authors it has), charged and sealed before any author starts, when the owner's
  token limit and the author time are checked, once; every session's tokens count as it reports
  them, so a group can pass the token limit by up to its own use. The group's mode is the one
  `run_agent` would have on the candidate the group starts from: with a `base` other than the
  current candidate it is read from the evidence of that candidate's code (`ledger.of_base`: what
  holds for those files under the contract, revisions and check environment of now), not from the
  current candidate's. A repair group that starts from a candidate that fails a check is a
  behavior repair, also while the current candidate keeps the behavior and ran slower; it is a
  performance repair, charged to that limit and told what was measured, only where the failed
  measurement is of the code it starts from. It is given back (`counted:
  false`) only when every session was (stopped at nanolize's time limit with drafts, or unable to
  run); a session whose runner could not run pauses the job as in `run_workspace_agents`, with
  nothing saved or merged. The drafts each request changed are then saved as a workspace candidate,
  as `save_workspace_candidate` saves them (`workspaces._keep`, its overlap gate included); a
  rejected call's drafts and drafts that changed no file of `base` are not, and `not_saved` says
  why, as it does for a refused save. A split merges `base`'s files and, over them, every file each
  saved request added or changed since `base`, in request order (`authoring.parts_plan` with
  `on_conflict` `first`, parts by `changed_since` `base`, by `paths` without one), into one new
  candidate, the current one (`made.by` `merge`, in the group's mode). The requests' report mappings
  are combined as in any merge (see "The report mapping in a merge"), so a request is never written
  again because another request's author also updated that file; a file two requests really both
  changed (a package's `__init__.py` that each scope's author extends) is a conflict as before: the
  earlier request keeps it and the later one is in `rerun`. Drafts that are not `base`'s
  files are first replaced by them (a restore of `base`, or no file before the first candidate), so
  unsaved drafts of an author call block a split unless `discard_drafts`. A speculating group merges
  nothing: `candidates` lists its saved versions, and the current candidate and the drafts stay. The
  result has `outcome`: `done` (every session completed and was saved, and a split lost no path),
  `partial` (a session failed or was rejected, a request saved nothing, or a split's request lost a
  path; what was saved is merged or kept), `rejected` (the save of the split's candidate was refused:
  the worktree stays on the candidate it held and the merged drafts stay) or `no_candidate`
  (nothing was saved, or a file and a directory of one name would meet); `group`, `base`, `role`,
  `mode`, `counted: false` for a group given back, and `requests`, each with its number (`request`,
  from 1), `scope`, `run_workspace_agents`' call fields (`status`, `workspace_id`, `exit_code`,
  `changes`, a rejection's `reason` and `codes`, ...), `candidate_id` and `not_saved`. A split adds
  `candidate_id`, `conflicts` (`path`, `kept`, `dropped`, by request numbers), `rerun` (the
  requests that lost a path, whose work is not whole in the candidate), `deleted` (`path`,
  `requests`: files a request removed, which the candidate keeps) and `merge` (the merge's own
  result with its `parts`, or `blocked` with its `reason`); a speculating group adds `candidates`. A
  group that ends `rejected` or `no_candidate` ends the controller's batch as a rejected save does
  (`controller._made_none`), and a later call of the batch may name a split's candidate
  (`"$N.candidate_id"`), never a speculating group's: it has none, so `parse` refuses such a
  reference and the versions are restored in a later round, from `candidates`. The advice reads
  a group as one author call in its mode and a split's candidate as one attempt
  (`advice.recorded`), so stall counting sees one round, and the versions of a speculating group
  that the job restores and verifies one after another are one round between them (`advice.replay`:
  a later version may still be the best, never another round without progress), and
  `get_workspace_status` shows a running group's workspaces as running.
- **One candidate, one commit.** `run_agent` (before it spends anything and again when the author
  returns), `save_candidate`, `restore_candidate`, `merge_candidate_parts` and a restoring
  `select_candidate` raise (the job stops, resumable) when the job's worktree is not the tree its
  committed checkpoint sealed: an author can write outside its drafts and a killed check can
  leave a write behind. A resume returns the worktree to the sealed tree.
- **Restores stay resumable.** A restore, a merge and a restoring selection seal a frozen
  checkpoint with the job's progress unchanged before they replace the drafts, so a stop during
  their save resumes at the candidate the job held.

## Two worktrees and the baseline guard

A controller job keeps the original apart from the candidate, so nothing done to the candidate
changes what a baseline observed (a fixed job's shared layout is described under the fixed
strategy).

Both are worktrees of the repository the job was started on (a draft job of a pair: of its own
clone), and what the job commits lies in that repository's object store, on the job's branch.
The repository stays its owner's: none of the job's Git commands starts Git's own maintenance
there (packing, pruning, expiring reflogs, dropping worktrees whose folders are long gone), and
the job removes a worktree of its own by its path, never by `git worktree prune`
(docs/graph-rewrite.md, "What those commands leave to the repository's owner").

- `create_workspace` creates `worktree` on the job's branch (the candidate) and
  `original-worktree`, detached at the reviewed commit. The contract is planned on the original
  (`plan.json`'s root is the original worktree), the readiness audit reads the original (an
  observation, `execution-readiness.json`; only an issue on which the job would fail for
  certain refuses the step, as it refuses the submission: `check_inputs_unavailable_in_commit`,
  `check_freezes_production_source`; a check input that is missing before the preparation has
  run is observed like any gap, and what the audit only notes, under `notes`, refuses nothing),
  and the state head seals the original's tree (its
  commit and the digest of every tracked and non-ignored byte). Nothing is prepared or run. The
  result names the readiness verdict (`readiness`, `readiness_issues`: the audit's issue codes),
  the owner's leaf test policy (`leaf_test_policy`: `design`, `knockout_scope`,
  `scenarios`, `strict`; null without `check_validation`) and the steps of the job's freeze
  (`freeze_steps`, `freeze.order`).
- `prepare_environment(target, check_names)` runs the owner's preparation recipes one by one,
  every one whatever fails, in the target's worktree. A recipe that fails is the result
  (`outcome: failed`, `not_passed` by id), kept as a `preparation` artifact; a recipe that changes
  its worktree's tracked or non-ignored bytes raises. Each preparation that runs a recipe
  advances its target's revision, sealed before any recipe runs, so an interrupted preparation
  counts; with no recipe to run (none configured, or `check_names: []`) it is blocked and changes
  nothing. Preparing either environment makes every bound observation stale; preparing the
  candidate leaves the original's baselines reusable, preparing the original makes them stale.
  When the owner configured recipes, the default freeze prepares the original and then the
  candidate between `create_workspace` and the job's next freeze step.
  A preparation of the original records what the recipes left beside the original's source
  (`prepared_files` in its artifact, at most 500, with what the original's earlier preparations
  recorded; its result does not count them). The baseline that is captured next keeps what of
  it is there before a check runs, by path and digest and never by content (`prepared` in the
  baseline's record: a file with its `sha256` and `bytes`, a link to a file of the tree with
  the name it leads to, a directory; `prepared_omitted` counts what a bound left out: more
  than 500 entries, a file over 4 MiB). Where a recipe declares what it builds from (`inputs`,
  below), every entry also says `from`, the paths of the recipes that declare any, and a native
  binary the preparation left is an entry too, by its name alone (`"kind": "binary"`): the
  knockout of a capability that alone owns files at those paths runs its checks once more
  without these entries (graph-rewrite.md, "A leaf whose code a preparation builds").
  The exports its leaf knockouts run in, the tree of a
  test design and the exports of that design's trials are lent what the record names and
  nothing else, so a check that imports a module the build generated is reproduced there
  (see graph-rewrite.md). The record is no part of the baseline's fingerprint.
  A preparation of the candidate records what the recipes leave beside the source
  (`prepared_files` in its artifact, at most 500; the result counts them, and `prepared_in_place`
  says how many of them are there when it ends): the files, the links
  as entries of their own (a link to a directory by the link's path, never by what it points
  to) and the directories that hold nothing, which the recipes made where integration replaces
  the implementation (`rewrite.replaceable`: outside private, runtime, output and unmeasured
  directories), and every entry the preparations before it recorded, there now or not (after a
  preparation of the candidate that began and did not return, at the freeze too, also what lies
  there already and is no file of the candidate: the recipes of the one that did not return may
  have made it, and nothing recorded that): a recipe
  that cannot build from one candidate, or that failed once, does not make the job forget what a
  later candidate is owed. A save deletes every such file and link that is not the verifier's and
  then every directory left holding nothing (`rewrite.integrate`), so the checks of the new
  candidate would fail for it. A preparation is due (`freeze.preparation_due`) while a recorded
  entry is missing (an entry is there while its path is, a link whether or not what it points to
  exists) and none was made for the worktree as it stands: one with every recipe (a call by
  hand with some of them, `check_names`, ends nothing that is due, also where it put every
  recorded entry back: the job's own, with every recipe, follows it) under the attempt number the job
  holds (`attempt` in the artifact: every save takes a number, a refused one too), after every
  call of a saving tool that began and did not return (`freeze.SAVING`: a restore, a selection, a
  merge or a save whose worker died or that raised once its integration had run; recovery returns
  the worktree to the candidate's tracked files, under the old number), and in a fork after the
  fork, whose worktrees are new. The mainline's next step is then
  `prepare_environment(target=candidate)` with every recipe, before any other step but the
  save of an author call's drafts, also before the stop on an unusable baseline that an agent
  may override: no controller round is held for it, and it is taken before the next call of a
  batch or of a delegation, which go on after it (`strategies.advice.owed`,
  `strategies.controller._next`). That is so for recipes that do not say what they build from. A
  recipe may declare it: `inputs` of a `prepare_checks` entry, a list of files and directories
  relative to the repository's root (a build script, the directory of an extension's sources;
  refused when the job is configured where one is no such path, a pattern as `pkg/ext/*.c`
  among them: a path is taken as it is written). A declared path that no candidate can hold is
  left out of what the candidate must hold (`freeze.awaited`): one of which the original holds
  nothing, and one below which every file a capability owns belongs to a capability the
  selection does not keep. The freeze's preparation of the candidate says how many are left out
  in an event (`preparation_inputs_not_awaited`). Where every recipe declares
  them (`freeze.declared_inputs`), the preparation follows a save at once only when the save
  gave the recipes something new to build and everything to build it from: what the candidate
  holds of the declared paths is not what the newest preparation of its worktree ran on (its
  artifact's `inputs_sha256`: one digest of the declared paths and of the candidate's files
  among them), the candidate holds something of every declared path (`freeze.build_inputs`,
  `strategies.advice._at_once`) and, while the job still writes its first implementation scope
  by scope, every scope that owns original files among the declared paths is written
  (`freeze.input_owners`, `strategies.advice.unwritten`: a declared directory whose files two
  layers, or in parallel mode two groups, write holds something after the first of them, and a
  build there fails for the part
  that is still to come). After any other save it waits for the next step that observes
  the candidate: before `run_checks`, `compare_behavior`, `check_installation`,
  `compare_performance` or `run_benchmark`, whoever chose the step (the mainline, a call of a
  batch, a step of a delegation), the preparation is taken first and the step is chosen again
  after it (`strategies.advice.ready`, `strategies.controller.next_step`); it also comes before
  a round whose default step is one of them. And before `deliver` (`advice.AWAITED`): a restore
  or a selection is a save too, the evidence of the same code stays current, so nothing observes
  such a candidate again, and its delivery replays the original's left-out tests in a copy of
  the worktree as it stands (`deliver._replayed`); the preparation in front of it keeps the
  revision, so nothing is compared again for it. So layers (in parallel mode: groups) of a first
  implementation that touch no build file cost no build between their saves, and a build error
  still shows right after the
  save of the scope that wrote the build's files. A preparation that failed is made once more at
  once in either case, and so is one that did not end with every recipe.
  It is taken once for a candidate. What is missing after it is
  not due again: a recipe that cannot bring an entry back would be run without end, and what a
  check of the job removed is removed on the original too (were it due, every comparison would
  be followed by a preparation and by the comparison again). One exception: a preparation that
  did not pass is made once more, whatever is missing, and after the second the job goes on
  whatever it says. And a preparation of the candidate that began and did not return (its worker
  was killed, held or stopped inside it, or it raised) leaves one due until one with every recipe
  has returned, whatever is missing (`unfinished` in what `freeze.preparation_due` says; not in a
  fork for what its source job left): its recipes may have put every recorded entry back and not
  have ended, and the candidate would be compared half prepared.
  Each failure of a preparation with every recipe that the job owes is a public event that counts the
  recipes that did not pass and names none (`candidate_preparation_failed`; the second one also
  `candidate_preparation_given_up`, and says that the job goes on without what the recipes
  leave, and what the comparison that follows will say of the candidate: `candidate_not_built`
  or `candidate_preparation_limit_reached`, see below), and from a preparation of the candidate
  that failed until one with every recipe
  passes, a delivery has the gap `candidate_preparation_not_passed` (`evaluate_acceptance`). The
  mainline's step after
  the second failure is still the comparison, and after a comparison that regressed a repair:
  no stop is made for an environment that cannot be prepared.
  One case comes first: a second failure the job can attribute (`freeze.build_owner`). The
  recipes declare their `inputs`, the candidate holds something of each declared path (a build
  whose entry a later scope writes fails for that, and no author is told), the recipes passed on
  the original, a scope of the plan's partition owns original files among the declared paths
  (the one that owns the most of them; the earlier one where two own as many), and no scope
  that owns such files is still to be written (`unwritten`). The event then
  names that scope and no longer says that checks fail "not for the candidate's code", the
  preparation's result names it too (`author_scope`), and the mainline's next step is
  `run_agent(role=implement, scope=<that scope>)` (`strategies.advice._build_call`): an
  implement call, so the layers of a first implementation (in parallel mode its groups) go on
  after it. The call is given
  `feedback.preparation_failure`: a note and, for at most 3 recipes that did not pass, the
  `prepare-N` id, the status the job gave it and at most 5 `places`, each `{"where", "type"}`
  (`freeze.build_failure`, `freeze._places`, `authoring.request_feedback`; event
  `candidate_preparation_author_call`). No text of the output reaches an author. A recipe runs
  in the candidate's worktree, beside the verifier's tests, and it runs the candidate's own
  build files, so what it prints can be a test's text (a build file that prints one, a compiler
  that quotes the lines around an error); the first form of this step handed over the end of
  the output, and a test reached the next author that way. A place is therefore of a closed
  vocabulary, as every other word an author gets from a run (`failure_digest`): a Python error
  the output states, as `failure_digest` reduced it when the recipe ran (`where`: file:line in
  function, `type`: the exception's class), or a compiler's error line at the start of a line
  (`<file>:<line>:[<column>:] error`, `<file>(<line>[,<column>]): error`, also `fatal error`;
  `where`: file:line, `type`: that word; the message is never read). The file must be one the
  candidate's author wrote (the candidate's record of its generated files, never a file of the
  verifier's), for a compiler's line with the bytes the candidate was saved with and a line it
  has. So what prints the output chooses among the author's own file names and their line
  numbers. A build whose output has no such line (a linker's error, a tool with another form,
  a recipe that fails for the machine) names no place: then no author is called and the event
  says so (`unplaced`). No step, result or context of a controller holds the places or the
  output. Any `run_agent` call that names the scope while the failure stands (the
  drafts are still that candidate) carries the same; calls for other scopes, for capabilities,
  a reviewer's and a workspace's carry none. The mainline makes one call for a failure: none
  where a call for the scope already began on the same build files (the artifact's
  `inputs_sha256`), after 3 such calls in a job, while requests of a split wait to be written
  again, where the owner's attempts would not cover the layers (in parallel mode the groups)
  still to be written, or in a
  pair's draft job (its main job prepares the candidate it takes over). Where the job cannot
  attribute the failure, the event says why no author call is made for the build alone
  (`freeze.NO_AUTHOR`). Whether or not that call is made, a candidate that was not built has
  regressed (below), and each repair of its comparison carries `feedback.preparation_failure`
  too, whichever scope it names (`freeze.unbuilt_told`: the same recipes and places, and
  `changed_source` where a recipe wrote into the candidate's files).
  An owed preparation with every recipe that passes and leaves nothing (of all the recorded
  entries not one is there: `prepared_in_place` 0, which the artifact keeps too) is a public
  event, `candidate_preparation_left_nothing`, which counts the entries and names none: a recipe
  keyed to a path of the original that the candidate does not have exits 0 without building, and
  every check that needs the product then fails for it. "Nothing", not "fewer than recorded":
  the record is cumulative, and a candidate whose build rightly leaves one entry fewer would be
  reported after every save. It is said once for preparations in a row that left nothing; the
  job goes on as before (recipes that build nothing from a candidate are right where the
  selection retired what they build).
  An owed preparation whose recipe changed the candidate's source, or left a
  file beside it that Git does not ignore, does not end the worker as any other such preparation
  does: the worktree is returned to the sealed candidate as a resume returns it, the preparation
  is a failed one (`changed_source`, event `preparation_changed_source`), and the job goes on.
  Returning the worktree removes every file that Git neither tracks nor ignores there and then
  every directory this leaves holding nothing, so a directory a recipe made and left such a file
  in goes with the file (it is then due again, as any recorded entry that is missing); what Git
  ignores stays. One case still ends the worker: a file that Git neither tracks nor ignores lay
  in the worktree before the recipes ran. Returning the worktree removes it too, the worktree
  is then not what the preparation found, and the preparation raises as it did (no author's
  file can lie there, and such a file ends the job at its next step whatever a recipe does).
  Recipes that leave nothing where integration deletes are due all the same, for a candidate
  that holds other files than the newest preparation of its worktree ran on (its artifact's
  `tree_sha256`: one digest of the files the worktree held when the recipes began) while none
  with every recipe was made for the worktree as it stands; `preparation_due` then says
  `changed`. What recipes build where integration leaves files alone (`build`, `dist`, `target`)
  was otherwise the build of the freeze, made when the candidate's worktree held the original's
  source: a check that ran a program or imported a module from there ran the original's code and
  passed on any candidate. The recipes run in the candidate's worktree, where such a directory
  survives, so a build tool rebuilds what the changed files need. A tree the recipes ran in
  already owes nothing (a save that was refused, a candidate restored to the files prepared
  last), and a job whose preparations were recorded without the digest keeps the rule it began
  under. In a fork a preparation of before the fork ran in the worktree of the job it was forked
  from: the fork's own worktree holds nothing a recipe built, so one is due there for the same
  files too. Nothing is ever due without recipes, before the seal, before the first candidate or in
  a fixed job's shared worktree. A candidate whose preparation did not pass was never built
  (`freeze.not_built`: the newest preparation with every recipe that passed ran on other files,
  or none ever passed in its worktree, and the recipes passed on the original). What its worktree
  holds of an earlier build is of other code, wherever it lies, and a build that takes its
  products away leaves nothing: no check can say anything of it, and `compare_behavior` runs
  none (`job_tools.verify._not_built`; its result says `not_built`). **A candidate that does
  not build is a wrong candidate, not an unmeasured one**: where every recipe that did not pass
  failed by its own exit, or a recipe changed the candidate's source, every retained check has
  failed for the reason `candidate_not_built` and the comparison is `regressed`, whatever path a
  check's program has and whichever way its command starts it. It is an executed failure of the
  repair policy (`failure_kind` `candidate_not_built`): the mainline's next step is a repair,
  whose author is told which recipes failed and the places in its own files that their output
  names (`freeze.unbuilt_told`, `feedback.preparation_failure`; places and never text), until
  the owner's limits end the repairs. The one exception: a recipe that was ended for a limit (its
  time, its memory) or could not be started says nothing of the candidate, and the comparison
  is `unverified` for the issue `candidate_preparation_limit_reached`, a gap and no regression.
  The comparison is what it always was (its checks run; a failed preparation is a gap of the
  delivery alone) after a preparation of these very files that passed (a failed call by hand
  after it), in a job whose preparations were recorded without the digest, and where the
  recipes did not pass on the original either. A check that starts a program the original's
  preparation built has failed for `candidate_not_built` too where the candidate's preparation
  passed and left no such program, as the same command behind a shell fails for a program
  that is not there.
  What such recipes build is no frozen input of a job's own trees (`verification.built_programs`,
  asked only by a job with recipes and a worktree for each tree, `job_tools.builds`, once for the
  words of all checks of one reading). Where a word of a check's command, with a directory part
  and at whichever place, names a file of the tree that Git ignores, the baseline records the
  file's digest beside `"built": true` among the check's inputs, so its path stays the
  verifier's; a link to such a file, with both inside the tree and ignored, is no input. The
  environment names each by its place (`executables` for the word a check starts,
  `built_files` for a later word). A job holds its own trees to everything else
  (`verification.held_inputs`), so each tree's own build is no changed input and no changed
  environment, and a tree in which Git no longer ignores what stands at such a place has
  another environment. One that the check declares among its `inputs` is frozen by its bytes.
  Whoever reads such a job's checks' inputs in a tree its preparation ran in asks with the
  same word (`verification.job_programs`) and of the same reader: the capture, the reuse
  guard's fingerprint, the seal's protection, and the readiness audit the job makes of a
  later plan in the original's worktree (after a design, after `settle_untested`, for a
  contract its owner authorizes, for the coverage a controller observes). Whether the inputs
  can be read at all is one question (`verification.unread_inputs`), which that audit and the
  trial before a job both ask, so neither refuses what the other reads; a capture stops where
  it names a check.
  Outside a job (a capture and a comparison by hand, a verification bundle, which states the
  bytes) nothing is read as built, and every file a command names is held by its bytes, its
  place, its size and its time. A pair's draft job that only writes (no
  parallel mode) observes nothing and does not take the step.
  Until that preparation has run, `run_checks`, `compare_behavior`, `check_installation`,
  `compare_performance` and `run_benchmark` are blocked, whoever calls them, with a reason that
  counts what is missing and names `prepare_environment` (`job_tools.verify._unprepared`):
  nothing observed on a candidate that lacks what the recipes leave is evidence of its code.
  The revision: every preparation of the candidate records what it left beside the source
  (`left` in its artifact: the number of entries the next save would take that are no file of
  the candidate, and one digest of their names, so the bound of 500 on `prepared_files` does not
  reach it; names only, never what a file holds). A preparation that was due and ran every
  recipe leaves the candidate's environment revision as it was (`revision_kept` in its result
  and artifact) when it left what the preparation in force left: the newest preparation of the
  candidate that returned, where the revision it ended under is the one the candidate has. That
  is so when every recipe ended as it ended then (so that one ran every recipe too), neither or
  both changed the source, and the same entries lie beside the source, were they none. The
  revision is still sealed before the recipes run, so a preparation that is interrupted counts,
  and given back when it ends so. Such a preparation put back what the observations under that
  revision were made with, which may be less than everything ever recorded (recipes that build
  less beside a candidate than beside the original, or nothing), so evidence of the same code
  stays current: a candidate that is restored, selected again or saved with unchanged files
  keeps its comparison, its installation check and its measurement (`ledger.current`), and
  saving a candidate again is no way to a second reading of it. Every other preparation
  advances the revision as before: one that left another entry or one fewer, one whose recipe
  ended another way (the first that passes after one that failed: what was observed in between
  was observed without what the recipes leave), one that follows a preparation with some of the
  recipes or one that did not return, one of some of the recipes, and every call that was not
  due (an agent's or the owner's own). What is due is still every entry ever recorded: a job
  whose recipes can never build one of them beside a candidate prepares after every save, and
  after a saving tool that did not return (it cannot be told from one that integrated), and
  keeps its revision each time.
- `capture_baseline(force)` runs on the original through `baseline_guard.capture`: a saved
  baseline of the job's plan whose fingerprint still holds is reused (`reused: true`,
  `executed_checks: 0`, the same artifact id, nothing written); one whose fingerprint holds and
  that was captured for another plan (the job settled since what it cannot verify here) is not
  handed back: a job in parallel mode with `widen` binds what it observed to the plan it has now
  where a capture would read the same of that plan (`rebound: true` beside `reused: true` and
  `executed_checks: 0`; a new `baseline` artifact whose record says `rebound_from`; no check
  runs), and any other job captures, as does such a job where a capture could read something else
  of the plan, where the plan is stale, and where the saved record says of a check or of a knockout
  pair that it ended in a way a capture does not find again (it ran out of its time, could not be
  started, was ended by a stopping signal, got no GPU while the queue was busy, ended on the
  matrix's budget), that the runs of one check did not end alike, or something that nobody has
  placed (`capability_verification.FOUND_AGAIN`); otherwise the original's checks run and the record is saved as
  a `baseline` artifact (its wrapper in `baselines/`, its original baseline in
  `original-worktree/.nanolize/baselines/`). Before the seal it also writes
  `baseline-result.json`, which `design_leaf_tests` and `seal_contract` read and freeze. The
  result says whether the baseline is a usable oracle the seal would keep (`usable`: safe and
  without `freeze.baseline_problems`; null under a diagnostic contract), the `problems` (checks by
  alias), how many knockouts it did not evaluate (`knockouts_not_evaluated`: pairs of a check and a
  leaf its matrix left `not_assessed`), the selected leaves without a valid test
  (`leaves_without_valid_test`, capability ids, at most 50) and how many cases of the original's
  checks are doctests of production docstrings (`docstring_example_cases`). It also says whether
  the fingerprint the baseline holds for is complete (`fingerprint_complete`). For an incomplete
  one, `unmeasured` counts what could not be measured by reason code (the baseline's record names
  each thing under `unmeasured`: `kind`, `name`, `reason`) and `recapture_after_preparation` is
  true: no capture reuses that baseline, and once the candidate's environment is prepared no
  comparison uses it, so the original baseline is captured again then. An event says the same
  when the capture ends (`baseline_fingerprint_incomplete`): it costs that one capture and is no
  failure of the job. A link whose name is a native binary's and that leads to a file of the
  tree (the links a build leaves beside a versioned shared library) is measured by where it
  leads (`baseline_guard._file_link`) and leaves the fingerprint complete. A baseline captured before the seal
  that is no usable oracle (`usable` false) is said in an event too when the capture ends
  (`baseline_unusable`): the job goes on and seals on it when no later capture is usable, and
  whoever runs the job reads that now, not after the whole freeze in the seal's event. The draft
  job of a pair designs no tests, so its baseline is no oracle wherever a selected leaf has no
  check of the original: where that is all (its readiness audit holds nothing but
  `selected_leaf_checks_missing` and `behavior_output_contract_missing`, its main job's audit holds
  neither, the capture found no issue and every check it counts on passed), the event has the code
  `draft_designs_no_tests` instead and says that this is expected and that nothing of the manifest
  is to be corrected; the scope check's class `readiness` marks the same audit of the draft job
  with `expected: draft_designs_no_tests`. Any other draft job says `baseline_unusable`. Both
  events name the kinds, in codes and counts, never a check: the kind of each problem with how
  many checks or selected leaves it concerns (`leaves_without_valid_test`, `no_behavior_contract`,
  `retained_checks_not_passed`, `no_stable_output_comparison`), then the issues the baseline's
  record holds with how many checks each names (`preexisting_failure`, `flaky_baseline_check`,
  `unstable_baseline_output`, `tree_dependent_output`, ...), as in "1 problem, named in this
  step's result: no_stable_output_comparison for 2 checks; issues of the baseline:
  tree_dependent_output for 2 checks". One more event when a capture ends counts the output
  checks whose output depends on the tree they run in (`tree_dependent_output`), also where the
  baseline is still a usable oracle, and says the rule: a candidate's output is read with
  the path of the original's tree where it printed the path of its own; what still differs in
  the streams that differed in the copy is a regression, what does not stays unverified. It
  counts apart the checks that cannot be read so (in a copy whose path is as long as a
  candidate's the original's own output differed by more than that path: the tree's base
  name, a line laid out by the length of the path) and those that could not be looked at so
  (no copy of that length could be made, because the directory in which the job makes its
  copies has a path as long already; a shorter temporary directory, or a job directory with
  a longer path, lets the job compare them). What a candidate prints in those streams is
  held against none, so they are judged by exit status and cases alone. Whoever wrote such
  a check can change it and submit again before any author is called. Where no private copy
  of the tree could be made, or a check ended otherwise there than in the tree, the checks
  were not asked, and an event says how many (`tree_dependence_not_asked`). Only the freeze of a job whose candidates
  run in another worktree asks (not a fixed job, not a capture by hand). A directory link in the tree is
  measured by where it leads when that is a directory of the tree that is measured where it is
  (the link's text names it with no other link on the way, and the walk for native binaries
  enters it): a build that links a package's data directory to the checkout's leaves the
  fingerprint complete. A link that leads out of the tree, to or through another link, or into
  an environment or tool state is unmeasured (`unfollowed_directory_symlink`).
- `seal_contract` freezes `baseline-result.json` only while a comparison would use it: one captured
  at another revision of the original's environment (the original was prepared since), or whose
  fingerprint no longer holds (what its checks read changed), is refused (`blocked`, nothing
  written; the reason says which; an unsafe baseline is refused too). A `capture_baseline` makes it current, without `force`: the guard
  reuses only a baseline whose complete fingerprint holds now. The candidate's preparation leaves a
  baseline of a complete fingerprint sealable, as it leaves it reusable (one of an incomplete
  fingerprint holds only within the candidate's revision it was captured at, as for a comparison).
  The default step captures first (`advice.step` when the records show the revision changed; the
  worker, which fingerprints, before it takes an advised seal: `advice.taken`). The fixed pipeline
  captures once and seals what it captured. A controller job's seal returns `caps` (`acceptance.seal_caps`):
  the delivery-status caps certain at the seal, each a gap of the delivery report that `closable`
  says no tool can close on the best a candidate can show, with its `reason` and what it is about
  (aliases, capability ids or counts): `installation_not_passed` (`not_configured`, or steps the
  owner excluded here), `owner_delivery_checks_not_passed` (checks so excluded, where the job's
  checks run on this machine), `original_coverage_incomplete` (`coverage_incomplete`,
  `baseline_unusable`, and the checks the original failed, ran unstably or that are excluded:
  `failed_on_original`, ...), `current_full_behavior_comparison_missing_or_failed` (`no_valid_test`:
  a selected capability that no check covers at all leaves every full comparison of the contract
  unverified; not one whose only check also covers a capability left out, which the owner may still
  adapt), `behavior_obligations_incomplete` (`no_valid_test`, `no_criterion`,
  `no_case_on_original`), `original_checks_not_verified` and, in a job with performance
  acceptance on, `performance_not_measured` when no comparison can measure against the sealed
  performance contract: it has no criterion (`no_criteria`), the job froze none (`no_contract`),
  the design of its benchmarks did not run to its end (`design_not_run`) or the file is no
  contract (`contract_not_readable`). Not where the contract has no criterion and nothing was
  owed one: each of its claims is not applicable, or cannot be measured as the plan showed
  when the job was submitted, and the manifest declares no command claim that no claim names
  (a command claim that stands alone is owed a measurement by itself). Such a job has no gap
  of performance, so no cap. The
  context's `acceptance` still shows the gap as `not_measured` and closable until the first
  `compare_performance`, which measures nothing and records which of the four it is. Each keeps
  the delivery at
  `completed_with_gaps` at best. The caps are computed once the checkpoint is sealed: when that
  fails (`freeze.UNCOMPUTED`: a record that cannot be read whole, a bug), the seal stands and returns
  `caps: null` with `caps_reason` (the error's kind alone), and the context's caps are then
  empty; a stop that arrives meanwhile still stops the call.
- `design_leaf_tests` commits accepted tests on the original (a new commit), seals the original's
  new tree and makes the plan again with them. It ends there and captures nothing: its result
  says `recapture_owed` and what it committed (`committed`: `tests`, `scenarios`, `performance`,
  counted), and one event (code `designed_tests_baseline`) says how many files were committed and
  how many checks the capture will run (the count files of a job with performance acceptance on
  are said apart: they run there too, as count checks, and no knockout is made for them). The
  baseline on record is then one of the plan before the
  design, and the job owes a capture: `freeze.capture_owed(state)` says why (the job's records
  only: the baseline's `plan_sha256` against `plan.json`; in a controller job also what
  `freeze.stale` reads), the default step before the seal is `capture_baseline`, and
  `seal_contract` is refused until it ran (both layouts). That capture is the ordinary step: a
  job can be held before it, wait in it and make it again, and designs made in several calls pay
  it once. It settles the designs since the last baseline. When it returns, the baseline holds
  their tests, the job's branch is fast-forwarded to their commit, and one event (the same code)
  says how many selected leaves are still without a valid test. When the original changed
  under it (`baseline_guard.OriginalChanged`: a designed test left a file in the original's
  worktree, above all), none of them is kept (`execution._drop_designs`): the original is back at
  the commit before them, `plan.json` is that plan again, each design call's record lists its
  files among the rejections (`original_changed_in_baseline`, round `baseline`), the original
  tests they stood for are unverified again, the performance contract is written again without
  their files, one event says so (`designed_tests_dropped`), and the capture's result is the
  baseline of the plan the job is back on, with `designed_tests_dropped` (`tests`, `performance`,
  and `reason`: `original_changed_in_baseline`).
  And when it returns with a retained check of the project failing on the original that passed
  in the capture before the designs (`execution._designs_break`: a type check, a lint, a build, a
  run of the whole suite, which reads a designed file it was not told of; a designed TypeScript
  file passes vitest, which takes the types out, and may fail `tsc --noEmit`), the job has put
  the cause there itself, and does not go on with a check that "failed on the original": the
  designed files go again (`execution._drop_breaking`). Those of the leaves whose files the
  failing checks' output names, where every failing check names one and other leaves are left:
  the other files are committed anew on the commit before the designs, and the capture is made
  once more with them (the result's `designed_tests_dropped` then has `kept`, and its `reason`
  is `breaks_retained_check` whether some stay or none). All of them, as
  when the original changed, where it cannot be told, where a design also committed
  performance files, or where a check still fails after the first drop. Each file that went is
  among its call's rejections (`breaks_retained_check`, round `baseline`, with the lines the
  check said of it), one event says so (`designed_tests_break_check`), and a leaf whose files
  went stands without a designed test, which `untested_capabilities` settles. A designer reads
  this rule before it writes, after the harness's steps in its instructions
  (`test_designer.prompt`; a designer of vitest files one sentence more on types,
  `test_designer.vitest`); no reviewer reads it, and no file is vetoed for it. No round follows
  in which a file that went could be corrected; a design call made later (below) designs for
  its leaf as for any leaf without a valid test. Only this capture drops files for a broken
  check, the capture of a job that keeps its original in a worktree of its own: a fixed job
  captures again after its design too and takes nothing out, and a design made outside a job
  has no capture, though their designers read the same sentences.
  And when it returns with a designed check of those designs that did not pass in it
  (`execution._designs_fail`, by the capture's own record: the check failed, it ran out of its
  time, or it passed and a repeated run did not end the same way or, for a scenario file,
  printed something else; a file of a compiled language also where its build failed or ran out
  of time), those files go again, they alone (`execution._drop_failing`). These three and no
  other row: a file that goes is gone for good, so a run that gave no verdict for a reason that
  is not the file's drops nothing and stays what the capture always made of it. That is a run a
  stopping signal ended on both of its starts (`check_executor.stopped_twice`: it reads "failed"
  with the signal as its exit status), the check's first run or a repeated one (the record of a
  repeated run keeps the mark, and a row that passed and whose repeated run was stopped twice
  did not vary), one that could not be started, a compiled file
  whose toolchain is not where this capture's checks ran, one that broke a runtime rule or
  printed more than its limit, and a check that never ran (its batch got no GPU, its owner
  excluded it). The ends that give no verdict for a first run give none for a repeated run of a
  check that passed: one that was stopped twice, could not be started (also for want of its
  toolchain) or never ran for want of its GPU is left out of the comparison, and where no
  repeated run with a verdict is left the file stays. A repeated run that broke a runtime rule
  or printed more than its limit is a verdict: the file did something else that time, and it
  varied. And time is asked twice: a file that ran out of its time, or whose repeated
  run did (a time-out, no difference between runs), is not taken out by the capture that saw it.
  One run over the limit says little of a file: a compute node that has not read the project's
  files takes most of a minute longer for a first run, and a capture that runs one check at a
  time makes one run of each. The record of the waiting designs names the file
  (`timed_out_once`, with the capture it was seen in), an event says so, the capture is made
  once more with every designed file (made, never taken from a saved one; the result counts it
  under `captured_for_time`, beside `captured_again` for a node kind that moved). Where another
  file went in the capture that saw the time-out, the capture after that drop is the one that
  asks the file that waits; it would be made without the time-out too, and the result does not
  count it. Either way that capture is
  the first verdict the job has of the file, so the file is asked everything there: it goes
  where it does not pass there either, for a failure and for a run that varies as for a second
  time-out, and it stays where it passes. A row there that says so for time is of a run of the
  file alone, in every kind of capture. The second asking is a whole capture (every retained
  check and every knockout); one more run of that one check inside the capture that saw the
  time-out would cost the time of one run, and is not built. The trial of the design had passed each of them, in a
  private tree and in copies of it; this capture is the first run of a designed file in the
  original's worktree with every other designed file committed there, and for a job in parallel
  mode that widens it is the only one, since such a job no longer runs its accepted files once
  more together before it commits them. Before, such a check stayed in the baseline as one the
  original does not pass: no criterion for any candidate, and a baseline on which no delivery
  is a success. Now the other designed files, also those of the same leaf, are committed anew on
  the commit before the designs with the designs' performance files, each as the designed commit
  holds it, byte for byte and with its mode (the performance contract names the new commit and
  is otherwise as it was: its digests of its files hold there), and the capture is made once
  more with them. That is asked once: the record of the waiting designs says so
  (`failing_dropped` in `design-pending.json`, written where files went and where files only wait
  for their time), and a designed check that does not pass in the capture made once more stays
  as that capture finds it, as every such check did before; only a file that waited for its time
  still goes there, where it does not pass in the capture made for it, and the baseline is
  captured one time more with the others. A
  check of the project that the remaining files break is still asked of that capture, by the
  rule above. Where no designed file and no performance file is left, the job is back on the
  plan and the baseline it had before the designs. Each file that went is among its call's
  rejections (round `baseline`, with the trial's own code for it, `not_passing_on_original` or
  `not_repeated_identically`, `ended` with how the file ended there (`failed`, `timed_out`,
  `varied`), what the capture showed, and under `failure` what the failing run reported where
  the harness kept any), one event says so (`designed_tests_fail_baseline`), and
  the result's `designed_tests_dropped` has `reason` with that word beside `tests`,
  `performance` and `kept`. Where files went for more than one of the three causes in one call
  (a designed file failed, and a check of the project still failed in the capture made once
  more), `reason` is the first cause, `also` lists the others in order, and the counts are those
  of all the drops (`freeze.DROPPED_FOR` holds the three words). The run page says of such a
  capture how many designed files went and why, in its own words for each cause, and how many
  designed tests stay; the design is a gap there only where none stays (before, the page said
  of every capture that dropped a file that the original had changed, also of one that kept the
  other files, and showed the design as a gap). A check that passed and repeated and is no
  valid test of its leaf is none of them either: that is the leaf's coverage. A leaf that is
  left without a valid test because its file went is settled as it was while the failing check
  stayed in the baseline: `settle_untested` is told of it (`execution._failed_in_capture`, by
  the rejections that say how a file ended) and reads the leaf as one whose check did not pass
  on the original (`original_check_failed`, the environment's), also where the leaf's other
  checks all need hardware that is not here (its file ran here). The settle keeps such a leaf as
  the original's code, with the advice to repair the environment and run again, where the
  policy `drop` would leave out a leaf that nothing was designed for. Two jobs settle nothing
  of it, and there the leaf stays an author's with no valid test: one whose owner's policy is
  `rewrite`, and one that had settled before this capture (`settle_untested` runs once in a job).
  A pair's record of what its gates lost to time lists a file that ran out of time or varied
  there under the capture, as it listed the row. This rule is the capture's and holds in every job that keeps
  its original in a worktree of its own; where a design still runs its files together before
  the commit it has little left to find.
  Any other end of that capture leaves the designs waiting, and the capture is made again. A
  fixed job's design ends at its commit too, and its capture runs again in its one worktree when
  a design owes it (or with `force`; any other second capture before the seal is refused).
  Before the seal `design_leaf_tests` may be called
  again: each call designs only for what is still open (leaves the newest baseline leaves without
  a valid test, but those a design since that baseline committed a test for, the leaves of C/C++,
  Rust or Go source that the job has a build shell for and whose tests that baseline found valid
  only without knockout evidence, each once (`design_targets`' `unassessed`: a test of the leaf's
  own language is designed for it, and its own checks keep counting), original tests still
  unverified to migrate, and with `scenarios: "all"` leaves no
  earlier call gave a scenario designer), and `leaves` (capability ids of selected leaves) narrows
  that to the named ones. A call given `leaves` lists those it gave no designer, by why
  (`not_targeted`, `execution._untargeted`): `awaiting_capture` (a design since the last capture
  committed a test for it, and only the next capture says whether it still lacks a valid test),
  `awaiting_knockout` (its test lacks only a knockout
  the baseline's time ran out before, which `capture_baseline` still lists among
  `leaves_without_valid_test`), `carried_without_test` (the manifest carries it for want of a valid
  test), `carried_for_scope` (the manifest carries it with `needed_by_scope`: the selected scope needs
  it, and no test is designed for it), `has_valid_test`, `exempted`, `designed_before` (a scenario
  designer, given once a leaf), `scenarios_not_offered`, `not_assessed`, and for a leaf of C/C++,
  Rust or Go source whose tests are valid only without a knockout of its code, which a design
  would give files of its own language: `no_build_shell` (the tree gives that language no build
  shell), `knockout_units_missing` (the build shell builds none of the leaf's source files by
  itself), `knockout_units_unavailable` (the language's toolkit cannot say which it builds),
  `toolchain_not_available` (the programs that build the language are not there for the job) and
  what an earlier call's first build of the language found (`build_failed_on_original`,
  `shell_fails_in_edition`, `not_collected`); a name that is no
  selected leaf blocks the call. A call with no target returns `not_run` with the reason (`no_target`;
  `design_off`, `no_knowledge`, `no_test_template`, `no_runner` and `design_stopped` say why no
  designer ran otherwise; so do `test_runner_not_installed`, with `runner`: the test runner the
  command for one designed test file names, the `file` it names and where it was `looked` for,
  and `designed_form_not_available`, with `runner`: the test runner the command starts, for
  which no test file is designed yet). A call that ran designers lists `per_leaf` (at most
  50 leaves in id order, `per_leaf_omitted` counts the rest) what each leaf it gave a designer got:
  the tests `accepted` and `pinned`, the `rejected` ones by reason code (the first of a rejection's
  reasons; never the text a session or reviewer wrote), the scenario files apart (`scenarios`),
  and how its original tests to migrate now stand (`migration`: `migrated`, `excluded`,
  `unverified`); whether a leaf still lacks a valid test is the next capture's to say
  (`leaves_without_valid_test`). It counts its agent sessions (`sessions`:
  `started`, `completed`, `failed` by the status of their receipt), and its event says how
  many of the files it did not accept a reviewer refused and how many were not reviewed.
  `design_stopped` is a failure of the design itself, which the job goes on from; a worker's stop
  that arrives meanwhile (`execution.WORKER_STOPS`: its watchdog's `ResourceTrackingFailed`, a hold, a
  cancellation) still stops the call. Each call works in a directory of its own
  (`design/`, then `design/call-<n>`) and names its checks apart, and `designed-tests.json` keeps
  every call's record: one call's as it always was (with the `leaves` it gave a designer); from
  the second on, every record under `calls`, and at the top what a reader of one record reads,
  over all calls (accepted, pinned and rejected tests, runner failures, leaves, the refused files
  no designer was asked to correct, `unrevised`, what the design of performance files left in a
  job with performance acceptance on, and the migration
  counts as the record of the original checks says them now). A call's own record also names
  the languages among C/C++, Rust and Go of which no file could be built where the job's checks
  run (`languages_not_designed`: for each its `status`, such as `toolchain_not_available`,
  `build_failed_on_original` or `shell_fails_in_edition`, the `detail`, its `leaves` and those
  of them that were `asked_with_the_one_command` instead; one event a language carries the
  status as its code); from the second call on it stands in that call's record under `calls`,
  not at the top. No design is refused for the
  time the job has left (a setting `freeze_reserve` once refused a controller's second design;
  the mainline designs once, for every target, and a later call is its owner's).
  A call that did not return keeps nothing the job reads (a stop or a hold of the worker, a
  compute node that could not be used under a trial of a pair's main job), and the step is taken
  again in a new directory. Its sessions are not paid twice: every designer and reviewer session
  of a job's design call has a key, one digest of everything it reads (`session.json` beside its
  `workspace` and `runner`: its role, prompt and payload without the time limit it is told, the
  answer's schema, the files put into its workspace, the tree object of the private tree it is a
  copy of, the runner as its record names it, and for the whole call the original's commit and
  environment revision, the plan's digest, the leaf test policy, the call's targets and the
  running nanolize). A session
  whose key is that of a session which an earlier call that did not end `completed` takes that
  session's answer and, for a designer, the files it left in its leaf's directory, and no
  runner is started (`design_sessions`, `leaf_test_design._run`): its `runner/run.json` says
  `taken_over` (from where, with what it used there), holds no time and no usage of its own, and
  no `request.json` stands beside it, so `sessions` counts the sessions the call started. The
  call's record says both numbers (`sessions_taken_over`: `taken_over`, `ran`) and so do two
  events (`design_taken_again` when it begins, `design_sessions_taken_over` when it ends). Only
  sessions are kept: every trial, the review of what changed and, where the design makes one (a
  job in parallel mode with `widen` makes none), the run of the accepted files together run
  again. A session that ended any other way, one whose key cannot be told (a
  tracked file of the tree differs from its commit) and one that follows a call which ended
  run as before; an earlier session is taken over once, and one that started with less than its
  role's full time (the design's window was closing; `limited` beside its key) is no source. A
  call ends (`ended.json` in its directory) once its record is written, and the calls it took a
  session from end with it, not before: the step has its result, and a design the job makes
  later is another design. A call that leaves on an error ends too, and with it every call it
  could take from, since an answer it read may have caused the error whatever its class:
  `design_stopped` for what the design refuses (not for an error of the machine), and every
  exception the call leaves by. Otherwise a retake would take the same answer and leave the same
  way each time. Only what is known to be the machine's or the job's own doing keeps the call,
  and the calls it could take from, what a retake takes from (`execution._interrupted`): a stop
  or a hold of the worker, the loss of the compute node the job is bound to (in a job bound to
  none it ends the call, in the design's own handling as outside it), an interrupt, and an error
  of the machine (`OSError`: no room for the record, a file that cannot be read), also one raised
  after every session completed (`execution._design_call`). The key
  also holds how often the original's environment was prepared: a designer runs its drafts with
  the binaries the original's build left. A job whose design was never interrupted reads no key
  and copies nothing.
- **How far a long step is.** While `capture_baseline`, `design_leaf_tests` or
  `compare_behavior` runs, the job's
  public record holds `step_progress`: `tool`, `updated` and what the step says of itself. A
  capture says its `stage` (`checks`, then `knockouts`) and, of the knockout matrix,
  `knockouts`: `pairs` (`declared` or `undeclared`: the stage of the matrix), `leaves`,
  `leaves_done`, `kills_to_confirm` (behavioral kills that still run once more: alone, or, where several
  knockouts run at once, first beside the other leaves' kills for a check the baseline marked
  `parallel_safe`) and
  `budget_ends` (when the budget of the matrix is over); on a compute node the matrix is one
  batch, and the field says `place: compute_node`, the leaves and when its time ends. A design
  says the same of the knockouts of its trials. A comparison says the stage `checks` and
  counts them in `checks`: `total`, `done` (the checks whose result stands: a pass in a private
  copy that observed what the baseline did, or the check's run in the tree), `at_once` (how
  many may run beside each other now: the checks the baseline marked `parallel_safe` run in
  copies, as many at once as the job has check workers; the others, and the ones a copy did
  not settle, run in the tree one at a time) and, where a compute node runs the batch,
  `place: compute_node` with `total` and the node's `at_once` alone, since how far a
  scheduler's job is cannot be told from here (`verification.PROGRESS`,
  `job_tools.verify._counting`). The field is written at most every five
  seconds (and when the stage changes, or a comparison's batch turns to another phase: its
  `checks` say another `at_once` or `place`), holds counts, stage names and times only, is taken out
  when the step ends, however it ends, and is no event: the events of a job's course are as
  they were (`execution.step_progress`, `freeze._telling`).
- `compare_behavior` compares with the newest saved baseline the original's current fingerprint
  supports for the binding's contract and both environment revisions (`freeze.original_baseline`,
  which verifies its files), and its result names that baseline artifact. With none it is
  blocked ("run capture_baseline").

**The fingerprint** (`baseline_guard.py`) covers what the original's checks read: the original
tree, the check definitions with each check's scope and the leaf test validation policy, the
declared verification inputs, each check's interpreter, executable and environment with the
installed distributions' metadata, native binaries anywhere in the tree (git-ignored build
outputs included), files a check's argv names that the tree does not bind, the contract and the
original's environment revision. Environments inside the tree (`.venv`, `site-packages`, caches,
any directory with a `pyvenv.cfg`) are not walked for native binaries: their interpreter is bound
by its probe. Fingerprinting hashes files and asks each check's interpreter for its metadata (it
needs execution authorization); it never runs a check or imports the target.

- An incomplete fingerprint (an interpreter that did not answer, a missing executable, a
  directory link not followed, a file too large to hash) never justifies a reuse, and a baseline
  saved without a fingerprint is never reused.
- A fingerprint that changes while the original's checks run, or while a candidate is compared,
  raises `baseline_guard.OriginalChanged`: the observation is not kept, the line is an `error`
  and the job stops, resumable. After the contract is sealed the resume starts from the job's
  checkpoint. Under the job's first baseline capture there is none yet: a controller job is then
  `paused` (`waits_for: original_changed`), and its resume continues the freeze at
  `capture_baseline`, after the freeze steps its earlier launches completed (nothing rolls a
  freeze step back before the first checkpoint). Only where that launch can go on: the step that
  stopped is `capture_baseline`, which keeps nothing unless it returns, and the original's
  worktree is still the tree the job sealed. A capture that changed that tree (a check left a
  file in it), and the capture inside `design_leaf_tests`, which follows a commit on the
  original, end the job, as anything else does that stops a freeze between its workspace and
  its first checkpoint. A tool called by hand on the paused job leaves it resumable.
- Where the checks run on compute nodes, the kind of node is part of the fingerprint's
  environment, and until a job has a baseline the kind its probe ran on does not bind it. A
  batch of the first capture that reaches no node of the expected kind runs nothing: the job
  settles on the kind the batch landed on and the capture begins again
  (`check_executor.first_baseline`; twice at most for a job; `node_kind_moves` in the tool's
  result, `node_moves` in `check-executor.json`, an event with the code
  `check_node_kind_moved`), so no capture runs on one kind only to be dropped for having begun
  on another. A fixed job moves the same way under its one capture. Once a job has a baseline,
  a batch that ends on another kind is a change like any other.
- A capture whose checks ended on another kind of node than it began on, with nothing else of
  the fingerprint changed, raises `baseline_guard.PlaceChanged` (an `OriginalChanged`: the
  capture is not kept). It needs no repair, only another capture, so a job's first capture is
  made again by the job itself, twice at most (`captured_again` in the result, an event with the
  code `baseline_captured_again`), and only then stops as above: the `original_changed` pause
  then says how many captures were made, and a resume makes the next. Any other change, and a
  later capture, stop the job at once.
- A batch of checks that waits for a compute node says so in the job's events, which leave the
  status and the phase of the step that sent it as they are: `batch_queued` once it has been in
  the queue for 20 seconds, or for the owner's `queue_timeout` where that is shorter (the
  scheduler's job, what the batch holds, what it asked for and how long it may wait),
  `batch_started` (about how long after its submission it was seen started,
  as the job saw it by asking the scheduler every two seconds) and, once for a batch,
  `batch_waits_long` when it has waited longer than the owner's `queue_timeout`, which only the
  probe's wait ends at. A batch that started sooner says nothing. `batch_sent_again` says that a
  batch that had asked by an expectation ran out of the time it was given and is sent once more
  for the most it may take. It names the minutes the batch was given to run in (its allocation's
  where it asked by a guess, which does not end it), and none where an allocation that had run
  earlier batches took it and ended for its time. `batch_halved_for_memory` says that the
  scheduler ended a batch because its processes held more memory than it had asked for, and that
  the batch is sent once more with half the checks at once and the same memory: it names that
  memory and both numbers of checks at once, so the record shows that the batch ran twice and why.
  It also says, the one time it is said, that the job's later batches of that kind go out with
  no more than the halved number where that request answers. That is the one time for a batch
  (below: where that request is ended for its memory too, the job stops). A
  submission the scheduler did not answer says
  `batch_unanswered` (the name the scheduler is asked for, and for how long), then `batch_found`
  (the scheduler's job of that name is the batch; or, where it showed no single job of the name
  and the batch's answer lay in its folder, that the batch ran and its result is read) or
  `batch_resubmitted` (it has none: the batch goes out again under another name). A scheduler
  command whose client failed before it asked the scheduler anything (it could not read the
  cluster's configuration) says `batch_client_failed`: nothing was sent, and the same command, a
  batch's submission under the same name or the job's first question which partitions are up, is
  started again after 20, 60 and 180 seconds (`check_executor.asked_again`). A batch of
  checks that declare GPUs and got none (the scheduler refused it, or did not start it within its
  time in the queue) says `batch_gpus_not_had`: its checks are recorded as not run
  (`no_gpu_within_wait_limit`), the job goes on, and the event names what the batch asked for and
  the check that declares the most, by its number. That holds for the owner's delivery checks and
  the test files of the replay too: a run of them goes on past such a check, which neither passes
  nor fails
  (`execution.batch_events`, told by
  `check_executor.told` for as long as a worker runs the job).
- A compute node that cannot be used under a capture (`CheckExecutorUnavailable`: a batch the
  scheduler refused, did not start in its time in the queue or ended without an answer) pauses a
  job that has a checkpoint. Before the first checkpoint nothing can pause it, so a job whose
  `check_executor` is `auto` moves its checks to this machine by itself and the capture begins
  again here (`check_executor.in_freeze` and `fall_back`; an event with the code
  `checks_moved_here`, `moved_from` in `check-executor.json`): in `capture_baseline` and in the
  capture inside `design_leaf_tests`, in either layout. A baseline an earlier step of the freeze
  captured on the node stays in the ledger and is never found again, since its fingerprint names
  the node. The job is not moved, and ends, when its owner named `slurm`, when its checks need a
  GPU this machine has not, when the scheduler does not show within 90 seconds that the
  batches the job had sent are gone (one that still runs would run beside the checks here), and
  when the scheduler ended the batch for its memory, a second time or with its checks one at a
  time (cause `out_of_memory`); its error says which. A batch that
  the scheduler ended because its processes held more memory than it had asked for is first sent
  once more with half the checks at once (at least one) and the same memory, wherever it had run
  (a scheduler job of its own, or an allocation that stayed), and the job goes on with what that
  one answers; the event `batch_halved_for_memory` says so. The job keeps that number of checks
  at once for the kind of batch (`fewer_at_once` in `check-executor.json`: `checks`, the check
  workers of a batch of checks, a baseline's, a trial's and a comparison's alike; `knockouts`,
  the matrix's pool) and sends its later batches of that kind with no more from the start, in
  the memory they ask for as they are, so that one batch learns it and not every batch anew. One
  of those that is ended for its memory all the same is halved from that number, once, and the
  lower one is kept. A job of which no batch was halved has no such key. A job that moves its
  checks to this machine after that (for another end of a later batch, or by its owner's word)
  takes the number with it, and runs no more checks at once here, and knocks out no more leaves
  at once: that number was seen to hold in a batch's memory, the full one was seen not to (the
  event of a job's own move, `checks_moved_here`, says the bound). Only
  where the second request is ended for its
  memory too, or where the batch ran its checks one at a time and nothing could be halved (the
  owner's checks, a measurement, a comparison's checks that run in the tree), does the job stop
  for its memory.
  In its freeze it ends, without a move to this machine: as many checks at once would hold as
  much here, beside the job's worker. Neither is a job moved whose second request ended another
  way (it did not start within its time in the queue, its node failed): its error keeps its own
  cause, and says that memory had ended the batch before (the megabytes and both numbers), why
  nothing was moved and what to give the next job. A job that has a checkpoint, and the main job of a pair in
  its freeze, is paused like any whose node cannot be used, and its message offers no move of
  its checks to this machine. The error names the memory the batch had asked for and both
  numbers of checks at once (or that they ran one at a time), and says what to give the next
  job: more memory for a batch, `check_executor` `memory_mb`, or fewer checks at once,
  `check_executor` `workers`, and `check_validation` `max_workers` for the knockouts. Fewer at
  once help only in as much memory: a job that names no `memory_mb` asks by the most it runs at
  once (4096 MB a check, 32768 MB at least), so a next job whose batch had asked for more than
  32768 MB names `memory_mb` beside the lower number.
- A changed original worktree (any tracked or non-ignored byte, another commit, the worktree
  gone) fails closed: capture, preparation of the original and every comparison raise
  `CheckpointInvalid`. So do changed bytes of a saved baseline's wrapper or original baseline;
  neither is a reason to capture again.
- Not seen by the fingerprint, so the owner invalidates with `prepare_environment(target=
  "original")` or `force`: external services, data no check declares or names, directories an
  argv names, an editable install's source outside the tree, a reinstall of the same version,
  native binaries inside an environment. A check whose own run rewrites a file its argv names can
  never keep a baseline.

### The scope baseline

A selection that removes capabilities may cut through something a kept check needs: a module a
kept package imports, a data file no author is lent, a registration a removed module makes when
it is imported. No candidate passes such a check unless an author writes the removed thing back,
and reading the imports does not show the cases that go through a registry, a configuration file
or a path in a string. The original shows them: reduced to what the selection keeps, it fails
those checks itself. A controller job whose selection leaves out of every candidate something
of the original other than documents and pictures (`scope_baseline.applies`: most often a source
file of a removed capability) therefore makes a *scope baseline* in its freeze,
inside `capture_baseline`, once for each plan it has a baseline of before the seal: after
the first capture (the original's own and adapted checks), after the capture that follows a
design (with the designed tests) and after the one that follows `settle_untested`, also where
that one ran no check and took the baseline the job had (`rebound`): the retained checks then
still run once in the tree of the settled plan. A job whose tree would leave out nothing but documents and
images (its selection removes nothing, or only capabilities with no source, no carried file and
no other file of their own, and keeps no capability whole with such a file that is not
carried) takes no step, writes no record and says no event; a fixed job
keeps the pipeline it had.

- **The tree.** A third worktree of the job, `scope-baseline`, at the plan's commit, with one
  commit on top that leaves out what belongs only to capabilities that have no author: the
  removed ones, and the ones kept whole as the original's as far as their files are not
  carried. A file belongs to a capability by who owns it (source), by where it lies (a counted
  resource file beside source: `source_reference.beside`) or, for every other kind of file the
  plan's measurement knows, by the capability's paths (`scope_baseline.under`: a document, an
  image, a launcher's file below the top, a counted file the place hands to nobody). So of
  those capabilities' files the tree holds what a candidate holds: a carried file, a file of
  the seal and a file of which integration keeps all it holds (the verifier's by its own name,
  or a `tox.ini`, `setup.cfg` or `pyproject.toml` whose settings are a test runner's section,
  which is put back: `rewrite.verifier_part`, asked file by file) are in both, everything else
  is in neither. Such a runner file that holds other settings too is in both with its section
  alone: the tree holds the text integration writes, and the scope check names the file. A
  resource file is an author's where it lies beside source an author writes, and nowhere else
  is a call of any kind lent one (`source_reference.listing`): beside code kept whole alone it
  is carried or in no candidate, for the first implementation, a repair and a call for the
  whole selection alike, so the tree does not depend on which calls a job makes. Whether a tree
  is made at all is asked with the seal's files where they decide it (`scope_baseline.applies`);
  documents and pictures leave a tree that is made and make none by themselves, since a tree
  costs a run of every retained check and hardly any check reads one. A binary file that code
  loads (a shared object, a WebAssembly module, a font) makes one, as a counted file does.

  What the tree still holds and a candidate holds only where an author writes it unasked:
  files that lie under the paths of a capability an author writes, or under no capability's
  paths, and that no rule lends (a document, an image, a counted file in a dot directory or at
  the top of the repository, a resource file beyond what a call is lent). Nothing keeps an
  author from writing such a file, so the tree does not say that no candidate can have it:
  left out, every check that reads one would fail for the scope and be no criterion of any
  candidate. The scope check lists the counted ones (`unreachable_resources`), and carrying a
  file brings it into both. Carried files and
  the verifier's own files stay (`rewrite.protected_files`), and so does everything no
  capability owns. In the kept Python source files the import statements that only
  bring removed code in are removed, or shortened by the names that do, with their entries of a
  literal `__all__`; every line keeps its number. Left alone: an import under a `try` that
  catches a failed import, one under `if TYPE_CHECKING`, a file that is no Python of the
  verifier's interpreter, and any file a candidate may not change.
- **Boundary violations.** A removed name that kept code *uses* is never stripped. A use is a
  place where the name is read or deleted, outside every function that has the name for its own
  (a parameter, a local variable). A function that only binds the name again does not use it; a
  module that binds it again at its own level does (`name = None` in the other branch of a
  conditional import), since the name stays a name of the module, which other files take from
  it. It is known
  from the files alone and said before any check runs: the record names the file, the line, the
  name, the removed module and its capability, and whether it fails when the kept module is
  imported (the import statement stays and stands at the level of the module, or a name a star
  import no longer brings is used there: every check that imports the module then fails) or
  only when a function is called or the file is run as a program (a statement under
  `if __name__ == "__main__":`, level `main`).
- **The run.** The tree is prepared with the owner's preparation recipes, as a candidate is, and
  the retained checks run in it as on a candidate (`verify_capability_scope`, with the baseline
  just captured as the oracle), where the job's checks run. The batch asks a compute node for
  the time the baseline measured for these checks (`check_executor.remember`): one run of each,
  without repeats and without knockouts. The recipes run on the job's own machine, as they do
  for a candidate. A check counts as failing there only by a verdict of its run (it ended and
  failed, or lost a case, its exit status or its output); one that ran out of time or could not
  start is undecided. A check that failed in the tree runs there a second time, and once on the
  unchanged original, before it is called the scope's (two more small batches, only where
  something failed). What fails in the tree once and not twice the same way is the machine's or
  the moment's, and so is what fails on the original too or gives no verdict there. Of a check
  that lost cases the record keeps the cases that both runs in the tree lose and the original
  keeps; a check that lost none must have ended with the same exit status both times and, where
  that status is 0, have printed the same. A second run in the tree that gave no verdict keeps
  nothing of the check for this run and says nothing against what an earlier run showed of it.
- **The record.** `scope-baseline.json`, in the job directory and sealed with the contract: per
  check the cases it loses, how its run ended (with the digests of what it printed, `output_sha256`,
  where it lost no case and ended with exit status 0), the file or module its output names as missing
  and the removed capabilities that have it (`checks`), the statements that were stripped
  (`edits`), the boundary violations, what the tree leaves out and each run with its counts
  (`runs`). The record is the owner's, and it alone names a check, a file, a line, a name or a
  module of production code. Everything else that says something of it holds counts and the ids
  of removed capabilities (`scope_baseline.counts`): every event; `scope_baseline` in a
  delivery's result, which is in the job's public record (the review service's job route serves
  that record whole, and a public review relays it); and `scope_baseline` in
  `capture_baseline`'s own result, which adds `run`: how this call's run ended, its reason and
  its counts. The capture's result is no visitor's and holds no more all the same, for every
  caller: a result is journaled, the controller's context is made of the journal, that agent
  reads no source, and its own words can reach the job's public result. A call by hand is
  journaled like any other, so its answer is not the owner's alone either: the owner reads the
  names in the record. A capability id
  is said only if it is one the plan removes. The checks a delivery set aside stand
  elsewhere in its result by their aliases, as every check that is no criterion does
  (`not_criteria`, and the acceptance's `baseline_checks`); never by their names. The pages
  show no more: the run page shows the record in the freeze stage, in counts and capability
  ids, and what a delivery set aside in the delivery stage, counted and by alias; the names
  stay in the job's record. An event is said only for a finding:
  `scope_boundary_violations` before any check runs, `scope_baseline_failed` with the counts and
  the removed capabilities (or `scope_baseline_undecided` where nothing failed for the scope and
  some checks failed in the tree once and not twice, failed on the original too or gave no
  verdict), and `scope_baseline_unavailable`
  or `scope_baseline_not_prepared` where the tree could not be built, prepared or compared. A run
  in which every check passes says none.
- **Nothing of it fails a freeze.** A tree that cannot be built or prepared, a compute node that
  cannot be used for the batch, an original that is not as it was afterwards (the seal then finds
  the baseline stale and captures it again) or anything else the run raises is recorded and
  said, and the job goes on without a scope baseline for that plan. An original is not as it was
  where a preparation recipe changed an environment the original shares (an editable install of
  the tree into it). What the recipe put there stays when the tree is removed, so the capture
  the seal then makes observes the original in that environment, with the tree's install in it:
  the run is `unavailable` with the reason `original_changed`, and what follows is the owner's to
  read (the same recipe run for a candidate has the same effect). A run that ended without a
  result is made again by the next capture of the plan, once: one that could not be made, and
  one that left open everything it met (status `undecided`: no check failed for the scope, and a
  check that failed in the tree was not confirmed, or no check gave a verdict). Only the
  worker's own stops pass, and a record that cannot be written fails the step as it fails any
  other. While the step runs, the job's `step_progress` says the stage `scope_baseline`.
- **Designed tests.** The tree stays until the seal. A design tries the files its rounds
  accepted in it before their review (`leaf_test_design.design_tests`' `scope`; the trial starts
  only while trials may, and the design's other accepted files are in the tree meanwhile): a
  file that passes on the original and fails there reaches into a removed
  capability, and goes back to its designer once with that reason
  (`fails_without_removed_capabilities`), exactly as a reviewer's veto does. "Passes on the
  original" is established as for a retained check: a file that fails in the tree runs once more
  on the job's unchanged original, and only one that passes there is refused (the file's trial
  ran elsewhere, in the design's private repository; the event `scope_trial_not_confirmed`
  counts the others). The files stand in the original's worktree for that run only; the job's
  `scope-control.json` names them meanwhile, so that what a killed worker left there is taken
  out when a design of the job begins again (a call by hand: a job whose worker was killed in
  its freeze is not resumed). What a file wrote there while it ran is taken out too
  (`scope_trial_left_files`). The reason names the file or module the output names as missing,
  or says that it names none. What the extra
  round writes is tried there too; a second refusal drops the file, and it is counted among the
  refused files no designer was asked to correct.
- **Attribution.** Every comparison of a candidate is given the record's checks
  (`_scope_failures`). A retained check that regressed by a verdict of its run and shows nothing
  beyond what the tree showed is not held against the candidate: its row is `unverified` with
  the reason `fails_in_scope_baseline`, it is no criterion (`not_criteria`), no failed check of
  the classification and nothing a repair is asked for. "Nothing beyond" means: where the tree
  lost cases, every case the candidate loses is one of them; where it lost none (a check judged
  by its exit status or output), the candidate's run ended with the same exit status, and where
  that status is 0 (the check failed by what it printed) it printed what the tree printed, by
  the two digests the record keeps. A check
  that loses a case of its own, runs out of time or cannot start stays regressed. Delivery names
  the checks that were set aside under `original_coverage_incomplete`
  (`baseline_checks.fails_in_scope_baseline`, by alias), which no tool closes after the seal, so
  such a job delivers at most `completed_with_gaps`; a candidate that passes such a check has no
  gap for it. The delivery's result says what the record holds, in counts and capability ids
  (`scope_baseline`: `status`, `checks`, `attributed`, `cases_lost`, `blocking`, `unread`,
  `violations`, `violations_at_import`, `removed_capabilities`, `violation_capabilities`,
  `tree`); a capability id is one the plan removes, or it is not said.
- **A tree that attributes nothing.** A kept file that still imports removed code where it is
  imported (a boundary violation that fails at import, an import in a file no candidate may
  change, a file whose edits could not be written) cannot be imported in the tree, and a kept
  file the stripper could not read may not be. Every check that imports such a file loses
  everything there, whatever it needs of the removed capability, so the tree says nothing check
  by check. A run with such a file attributes no check (`attributed: false` on each, the files
  under `blocking`): what fails is recorded and reported, no comparison is given it, no designed
  file is tried in that tree, and every check stays its author's to make pass. The files are
  what the owner has to act on. The kept files that could not be read are named in the record
  under `unread`, each with why it was not (it is no text of UTF-8, it is a link or too large,
  a bracket or a string does not close at a line the record names, the reader failed on it):
  up to 200 of them (`scope_baseline.MAX_UNREAD`, where every other list of the record names
  20), with the count of all of them in `tree.unread`. The job's events and what an author is
  told name none of them.
- **The limit.** A job goes on with what it found. More than five new findings in one run
  (`scope_baseline.LIMIT`) stop it before it calls an author: the job is `paused`
  (`waits_for: scope_failures`, `execution.ScopeFailures`) with everything kept. Its owner
  corrects the selection in a new run, or resumes this one, which goes on with what it found as
  a job does that was not stopped (a capture of a plan that has its run makes no other): a check
  that a candidate fails only as the tree shows it failing is set aside as above, one that a
  candidate fails in another way stays its author's, and in a tree that attributes nothing
  every check does. A finding is a retained check that one run newly shows failing in the tree,
  twice, and passing on the unchanged original, whether or not the tree attributes it: each is
  a scope problem an author would be paid for. The kept files that block a tree are not counted
  in their place (one such file may fail most of a job's checks). The bound is absolute and per
  run: five, whatever the number of the job's checks, and only what one run finds new, so what
  the first run found and what the run after a design finds are never added up.
- **A pair.** Each job of a pair makes its own scope baseline in its own freeze, on its own
  baseline, and reads only its own record; nothing of it crosses between the jobs. The draft
  job's is made on its machine before its first author call, from the original's own and
  adapted checks, so a selection that is cut wrong stops the draft job before any author is
  paid, and in parallel mode its comparisons never send a scope failure to an author. The main
  job's holds the designed tests too and is the one the delivery reports. A main job that
  pauses for `scope_failures` asks its draft job to hold after its current step. A draft job
  that pauses for it by itself (it makes its run first, on this machine) writes one note on its
  main job's record (`draft_paused`). A resume of the main job does not resume it, and says so
  on the main job's record (`draft_not_resumed`, once while that event stands among the
  record's events): the pause waits for its owner's word on that job, and a resume of the main
  job is not that word (a host that nobody attends resumes a main job that waits for its
  compute node again and again, and leaves a job paused for its scope baseline as it is). It
  goes on with what it found when it is resumed by its own id, and left paused the main job
  writes the first implementation itself.
- **Limits.** What the record does not show, and what an owner needs to read a delivery by it:
  - *Performance files.* A timed performance file is run in the tree nowhere: not by a design's
    trial there, and not by the capture that follows (a benchmark file is no check of the plan).
    A benchmark that calls kept code which needs a removed capability when it is called runs on
    the original, so it becomes a criterion, and raises on every candidate: the performance
    comparison records it as `error`, authors are asked for performance repairs none of them can
    make, up to the limit (`max_repairs`, 2 by default), and the job delivers with
    `performance_not_preserved`, which lists that benchmark among the slower ones. Nothing of the
    scope baseline explains it. Count checks run with the tree's batch and their rows are not
    read (they are no behavior checks); a count file of a design is tried in the tree like a
    designed test.
  - *The portable verification bundle* is not told of the record: a check the job set aside
    reads `regressed` there.
  - *What excuses too much.* A check that loses every case in the tree (a test file that itself
    imports a removed module) excuses any loss of cases of that check on a candidate. A check
    without cases whose run failed is told apart by its exit status alone, so a candidate that
    fails it for a reason of its own with the same status is excused.
  - *A tree that is called sound and is not.* A kept file that reaches removed code where it is
    imported in a way no import statement shows (`importlib`, a registry that is read at import)
    fails in the tree like a file that blocks it, and the checks that fail with it are
    attributed.
  - *What the stripper does not follow.* Which of two bindings of one name a use means (a kept
    import of the same name after the removed one), a comprehension's own variable, and whether
    an annotation is ever evaluated: each such name counts as used, its statement stays, and
    where that stands at the level of the module the file blocks the tree. The other way round,
    a tree can be called sound and hold a kept file that cannot be imported: a name that the
    module binds again by another import, a `def` or a `class` (not by an assignment) is not
    seen as bound again, so its removed import is stripped where the file does not read it, and
    another kept file that takes the name from the module fails with it; and a name another
    kept file reads as an attribute of the module (`module.name`) is not followed at all.
  - *A second try that cannot differ.* A run that ended without a result is made again whatever
    ended it. Where a recipe changed the tree's files the outcome is the same again; where a
    recipe did not pass it differs only if the recipe failed for the moment (the network). It
    costs the recipes once more, and only where another capture of that plan comes.
  - *The main job of a pair and its node.* Everywhere else in its freeze such a job waits for a
    compute node that cannot be used. Here the run is left out (`check_node_unavailable`), the
    tree is removed, and nothing makes the run again before the design, so the design tries no
    file in the tree: what a designed file needs of a removed capability is found by the
    capture that follows the design.
  - *The comparison's issues.* The rows of the tree's comparison are read whatever its `issues`
    say (frozen inputs that changed while the checks ran, an environment that differs); for a
    candidate such an issue makes the whole comparison no evidence. The second run in the tree
    and the run on the unchanged original catch most of what an issue stands for.
  - *Values of the moment in a sealed record.* `runs[].seconds`, `tree.head` (a commit's id
    differs with its time) and, for a run that raised, `error`: of an error of the system the
    type and what the system said, of a command the program and how it ended, without the path
    or the arguments; of Git's own refusal its message, which may hold an absolute path. The
    record is private, sealed by its digest and compared with nothing.
  - *Python only.* A native source that includes a removed header stops the preparation recipe,
    which is said (`scope_baseline_not_prepared`), and no check runs in the tree.

A fork gets its own `original-worktree` at the sealed commit and a copy of its `.nanolize`;
each baseline's wrapper and original baseline are relocated and sealed again, the `baseline`
artifacts are rewritten with the fork's paths and digests and the fork's journal names their new
digests, so the fork reads none of the source's files and reuses its baselines. `nanolize reset`
removes both worktrees.

## Evidence

The evidence tools observe the job's worktree. Each needs the sealed contract
(`compare_behavior` also an original baseline), so they run in any order, as often as the caller
likes and before the first candidate (the worktree is then the unchanged original and the binding
names no candidate). None of them decides anything or starts a repair.

- **One artifact per call**, sealed in the committed checkpoint (`artifact_hashes`): a resumed
  or forked job verifies nothing again, and recovery refuses a changed sealed observation. Every
  checkpoint written in its place seals it again (`freeze.carried`): a change of contract,
  an author call, a refusal, a save, a restore and a fixed job's decision. Not so the
  job's records a save writes again before its own checkpoint (the runner result, the report
  mapping), which a frozen checkpoint never binds.
  `attempts/<n>/` (n is the current candidate's attempt, 0 before the first) keeps the newest
  observation of each kind for the run page.
- **Every observation is kept.** A second run on the same candidate saves a second artifact.
  The same check with a failing and a passing verdict on the same code is **unstable**: an
  acceptance gap that rerunning does not clear. The same code is the same content and
  environment (`controller_memory.observed_code`: `content_sha256`, the candidate's environment
  revision and the check environment's digest), not the candidate or contract id: a restore of
  the same bytes, or the same checks saved again as another contract, change nothing a verdict
  depends on. A run without a verdict (a timeout, an unsafe report) contradicts nothing.
- **Ids, never names.** `check_names` takes `check-N` (the contract's N-th retained behavior
  check) and, for `run_checks` and `run_benchmark`, `candidate-check-N` (the owner's N-th
  delivery check); a name, even a real one, is refused like an unknown id. In a job with
  performance acceptance on, `compare_behavior` also takes the `check-N` id of a count check of
  the contract: a targeted comparison then runs it with the behavior checks it names. Results list ids,
  statuses, exit codes and durations; names, commands and output stay in the artifact.
- **Full and targeted.** A comparison that leaves a retained check out is targeted
  (`verification_scope: "targeted"`) and never acceptance; one call compares once (no screen
  followed by a full run). A `checks` artifact has `scope` the same way, and its `all_passed` is
  null when the run left a delivery check out. Neither displaces the full comparison or the run
  of every owner delivery check of the same code (`ledger.current`). A controller job's
  `run_checks` without `check_names` is that run: the owner's delivery checks alone (its `scope`
  is `targeted`, since it runs no behavior check; the comparison runs those), and without delivery
  checks configured it returns `not_run` (`reason: not_configured`) and keeps nothing; `check_names: []`
  is `not_run` with `no_target`. `timing: true` adds each check's duration (`seconds`, by id) and
  the limits of such a number, as `run_benchmark` does. A controller job's `compare_behavior` also
  returns the checks it left unverified by why (`unverified`: `missing_result`,
  `original_baseline_not_passed`, `verification_timed_out`, ...; check aliases), for a full
  comparison under the complete contract that is unverified for nothing but capabilities it left
  unverified those capabilities and why (`unverified_capabilities`, at most 100 ids, without the
  ones that have a check and are unverified only for a capability they hold, `unverified_capabilities_total`
  and `unverified_causes`: `no_valid_test`, `no_criterion` and `no_case_on_original` are settled once
  the contract is sealed, so no later comparison changes them; any other cause can still close) and the size it
  measured (`size`: `total_tokens`, `target_tokens`, `baseline_tokens`, `retained_percent`,
  `complete` and `status` met, unmet or unverified), from the comparison's own measurement. Its
  `cleared`, as a fixed job's, says a targeted comparison found nothing to repair and nothing
  unsafe among the checks it named; its outcome is never `checks_passed` (the checks it left out
  are unverified): it is `unverified`, or `regressed` where one of its named checks gave no verdict
  on the candidate, so a call meant to follow a clear screen names `unverified` in its condition
  and does not follow in that case.
- **Count checks** (only in a job with performance acceptance on). The count files the test
  designers wrote are checks of the contract marked `count`, in a scope of the plan of their own
  (`checks.count`). Every comparison runs them with the retained behavior checks: a full one all
  of them, a targeted one those it names or screens (a comparison that leaves a count check out
  is targeted and `unverified`, as one that leaves a retained check out). They are no behavior checks: the report keeps
  their rows under `count_checks`, not under `checks`, and one that does not pass fails no
  comparison, is no failed check, no unverified check and no failed obligation, is counted in no
  total of behavior checks, and is no `unstable_observations` gap when it both failed and passed.
  A controller job's `compare_behavior` returns `count_checks` when the contract has count checks:
  `total`, `failed` (up to 100 `check-N` ids of those that failed on the compared code),
  `failed_total`, `failed_capabilities` (the capabilities those are of) and `not_established`
  (how many this comparison left out, whose run decided nothing, or which the original itself
  did not pass). A repair of behavior is told a failed one when its request names that check's
  capability (every one when it names none); one of a capability the request does not name
  waits for the performance repair. What they showed
  decides performance criteria alone, which `compare_performance` reads from the full comparison
  (see Performance records).
- **Evidence or error.** The worktree must be the sealed candidate before anything runs (and the
  sealed tree its commit, without tracked changes), the binding must not change during the call,
  and a check may not change the candidate (files it adds are removed and noted in
  `attempts/<n>/warnings.json`). Otherwise the call raises and keeps nothing.
- **Performance records** (only in a job with performance acceptance on; see "Performance
  benchmarks" in [graph-rewrite.md](graph-rewrite.md)). `compare_performance` reads the newest
  full comparison, run of every owner delivery check and installation of the current code
  (`ledger.current`) and measures a candidate they show behavior-accepted against the
  original on the benchmarks of the job's sealed `performance-contract.json`: the original, the
  original again and the candidate, in turns, in one batch where the job's checks run. It times
  the benchmark files and runs no count file: a count criterion is decided by what that full
  comparison shows of its count check (`slower` with the reason `bound_exceeded` or
  `cases_not_executed`; `error` with `error_type` for a test that raised something other than
  an assertion, or whose setup raised; `inconclusive` with `original_failed` for a
  test the original did not pass at the baseline, or whose check did not end alike in its
  repeated runs there, with `case_report_missing` or `check_report_not_trusted` where a run's
  cases cannot be read or trusted, and with `not_compared`, never passed, where no behavior
  comparison of the code ran the check). A contract whose criteria are all count tests measures
  nothing: no batch is made and the record names no place. A
  contract an earlier version froze has its count files in no manifest, and the tool still runs
  those itself, once on the original and once on the candidate. The
  original is its own worktree at the commit that holds the benchmark files; in a fixed job,
  whose one worktree holds the candidate by then, that commit of the same repository. It keeps
  every record as a `performance` artifact, also one that says why nothing ran (`not_evaluated`
  with `behavior_acceptance_pending`, `no_contract`, or `contract_not_readable` for a contract file
  that is no contract) and one of a contract without a
  criterion (`no_criteria`), and writes the candidate's `attempts/<n>/performance.json`, the
  owner's record with every benchmark's file, function, sentence and samples. A record whose
  benchmarks ran says for each of them how it ended (`passed`, `slower`, `error`, `timed_out`
  or `inconclusive` for a criterion; `measured` or `not_measured` for one that is none), what
  was measured (the difference, the noise, the allowed difference and whether it was widened,
  the rounds, whether a second measurement confirmed a slower one, and which clock decided:
  the seconds that passed or, where those were too noisy, the processor time) and where
  (`place`: `slurm`,
  `local`, or `worker` when the node could not export a commit, with the machine). A comparison
  that passed or failed stands for its code: called again on that code the tool
  returns that record with `repeated: true` and measures nothing, so code that ran
  slower cannot be measured again until a run falls inside the tolerance; only an inconclusive
  comparison is made again. The tool's result keeps ids, capabilities, counts and percentages:
  `outcome` (`passed`, `failed`, `inconclusive`, `no_criteria`, `not_evaluated` with `reason`),
  `criteria`, `passed`, `slower`, `error`, `timed_out`, `inconclusive`, `widened`,
  `not_criteria`, `place` and `failed`, the failed criteria by `perf-N` id (at most 20, the
  slowest first; `failed_total` counts all) with their capability, their kind and how much
  slower they ran (`slower_percent`, `allowed_percent`) or what happened instead (`result`). No
  file, function or sentence is in it, and not the `missing_file` an author is told of a count
  test that could not open a file, so the journal and a controller's context hold none.
  A candidate with new code, also one an optimization made, has no record until it is measured;
  in a controller job a candidate saved again with the same files (a restore, a save of unchanged
  drafts) keeps the record of that code, as it keeps its other evidence (`ledger.current`, unless
  the owner set `evidence_reuse: false`; where the owner configured preparation recipes, only
  where the preparation the job makes after the save kept the candidate's environment revision:
  it left what the preparation before it had left, see `prepare_environment`), and in a fixed job
  a record counts for the candidate it was measured on alone.

**An unusable original baseline** (selected leaves without a valid test under strict validation,
no stable output contract, a retained check the original did not pass, no usable behavior
contract: `freeze.baseline_problems`) does not end a controller job: `seal_contract` seals it and
returns `baseline: "unusable"` with `problems`, which name checks by alias. An unsafe baseline
(checks that changed frozen inputs), like one a comparison would no longer use, is refused (`blocked`):
capture it again first.

**The seal's event.** Once the first checkpoint is written, `seal_contract` says one event (code
`contract_sealed`, in fixed and controller jobs): how many files are the verifier's in every
candidate, the verification bundle's status (`exported`, or `unavailable`, which is no pass) and,
for an unusable baseline a controller job sealed, how many problems the result names. The event
holds counts and the status only; why a bundle is unavailable stays in `bundle-receipt.json`.
It is said at most once: a job stopped between that checkpoint and the event resumes after the
step, which does not run again, so its page lacks the line; the checkpoint and the step's
result are the record that the contract is sealed.

**Acceptance.** `evaluate_acceptance(profile)` judges the evidence of the current code
(`ledger.current`) with plugin's predicates, against the plan that carries the requirements and
the baseline that comparison used, and lists gaps; a gap with `failed: true` is an observed
failure, the others are missing evidence:

| Gap | Profile |
| --- | --- |
| `current_full_behavior_comparison_missing_or_failed`, `original_retained_checks_not_passed`, `owner_delivery_checks_not_passed`, `installation_not_passed`, `unstable_observations` | both |
| `candidate_preparation_not_passed`, `original_coverage_incomplete`, `behavior_obligations_incomplete`, `original_checks_not_verified`, `performance_not_preserved`, `performance_not_measured`, `code_size_not_measured`, `unresolved_unknowns`, `candidate_not_selected` | delivery |

`behavior` passes exactly when plugin's behavior acceptance (`rewrite_stages.checks_accepted`)
holds and nothing is unstable; `delivery` when plugin's delivery would report `succeeded`, the
candidate is selected and nothing is unstable. Requirement checks the comparison left out or
that gave no verdict on the original are gaps of `original_retained_checks_not_passed`. A check
the original failed, or did not run the same way twice, is no criterion (`not_criteria`, with
why) and no gap of its own, but it leaves the original baseline unverified:
`original_coverage_incomplete` opens and lists it under `baseline_checks` by why and alias
(`failed_on_original`, `flaky_on_original`, `unstable_output_on_original`,
`tree_dependent_output`, `excluded_cannot_run_here`, `original_baseline_not_passed`; the baseline's
other issue codes are `baseline_issues`), so such a job delivers at most `completed_with_gaps`.
`tree_dependent_output` is an output check that printed something else when the baseline ran it
once more in a private copy of the tree at another path (each passing output check that is no
scenario check is run so, also with one check worker), printed it again alone in a copy, and
still printed in the tree what it had printed first: a candidate runs in another tree, so a
comparison leaves its output unverified, never regressed, where it differs only in the streams
that differed in that copy and there by nothing but the tree (the original's tree put where
the candidate printed its own; where the original's own two outputs, in its tree and in a
copy as long as the candidate's worktree, differ by more than that, whatever it prints there),
and judges it by its exit code and cases as it does a check of unstable output; a stream that
was the same in both trees is still compared, and so is a value beside the path where putting
the one tree for the other reconciles the original's two outputs. No digest is
normalised. (Not in a fixed job: its one worktree holds the original and then the candidate, the
path is the same on both sides, and its baseline asks nothing of a copy.) A check that fails
only as the job's scope baseline fails it (`fails_in_scope_baseline`: the original fails it once
what the selection removes is taken out) is set aside the same way, and listed there too, also
where the baseline itself is ready.
`original_coverage_incomplete` also opens when the baseline the comparison used is no usable
oracle (its detail says `baseline: "unusable"` and lists `baseline_problems` by alias).
An installation whose steps passed but those the owner excluded because they cannot be executed
here is `not_run`: no failure and no gap of `behavior`, while `installation_not_passed` of
`delivery` lists those steps (`not_run`) with `reason: "excluded_cannot_run_here"`.
`candidate_preparation_not_passed` opens in a controller job whose owner configured preparation
recipes when a preparation of the candidate's worktree did not pass, and stays until one with
every recipe passes (`freeze.preparation_failed`): what was observed of the candidate was
observed beside recipes that failed. Its detail counts the recipes that ran in the newest
preparation that failed (`recipes`) and those that did not pass (`not_passed`; a recipe its owner
excluded because it cannot be executed here did not run and is none of them), and says
`changed_source` where one changed the candidate's source. It is never a failure and stays
closable: a preparation with every recipe that passes closes it, and the candidate is then
compared again. One with some of the recipes (`check_names`) that passes does not: it says
nothing of the recipe that failed.
`original_checks_not_verified` opens while a test of an original check that the conversion left
out of acceptance is unverified (the plan's `original_checks`, for the capabilities the selection
keeps): its detail counts the checks, their distinct test functions as written, those that use
only the public interface, and the unverified ones. It is never a failure. It closes when every such test
is kept, migrated by a check of the plan, or set aside with a reason in the job's `original-checks.json`.
A contract that selects fewer checks than the requirements hold (`save_contract` with `check_names`) may leave
out a check that runs recovered tests: its plan carries the record with those tests as tests that left with their
check, so under that contract they are no criterion and read as unverified, while the requirements, which
acceptance is judged against, keep them as the criteria they are. A test the
conversion marked for migration is given to the test designer of its leaf while the job freezes
(see "Original tests to migrate" in `graph-rewrite.md`): what the designer rewrote and what it
left out with a reason is settled there, and the rest stays unverified.
Where checks of the original ran doctests of production docstrings, every candidate is held to
their examples: each author call is lent the files that hold them and is told which objects
they are, and a case that is gone or runs other examples is a lost case of its check.
A second text of the original is copied unchanged: a docstring that the original's own code reads
when it runs (to print it as help or to parse its options out of it), with the string constants
that code joins to it. The baseline names them (`docstrings_read_at_run_time`), and the index of
the files an author call is lent names those in its files that a kept capability reads, under the
same key (`reference.json`). No tool checks that an author copied them: the checks that compare what the
program prints are what holds a candidate to them (see "Docstrings the program itself reads" in
`graph-rewrite.md`).
After `deliver` has decided the status, a job with such checks replays their tests on the delivered
code (`original_replay` in `docs/graph-rewrite.md`): the counts go into the result and the report,
never into what `deliver` returns or into any context the controller reads.
`performance_not_preserved` and `performance_not_measured` open only in a job with performance
acceptance on whose project declares performance (a job whose project declares none held its
candidates to nothing: it has neither gap, with or without a comparison, and its result says
`not_declared`). A delivery has at most one of them, by the newest performance comparison of the
current code (`performance_evidence.gap`):

| The comparison | The job's claims | Gap |
| --- | --- | --- |
| `passed`: every criterion of the contract passed | whatever they say, also where a claim beside those that passed should have been measured and was not | none |
| `failed`: criteria ran slower than allowed, exceeded a count's bound, raised or timed out | whatever they say | `performance_not_preserved` |
| `inconclusive`, `no_criteria`, `not_measured`, or no comparison | of every claim the plan said when the job was submitted that it is not measured (its `way` is `none`: the submission's answer for the selection it planned, kept with the job in `performance-ways.json` and in the contract; the review's receipt says the same for the selection the review opened with), with a reason that is not applicable (`capability_not_selected`, `kept_as_original`) or of the class `cannot_measure` | none |
| the same | a claim should have been measured and was not, or was and decided nothing: any other reason (`capability_questioned` among them: the capability the claim names would excuse it, and the claim's own source file belongs to or imports code of another capability that an author writes), and any reason of a claim the job set out to measure (a trial found from the tree that it cannot be; the job itself left its capability out of the edition or kept it as the original's after the submission, before or after the design: the claim keeps the way the submission said); a job without a list of claims (scope `leaves`; a contract that is not there or cannot be read) | `performance_not_measured` |
| the command claims alone, on code whose behavior has gaps (`behavior`) | whatever they say | `performance_not_measured` |

So a project that lists claims the job cannot measure, or that are not in the edition, is not
worse off than one that lists none, and a job whose record passed ends as it always did. What
"should have been measured" is (`performance_evidence.unsettled`, by claim and by command claim
that no claim names): a claim the design or a trial left without a benchmark, or with one that is
no criterion (`designer_declined`, `too_slow`, `slowdown_not_detected`, ...); a claim on a
capability that only groups selected ones, on an internal or an exempted one, or one that needs a
GPU where none can be had; a reason of the class `cannot_measure` that the plan did not show and
only a trial found; a command that did not run on the original or has no steady number; and a
claim with a criterion that this comparison did not run or left inconclusive. The detail's
`status` says how the comparison ended: `failed` (`slower` lists up to 20 of the failed criteria
by `perf-N` id, `slower_total` counts them, and `largest_slower_percent` with `allowed_percent`
is the slowest timed one), `inconclusive` (the measurement decided nothing about a criterion, or
no behavior comparison of the code ran a count criterion's check), `no_criteria` (the frozen
contract has none) or `not_measured` (the code has no comparison, or one that says why nothing
ran: its `reason`). For a job that is judged claim by claim the detail also names what was owed,
by id, at most 20 of each with `owed_total`: `unmeasured` (the frozen contract has no criterion
for them) and `undecided` (they have one, and this comparison did not run or decide it). It also
holds `criteria`, `widened` and `repairs` (`used`, `max`). Neither gap is ever a failure: a
candidate that keeps the behavior and is slower, or was not measured, is delivered with that
said. The `behavior` profile does not read performance.
`unresolved_unknowns` opens while a question the controller recorded with status `blocked`
(`record_unknown`) is not settled: by the job's own record something about the behavior of the
selected capabilities could not be established. Its detail counts those questions (`count`) and
lists them by id (`unknowns`) with the capabilities they name (`capabilities`). It is never a
failure, since nothing was observed, and it closes when each of them is recorded as `resolved` or
`dropped`. A question that is `open` is a note and opens nothing. What a reviewer reports
(`run_agent` with role `reviewer`) opens nothing either: a finding is the reviewer's word, which no
tool runs on the original or the candidate, so it holds a delivery only as the blocked question
the controller records for a finding it neither had repaired nor could dismiss, citing the
review's artifact. The `behavior` profile does not read the questions.

Each gap also says whether a tool of the job can still close it (`closable`, `acceptance.closable`):
a comparison, a repair or another candidate, a selection, an installation check,
another capture of the original's baseline or an update of a recorded question
(`unresolved_unknowns` is always closable: `record_unknown` with the question's `unknown_id` and
status `resolved` or `dropped` settles it). Where that is uncertain it can. Not
closable:

- a gap that holds `behavior_repairs` (`used`, `max`), whatever is said of it below. A controller
  job's report sets the key once the owner's limit on behavior repairs is reached
  (`repair_attempts` against `max_behavior_repairs`) and the job has nothing better than the
  candidate it holds (`acceptance.repairs_spent`): no repair call is left for the full
  comparison that failed. The key is set on `current_full_behavior_comparison_missing_or_failed`
  and on the gaps that only wait for that comparison to pass:
  `original_retained_checks_not_passed` and `behavior_obligations_incomplete`, and
  `performance_not_measured` when nothing was measured because behavior is not accepted. A
  delivery that requires `best_reachable` is then made, as `delivered_with_failures` with the
  failed checks listed. No gap holds the key, and the failure stays closable, while something
  that needs no repair call can still do better: the mainline's next step comes before the
  advice (drafts an author call left that no save took, a contract to complete or freeze
  again); an author call was made since the newest candidate and its output is not the job's
  candidate yet (drafts in an implementation workspace, a workspace's saved candidate nothing
  restored); the advice is to restore a saved candidate (`restore`, `restore_best`: a stop
  restores once, then delivers) or to observe missing evidence; or a saved candidate failed
  fewer items in its full comparison than the one the advice would deliver
  (`advice.candidates`). A comparison that is missing, targeted, diagnostic or saw frozen inputs
  change stays closable at the limit (a comparison closes it). The limit changes nothing about
  `owner_delivery_checks_not_passed` and `installation_not_passed`: a check or step that did
  not pass may have been inconclusive, and another run of it, which is no repair, can close
  the gap. A fixed job, which delivers on its adopted decision, sets no key;
- `unstable_observations` in a job nobody attends (`owner_attends` false): only its owner can
  declare such a check unstable, and no repair is asked of a verdict that changes on unchanged
  code. A delivery that requires `best_reachable` is then not held back by it: with the newest
  full comparison of the code passed, the delivery lists the gap and is `completed_with_gaps`
  where nothing failed. A delivery of code whose newest full comparison is one in which the
  check failed is `delivered_with_failures` and lists the check. The controller's guide has the
  agent give such a check at most one more repair, with the call's instructions saying that it
  is intermittent, and after that restore the best candidate and deliver it itself, with
  `require: any`: nothing in the tools counts that repair, and while the check fails in the
  newest full comparison and repairs are left, that comparison's gap is closable and holds a
  `best_reachable` delivery. A rerun that passes is still no pass. In a job its owner attends, a fixed job and a job saved before the setting
  existed the gap is closable;
- `owner_delivery_checks_not_passed` when every owner check that did not pass is one its owner
  excluded because it cannot be executed here (the gap lists them as `excluded`) or one whose
  batch got no GPU on a compute node (the gap lists them as `no_gpu`: the scheduler refused the
  request or did not start it in time; such a check did not run, is no failure, and its row says
  `no_gpu_within_wait_limit`). The job delivers with the gap and does not send the batch again;
- `installation_not_passed` without installation checks configured, or when every step passed
  but those the owner so excluded (`not_run`);
- `performance_not_preserved` when the comparison failed and the owner's `max_repairs` leaves no
  performance repair (the job then delivers with the gap). A failed comparison with a repair left
  can still close;
- `performance_not_measured` once the contract is sealed when the frozen contract has no criterion
  (the record's status `no_criteria`) or nothing can be measured at all (no contract, or one that
  cannot be read), and for a record of the command claims alone on code whose behavior has gaps.
  An inconclusive comparison (it is made again) and one that waited for the candidate's other
  evidence, or was never asked for, can still close. The two gaps of performance are read by one
  rule, the record's status: the detail's `unmeasured` and `undecided` say which claims are meant,
  and decide nothing here;
- `original_checks_not_verified` once the contract is sealed;
- `behavior_obligations_incomplete` once the contract is sealed when every cause its `causes` name
  (`acceptance.obligation_causes`, from the comparison's obligation ledger) is settled: `no_valid_test`
  (a capability whose coverage obligation says it has no valid test), `no_criterion` (a check the
  original failed, ran unstably or could not run here, or the original's own failure blocking a
  capability) or `no_case_on_original` (a check that ran no case on the original); the owner's
  decision 33. `failed`, `comparison_not_passed`, `not_compared` and `unverified` (any other
  obligation) can still close. `comparison_not_passed` is a cause only where the comparison did not
  pass for something else than the capabilities it left unverified (`acceptance.capabilities_alone`:
  a full comparison whose status is unverified, with checks compared, no issue but facts about the
  original and a capability result unverified): what leaves those unverified is in the ledger's own
  records, so the status adds nothing. (Before, it counted as a cause of its own, and a job with a
  selected capability that no check covers could not deliver with `require: best_reachable`: every
  comparison ended unverified with each check passed, and that read as closable.) Under a
  diagnostic contract the causes of such a comparison also name `not_compared`: what a selection of
  the checks leaves unverified the complete contract may verify. An internal capability of a
  graph-contract manifest that is verified through the external contract takes the settled causes of
  what would show it where none of those checks is a criterion (`acceptance._contract_causes`: no
  check or pinned checks only, `no_valid_test`; a check the original failed, `no_criterion`), and is
  `unverified` where one is;
- `current_full_behavior_comparison_missing_or_failed` once the contract is sealed when such a
  comparison is the gap (`reason: unverified`, no failure) and every cause it names (`causes`, the
  same codes, set only for such a comparison) is settled. A comparison that is missing, a screen,
  diagnostic, regressed or failed (until it holds `behavior_repairs`, above) or
  unverified for anything else can still close;
- `original_coverage_incomplete` once the contract is sealed, unless capturing the baseline again
  can change what it names: its baseline is stale (`stale` says why: captured under another
  contract, or before the original's environment was prepared again), a check of the original gave
  no verdict (`original_baseline_not_passed`), the baseline has issues of another kind
  (`baseline_issues`), or nothing says why it is not ready. The coverage audit, a selected leaf left
  without a valid test (test design is refused after the seal), no stable output contract and a
  check the original failed, ran unstably or its owner excluded (`acceptance.CAPPED`) do not change
  with a capture of the same original.

**Delivery.** `deliver(reason, require)` is blocked without a full comparison of the current
code (a screen never counts), when it saw frozen inputs change (`frozen_evidence_changed`), and
under a diagnostic contract ("save the complete contract, capture its baseline and compare
again"); in a controller job the tool table says each before the call, the frozen inputs' reason
first, as the report does (under the complete contract too: the owner's decision 34). Without a
selected candidate a controller job's delivery selects the current one (the state head's
`selected` says `by: "deliver"`, with the delivery's reason). `require` is checked on the
status the report gives before anything changes: `any` (the default) delivers it whatever it is,
`no_failures` only without an observed failure, `best_reachable` only when no gap is
`closable` (a comparison that failed holds the delivery back until its gap holds
`behavior_repairs`: the limit on behavior repairs is reached and the job has nothing better than
the candidate; the delivery then made is `delivered_with_failures`; with nothing capped, that is
`succeeded`),
`succeeded` only a succeeded delivery; one
that falls short is `blocked` with the status it would have had and every gap (`failed`,
`closable`, and where the report has them the checks its owner excluded here, `excluded`, and why
the baseline is stale, `stale`). Otherwise its status is the delivery report's: `succeeded` when it passed,
`delivered_with_failures` when it found a failure (with the unresolved failures listed in
`unresolved-failures.json`), else `completed_with_gaps`; never `failed`. A job past an unusable
baseline therefore delivers at most `completed_with_gaps`.
So does a job with performance acceptance on whose delivered candidate has a gap of performance
(`performance_not_preserved` or `performance_not_measured`): neither is ever a failure, and where
the owner authorized a remote and nothing failed, the delivery's publication is
`blocked_performance`; the summary says the gap in words. A job whose claims were all not
applicable, or could not be measured as its plan showed, has neither gap and can end `succeeded`.
The result of every job with the
switch, whatever its comparison showed, holds `performance` (numbers and status words of the
frozen contract, of the comparison of the delivered candidate's code and of the repairs spent,
and, for a job that measures, `gap`: the gap's name or null:
`performance_evidence.public`), and its `rewrite_progress` gains `performance_acceptance`
(one of five words, `performance_evidence.ACCEPTANCE`: `passed`; `not_preserved`, the comparison
failed; `not_established`, it decided nothing or there is none; `not_applicable`, the same in a
job that measures where nothing of what the project declares was owed a measurement, the case
without a gap above; `not_declared`, the project declares no performance),
`performance_repair_attempts` and `max_performance_repairs`. A job without the switch has none
of these keys.
Evidence of the same files observed on
another candidate is named in the result and the `delivery` record (`reused_evidence`: for each
kind, the artifact and the candidate it was observed on); the result page and report site bind it
to the delivered commit. The checks the controller flagged (`flag_check`) are listed in the result
(`flagged_checks`: alias, reason, evidence); they change no status.
So is what the job's own agents said and no check established. `unknowns` lists the questions
nobody settled (`record_unknown`, status `open` or `blocked`; at most 50, of more the blocked ones
before the newest open ones):
`id`, `status`, `capabilities`, the cited `evidence`, and one line each for the `question` and its
`blocker`, cut at 300 characters, with the job's and the original's paths named `<private>` and any
other absolute path `<path>`. `reviews` lists the reviewers' reports on record (the newest 50):
the `artifact`, the number of its `findings`, whether it is about the delivered code
(`delivered_code`) and the `candidate` that holds the drafts the reviewer read. A reviewer reads
drafts, so a report is about the delivered code when the drafts its call left are the ones the
delivered candidate was saved from, whichever candidate the job held during the call;
`delivered_code` is null where that cannot be told (a reviewer that changed files, whose changes
are discarded), and `candidate` is null then and for drafts no candidate was saved from. No
finding's text is in the result: it stays in the artifact (`nanolize job-state JOB --artifact
review-N`). Reviews and open questions change no status; a question left `blocked` is the gap
`unresolved_unknowns`, so that delivery is `completed_with_gaps` at best, `require: succeeded`
and `require: best_reachable` hold it back, and nothing is pushed. What `deliver` returns names
the listed questions and reports by id (`unknowns`, `reviews`). A fixed job has no controller to
record a question, and its delivery (`deliver(adopt=true)`), whose status is plugin's, reads none.
It pushes only a succeeded delivery to the remote the owner authorized (never from a fork),
writes the result page, report site, bundle receipt and delivery copy (never on a fork), saves a
bound `delivery` artifact, records the terminal event and then seals `delivered`. It ships the
commit of the current candidate's record, and only when the sealed tree is exactly that commit
(no tracked change, no untracked file); anything else is an integrity error and nothing is
rendered, exported or pushed.

## Contracts, revisions and owner authorizations

A controller job is held to a **contract**: a plan of the manifest's behavior checks and
knowledge, planned on the original. It starts under the owner's reviewed contract, `initial`.
Each contract's plan is `plans/<contract id>.json`; `plan.json` is always the current contract's,
so every stage reads `plan.json`.

- `save_contract(reason, notes, check_names, environment)` (after the first checkpoint) saves a
  **diagnostic contract**: some of the requirements' checks (`check-N` ids of `obligations`;
  omitted: all, `[]`: none; names are refused), with notes and environment notes for the author
  (hypotheses, never executed). An adapted check and the check it adapts are selected together.
  It never changes what the job must deliver: acceptance is judged against the contract that
  carries the requirements, and a comparison under a proper selection is diagnostic.
- `request_revision(revision, wait)` only proposes: a `reason`, and appended checks (`checks`,
  `prepare_checks`, `candidate_checks`, `installation_checks`) under new names and/or a whole
  replacement `knowledge` library bound to the same source and scope. A reason alone or an empty append is refused. It is validated
  statically (planned, never run) and saved as a `revision_request` artifact; the planner's
  reasons for a refusal reach the owner, the controller gets one fixed text. With `wait`, in a
  job its owner attends (`owner_attends: true`), the controller's request stops the worker and
  the job is paused (`awaiting_authorization`); in any other job it is put on record with a
  `note` and the job goes on. An owner's request through a running worker pauses the job in
  either case; the owner's own request by hand seals the wait and returns
  `{"outcome": "requested", "awaiting": ...}`, and the job is paused once the call ends.
- Only the owner grants: `nanolize job-authorize JOB --revision revision.json --allow-execution`
  with `--request-id ID` (the request as proposed) and/or `--expected-revision R` (one of the two
  is required; alias `control-authorize`, which requires `--expected-revision`; MCP
  `job_operation(action="authorize")`; controller jobs only). Nothing runs; the job must not be
  running (it may be paused, stopped or cancelled resumably, delivered, or a fork). The grant is an
  `authorization` artifact named by an `owner` journal line, and the owner revision is the
  authorization the last checkpoint's state head names (an authorization whose command died
  before that seal grants nothing). `config.json` is never rewritten: every launch runs under it
  as the authorizations in force extend it (`job_runner.configured`).
- An authorization brings a contract that carries the new requirements, audits their readiness,
  advances both environment revisions and clears the selection: every earlier observation stays
  on record and stops supporting acceptance. Written code and the current candidate are kept. It
  ends a wait for an authorization, never one for an answer, and leaves the job paused (a
  cancelled job's `cancel.json` goes with it). A delivered job is reopened: its delivery is kept
  as a `delivery_record` artifact (the public status and result, and the private export and
  unresolved-failures records, whose files leave the job directory), and the next delivery makes
  its own copy. The files its appended checks freeze become the verifier's with the same seal
  (`contract.protection`): `rewrite-state.json` gains them among `protected_files`, a test module
  a new check runs by name among `frozen_test_modules`, and the job's author's
  `verifier-files.json` names them, before any baseline of the new requirements is captured
  (both lists only grow; an implementation workspace made earlier gets the job's notice before
  its next author call). Whatever reads that record reads it when it acts: the original's
  source is lent to an author without those files, and an integration leaves out an author's
  file there and puts the original's file back where the candidate does not hold it
  (`rewrite.integrate`: from the original's commit, and only where the committed file is the
  one the baseline observed, so a file a preparation or the original's Git attributes wrote
  otherwise is left as it is; the integration's record names the paths that then hold it,
  `restored_verifier_files`; a repair outside a job puts nothing back). The candidate the job
  has when it is authorized is not changed by
  the authorization: where it had changed or removed a file that is now frozen, its first
  comparison under the new requirements is `unverified` (a frozen input changed) and the mainline
  stops there, overridable; saved again (`restore_candidate` of it, or any later save), it holds
  the original's files and is compared. A revision whose check would freeze production source
  as its own oracle is refused with the reason the seal gives for such a check, and nothing is
  saved.

**Re-freeze.** A change of contract installs `plan.json`, the contract's stored plan and the
author's control inputs (`contract.json` and the knowledge) in one sealed step. What must still
run under it is `contract.pending(state)`, which the controller sees as `contract.refreeze` and
the default step runs first: `capture_baseline`, unless one was captured since the contract in
force was saved. Nothing else is owed (no step writes test facts, also for new requirements).
Tests are designed only before the first checkpoint: leaves that new requirements leave
uncovered stay coverage gaps. A contract of every requirement validates leaf tests; a proper
selection's baseline does not.

**Ids.** Under every contract that holds all requirements the `check-N` ids are one space (the
requirements' numbering only grows). Under a proper selection the evidence tools, the handoff and
the author use the selection's ids, `save_contract` and acceptance the requirements', and
`contract.obligations` maps them (each obligation's `current`).

**Recovery.** A change of contract keeps the sealed bytes of the files it replaces aside
(`contract-change/`); recovery, a resume, a call by hand, a fork and the next change put them
back when the job's seal did not move since (`contract.reconcile`), or keep the change when it
did.

## The controller loop

`strategy="controller"` is the default for new jobs. Each round a source-free controller agent
gets the round's context as one line of JSON after its guide (the prompt catalog's `controller.guide`;
also saved as `context.json`) and answers with a batch of tool calls. In a job with performance
acceptance on whose project declares performance (`performance.held`), and in no other, the
guide is followed by one more paragraph
(`controller.guide.performance`), the context has `job.performance` (`tolerance_percent`,
`max_repairs`, `repairs_used`, `repairs_left` and `criteria`, the number of criteria in the frozen contract;
in a job that measures what the project itself declares also `scope`, `declared` and `claims`,
each claim by id with its capability, its device and how it ended), and
`compare_performance` is among the tools (none of the three in the draft job of a pair, which
freezes no performance contract: see Two jobs; and none in a job whose project declares no
performance, whose agents read what those of a job without the option read). While its owner's parallel
mode is on, the guide's paragraphs on that mode (`controller.parallel`) follow the guide (and that
paragraph, in a job with both), before the
context (`controller._prompt`); a job without the mode reads the prompt it always did.

- **The context**: the job (phase, attempts, budgets), `advice` (below) with `advice.step`, the
  call the job makes when the agent does not choose, the state `head`, the `contract` (null
  before the freeze: the contract in force and the requirements', the owner revision, what is
  awaited, the `obligations`, revision requests since the latest authorization and `refreeze`),
  `artifact_index` (`{id, kind, tool, candidate}`), `operations` (`{id, tool, status, outcome,
  candidate}`), `tools` (each tool's name, its parameters as JSON schemas, the required ones and
  what blocks it now; the guide describes the tools; the tools a controller does not see (above) and the
  fixed strategy's `charge` and `adopt` are left out, and an
  answer that names one of them is invalid for that call, with why; while `owner_attends` is false
  `request_clarification` and `request_revision` carry a `note` that a question or request is only
  recorded, nothing waits and no answer comes; in a job whose owner configured no delivery check
  `run_checks` carries a `note` that it has nothing to run without `check_names`, and the context's
  `job` counts the owner's checks as `delivery_checks` and `installation_checks`), `last_results` (every call since its last
  usable answer's context, at most 40, with `omitted_results`: a background call that ended
  while the agent answered, which that context showed running, is among them),
  `previous_rounds` (the latest 5), the issue
  `handoff`, `repair_history`, `scopes`, `workspaces`, open `unknowns` and `clarifications`
  (`question_counts`), `flagged_checks`, `follow` (below), `stage` (the stage tag of `advice.step`'s
  tool: `freeze`, `rewrite`, `verify` or `deliver`; `freeze` until the seal, null
  for a stop) and the
  `budget` (rounds used and allowed, this round's seconds, `tokens_used` and `max_total_tokens`,
  `author_attempts_left`, `behavior_repairs_left` and `optimization_attempts_left`, null where
  unbounded; the limit on behavior repairs is `job.max_behavior_repairs`, null without one, and
  what is spent of it `job.repair_attempts`), `acceptance` (the
  delivery acceptance report of the current code, short, `acceptance.summary`: `status`, what a
  delivery would give now or `blocked` with its `reason`; `best_reachable`, whether a delivery with
  that requirement would be made now, both judged as that delivery would, which selects the current
  candidate when none is (so `candidate_not_selected`, listed as closable while nothing is
  selected, closes itself at the delivery); each gap with `failed`, `closable` and its ids, counts and
  reasons, a baseline's `baseline_problems` with their text (each cut at 500 characters, as
  `capture_baseline` cuts them); `not_criteria` and `known_unstable`, the checks that are no criterion
  or that the owner declared unstable, by alias with why, at most 50 each; computing it writes
  nothing) and `caps` (after the seal: `seal_contract`'s caps). Each scope of `scopes` names in
  `after` the earlier scopes
  it builds on (those holding its capabilities' parents and dependencies, and for a later part of a
  group cut into parts the earlier parts its files import (every earlier part where the plan does
  not hold the imports of one of its files); in a job whose plan does not say how it
  is cut, a plan made before `scopes.RULE`, the part before it), which `scopes.layers` puts in
  dependency layers: a scope with an
  empty `after` in the first, any other one in the layer after the latest of those it names. In a
  job whose manifest is bound to a structure index the context also has `scope_references`, once
  the contract is sealed and only when there is one: the pairs of scopes of one layer whose
  original files refer to each other (`pairs`: scope ids, the layer and counts; `omitted_pairs`
  where a long list was cut), with a note on what that means; a report, for which nothing is cut
  or ordered differently
  ([what a job says from the index](structure-index.md#what-a-job-says-from-the-index)). While
  the owner's parallel mode is on the context also has `parallel`: the mode's settings, `groups` (the
  job's `run_parallel_agents` calls that started, by any caller in any session) and
  `speculate_groups` (those of them with `group` `speculate`). A prompt
  over 1 MiB, or a context that cannot be saved as UTF-8, is an unusable round that uses no tokens.
- **Its read-only workspace** holds `contract.json` and `knowledge/`, `history.jsonl` (every
  operation; a call the owner made by hand shows only its outcome), `results/<artifact id>.json`
  (a large result of its last batch) and `issues.jsonl`. No source or raw output;
  checks appear only as aliases, also in `seal_contract`'s problems. `knowledge/` holds the index
  (`index.json`, whose `record_files` names the files below) and the frozen records split per
  selected capability (`<capability_id>.json`: its contracts, the relations it is a side of, the
  evidence they cite and its requirement evidence) and for the global requirements
  (`_global.json`: with the blocking issues, the policy and the source budget). They are written
  once for each knowledge package the job installs, into `controller/knowledge/<digest>/` of the
  job directory, read-only, under the inputs' lock (`contract.inputs_lock`), and each round's
  workspace gets hard links of them (`controller._records`): a round copies none of the package,
  and a sandboxed runner reads them as any file of its workspace (a symbolic link would point
  outside it). The round's snapshot of its workspace allows those links and binds their bytes; a
  round that changed its workspace drops the cache, which the next round writes anew, as it does a
  cache that lacks a file its manifest names (a worker killed while it dropped one).
  `get_knowledge` still reads a bounded slice of the same package.
- **The answer** is `{"calls": [{"tool", "arguments_json", "request_id", "background", "when"}],
  "reason", "follow"}` (at most 24 calls, none only with `follow`; `request_id`, `background`,
  `when` and `follow` may be null; the record keeps the
  first 1000 characters of `reason`, and an answer is not refused for a longer one). Calls run one at a
  time and each gets its line or a receipt: a call `parse` finds invalid (an unknown tool or
  parameter, a value its schema refuses, a condition or reference that names a later call or a field
  its tool does not return) records what was wrong and every call after it is `skipped`, conditional
  ones too, while the calls before it run; after a call that changes the job was blocked, failed or
  got a receipt instead of running, or an author call or a save whose output was rejected, the later
  calls without a condition are `skipped` and those with one are still judged (below). Either way
  the batch did not run to its end, and the answer's `follow` is not taken (the owner's decision
  62). A refused
  call that only reads or communicates (a neutral tool but the three workspace tools) ends nothing. A batch cut
  short by a hold, a wait or a stopped worker is settled at the next launch the same way, except a
  call that may have run (`interrupted`); a batch chosen before an owner's authorization is over.
- **Conditions and references.** `when: {"call": N, "outcome": [words]}` runs a call only when
  call N of the same answer (an earlier one, numbered from 1) ended with one of the words: its
  result's `outcome` (`ok` when it has none), `blocked`, or the status of its receipt (`skipped`,
  `not_triggered`, `invalid`). Otherwise the call gets a `not_triggered` receipt and the batch goes
  on; after a failed call that changes the job only the calls with a condition are judged, the
  others are `skipped`, and `follow` is not taken, whatever that branch did. A string argument that
  is exactly `"$N.field"` is the field of call N's result, put in before the call runs: `candidate_id`
  (the four saves, `save_workspace_candidate` and a `run_parallel_agents` split), `workspace_id`
  (`create_implementation_workspace`), `artifact` (`run_checks`, `compare_behavior`,
  `check_installation`, `capture_baseline` and `design_leaf_tests`), `request_id`
  (`request_revision`, `request_clarification`) and `unknown_id`: ids a string
  parameter takes, since `parse` checks a reference as the string it is (a list or a flag of a
  result, such as `seal_contract`'s `caps`, is offered to no reference, and neither is `run_agent`'s
  `attempt`, a number no parameter takes: the owner's decision 63). `parse` refuses a condition or
  reference that names a later call or a field its tool does not return, a speculating
  `run_parallel_agents` group's `candidate_id` included (the call is `invalid`);
  one that cannot be resolved (its call did not run or returned no such value) leaves the call
  `skipped`, which ends the batch as a refusal would when the call changes the job. A condition or
  reference to a call running in the background waits for it to end. A screen that finds nothing to
  repair says `cleared: true` and ends `unverified`, or `regressed` where one of its checks gave no
  verdict on the candidate, so a full comparison meant to follow a clear screen takes the condition
  `unverified` (the owner's decision 40; a screen in which a check ran out of its time limit ends
  `regressed`, and the call is then `not_triggered`). These receipts are journaled as the batch goes on, in order (`next_step`); `peek`
  writes none.
- **Delegation.** `follow: {"until": stage, "max_steps": n}` (a stage of `freeze`,
  `rewrite`, `verify`, `deliver`; `max_steps` 1 to 20, null for 10): once every call of
  the answer has its line (at once without calls) and the batch ran to its end, the job takes
  `advice.step` (as the worker
  takes it, `advice.taken`) without asking, until the step is a stop or the job is delivered; its
  tool's stage comes after `until`; the advice's action is a decision (`behavior_repair`,
  `delivery_repair`, `performance_repair`, `task_optimization`, `restore`, `restore_best`, `fail`,
  `pause`, and `deliver`
  unless `until` is `deliver`; a step that comes before the advice, such as saving an author call's
  drafts, is none); `max_steps` steps ran; the last step was blocked, had its output rejected or
  ended with an outcome the mainline does not go on from (`advice.NORMAL`: `created`, `passed`,
  `done`, `ready`, `completed`, `selected`, `checks_passed`, `saved`, `not_configured`, `disabled`
  by tool; the test design's `not_run` only with the reason
  `design_off` or `no_target`, `advice.NOT_RUN`, the owner's decision 31; the comparison's
  `unverified` only for a screen whose `cleared` is true, which the mainline follows with the full
  comparison, decision 41; a performance comparison only `passed` or `no_criteria`, so one that
  failed, decided nothing or measured nothing asks the agent; a seal with baseline problems is
  none; in parallel mode a
  `run_parallel_agents` group that ended `done` or `partial`, after which the parallel mainline
  writes again what a split's candidate lacks, goes on to the next group or verifies); or the owner
  authorized or called a tool that is no
  query since the answer, or the job was held or resumed. Then the agent is asked again. The steps
  are journaled with the controller's caller and `ref: {"round": n, "follow": k}`; they take no
  round and do not count as unusable ones. A round is usable when its delegation took a step that
  changed the job (one that ran, but a save of unchanged code), whatever its calls did. Otherwise
  an answer with calls is judged by its calls, a delegated save of unchanged code counting as the
  same save made by a call (a look and a delegated save of unchanged code are unusable, as a look
  and that save as a call are), and an answer with `follow` alone is unusable: a refused step, such
  as a delivery `best_reachable` held back, changes nothing, though the context's `follow` counts
  it among its `steps`. A delivery it reaches requires `best_reachable`: a blocked one ends the
  delegation. A batch that did not run to its end takes no step (the owner's decision 62,
  `controller._cut_short`): a call that changes the job was blocked, failed or got a receipt instead
  of running, an author call or a save had its output rejected, or the answer held an invalid call;
  `follow` is then not taken, as a later call without a condition would not run, and the controller
  reads the results in its next round. A batch that ran to its end delegates, also when calls of it
  were `not_triggered` or a call that only reads or communicates was refused. The context's `follow`
  shows the latest delegation (`round`, `until`, `max_steps`, `steps`).
- **The first repair by delegation.** `follow` may also hold `"repair": true` (left out, null or
  false: nothing changes). The delegation then takes the job's first behavior repair instead of
  stopping before it (`controller._first_repair`: the advice's `behavior_repair` while the job has
  spent no repair call, `job.repair_attempts` 0): the mainline's repair call, without instructions,
  whose author reads the failed checks and the handoff in its standard feedback (in parallel mode
  one split for the scopes that fail), then its save and its comparisons, and on. Any later repair,
  a delivery repair, a performance repair, an optimization and a restore still ask the agent, and a
  repair that does not hold ends the delegation, as any outcome the mainline does not go on from.
  The round's record keeps `repair: true` in its `follow`, and the context's `follow` shows it.
- **Instruction texts.** An author call's instruction text (`instructions` of `run_agent` and of a
  request, the `instruction` a workspace's call is recorded with) is one line of the context, in
  `last_results` and in `workspaces` (`controller._lean`), where that line is shorter than the
  text: its first 200 characters, its length and where the whole text is, `history.jsonl` of the
  round's workspace, in the parameters of its operation (a result's line names the operation; a
  workspace's record names none, and of a call the owner made by hand the agent sees no
  parameters). `advice.step` keeps its parameters as they are, also the text of a split's request
  that the mainline writes again: an agent may answer with that call. The agent wrote the text
  itself; whole, it came back up to three times in the next round's context, and stayed in every
  later one.
- **Optimization for size.** An author call of role `optimize` is refused (`blocked`, by
  `run_agent`, `run_workspace_agents` and `run_parallel_agents` alike, before anything is spent)
  when it could only be for size (`advice.size_only`): the job has made no
  performance repair, and its owner named no number of optimization attempts other than the
  default. The reason says so, and what allows one. The context's `budget` then shows
  `optimization_attempts_left` 0, as do the run page's budgets (`run_flow._budgets`), and the
  mainline writes no optimization request again.
- **Request ids.** A call with a request id never runs twice: a request the journal holds gets a
  `skipped` receipt naming its operation, a conflicting id an `invalid` one, and either ends the
  batch when the call changes the job. Two calls of one answer never share an id.
- **Background calls.** A call with `background: true` returns `running` and the batch goes on
  beside it. After one round while it runs, the job waits for it to end before it asks again, so
  the agent gets one round per background operation in flight, and no stop cuts a background
  operation short.
- **One correction.** An answer that validation refuses before any of its calls ran (its first
  call is invalid: an unknown parameter, a text over its limit, a malformed request id; or the
  answer has not the answer's form) is not lost at once: the same round sends the prompt again
  with what was wrong, and the agent answers once more. Only when that answer is refused too is
  the round `invalid` (or `unavailable`), as before. The correction runs within the round's own
  time and the token budgets; the round's decision line holds the usage of both answers and, under
  `correction`, the refused answer's errors and tokens. When only one of the two answers reported
  its tokens, the line keeps those with `usage_complete: false`: the owner's `max_total_tokens`
  counts them, and so does `total_tokens`, which treats the round's usage as unknown. An answer whose
  first calls can run is not corrected: they run, and the rest get their receipts.
- **Unusable rounds**: no usable answer, a refused or invalid first call that changes the job, a
  round whose only change is a `save_candidate` with `unchanged` true or, in a job with performance
  acceptance on, a `compare_performance` with `repeated` true (one of its calls, or a step
  of its delegation: the code already had that candidate, or that measurement), a round of calls that only read or communicate (the neutral tools but
  `run_workspace_agents`, `create_implementation_workspace` and `save_workspace_candidate`) after a
  round of the launch that moved nothing either (the first such round after one that moved the job
  is usable), or an answer with `follow` alone whose delegation changed nothing (no step it took
  ran, or each one that ran saved unchanged code or returned the measurement that stands). A round whose delegation then took a step that
  changed the job is usable, whatever its calls did. After `max_failures` unusable rounds in a row the rest of that
  launch follows the advice; a resume asks again. So does a round whose usage is unknown (none
  reported, or one answer's only) under `total_tokens` (`usage_unknown`): the budget cannot be
  enforced without it for the rest of that launch, a resume asks again, and the tokens the rounds
  reported count against `total_tokens` in every launch.
- **`controller_policy`**: `max_rounds` (20 for each hour of the job's time limit, at least 100 and at most 1000), `max_failures` (3), `run_timeout` per round (900 s),
  `total_seconds`, `total_tokens` (null: unbounded), `max_parallel_agents` for workspaces (2, at
  most 8), `owner_attends` (false: nobody answers while the job runs, so the job never
  pauses for its owner: `request_clarification` and `request_revision` with `wait` put the request
  on record, say so in a `note`, and the job goes on, and the gap `unstable_observations` is not
  closable, see Acceptance; true: such a request pauses the job until its
  owner answers and resumes it; the round's context always says `job.owner_attends`; a job that
  pauses for an answer names this setting in the pause's message; a job saved before the setting
  existed, or with `true`, stays attended when it is resumed), `evidence_reuse` (true: what was
  observed on a candidate with the same files, contract, revisions and check environment is
  evidence for a new one, see "Evidence of the current code"; false: only what was observed on
  exactly the current binding; the context says it as `job.evidence_reuse`; a job saved before the
  setting existed reuses),
  `parallel` (parallel mode, off unless
  `enabled` is true, which `nanolize review --parallel` sets, as the skills' `parallel=on` does
  through the MCP tool's `controller_policy`: `max_agents`, 8 and from 2 to 8, the
  author calls of one parallel group that run at once, which while it is on is also the limit of
  `run_workspace_agents` instead of `max_parallel_agents`; `speculation`, 2 and from 1 to 4, the most
  versions one speculate group may try (a group has at least two requests, so 1 allows no
  speculate group); `widen`, true: the concurrency settings the owner left
  unset are configured wider, so the job's `config.json` says what it uses: `check_validation`
  `max_workers` 16 (4 otherwise) and
  `check_executor` `workers` the CPU quota of the machine that configures the job, at most 16 (1 here
  otherwise; left unset beside the owner's `cpus`, by which a node's batch already runs as many as
  it was allocated; every batch of the job asks for 4096 MB of memory for each check the job runs
  at once where the owner set no `memory_mb`, 65536 MB for sixteen and never more, 32768 MB at
  least; what it runs at once is the more of its check workers and of the leaves its knockouts
  take at once, `max_workers` as far as the owner's `cpus` let them, so it is 65536 MB also where
  the owner named fewer `workers` alone), and the freeze of such a job runs the same steps with
  less waiting and less
  repetition: a round of `design_leaf_tests` tries the files of the leaves whose designers have
  ended while the other designers still write (each light file seven times; a round's benchmark
  files wait for its last designer and are timed together then where the job measures what the
  project declares, which is the default, and wherever the timing runs on this machine), the
  accepted files
  are held together by the capture that follows the design and not once more before it, and
  the capture that `settle_untested` owes binds what the capture before it observed to the
  settled plan where the settle kept every capability and a capture would read the same of that
  plan (result `rebound`, no check of the baseline runs; a settle that left a capability out, or
  after which a capture would read something else of the plan, is captured as before; where the
  selection removes source the scope baseline of the settled plan is made either way);
  `layers`, false: with true the mainline writes a first implementation by dependency layer, as
  without the mode, and not in the one group or two that end sooner (see Advice); an unknown key
  or a value out of range is
  refused; only a mode switched on is kept with the job, whole, so a job whose owner left it off
  has the configuration, the context, the prompt and the mainline it always had; while it is on,
  every round's context has `parallel`: these settings, `groups`, the `run_parallel_agents` calls
  of the job that started, and `speculate_groups`, those of them with `group` speculate; the
  round's prompt has the guide's paragraphs on the mode, `run_parallel_agents` runs (see Parallel
  groups) and `advice.step` takes the parallel mainline (see Advice); two decisions are then the
  agent's earlier than the first full comparison, both after the seal: a round is held before
  every author call the mainline would make for the first implementation, so the agent decides
  how the scopes are grouped (which are written at once, in how many calls; until the first
  full comparison the context's `first_implementation` says what is `written`, what is `left` in
  the mainline's groups, whether the mainline still writes it so, in `ways` what writing all the
  scopes by layer, in one group or, where the layers are more than two, in two would take
  (`scopes.ways`: each way's groups, an estimate of its minutes and the share of the imports
  between scopes it leaves blind, the mainline's marked: of a plan of two layers that may be the
  layers, which are its two groups), and in `sessions` how long the job's author sessions took; without a usable answer the
  mainline's groups are taken, and they write what the agent's calls left unwritten), and the draft job of a pair goes on after its first
  implementation (see Two jobs); the controller can neither
  switch the mode nor change its settings) and `runner_argv` (default: the job's codex model with `--sandbox read-only`;
  required when the job's runner is not codex).
  For Claude Code (and only for it) nanolize ships such a runner:
  `["python", "-P", "-m", "nanolize.runners.claude_controller", "--settings", "/path/to/claude-settings.json", "{result_path}", "{schema_path}"]`
  (`-P` keeps Python from importing out of the round's workspace; the adapter refuses to run without it).
  It runs one headless session for a round inside bubblewrap with the round's workspace mounted
  read-only and the harness's record of the round hidden, takes the session's final message as the answer (one JSON object with the keys the
  schema requires; a finished session without one is asked once more), reads the round's time
  limit from the harness's request and reports the round's usage. Its settings file, shared with
  the author's and the roles' adapters, is described under
  [Claude Code adapters](graph-rewrite.md#claude-code-adapters-claude-code-only). Its
  `controller.tools` (`Bash,Read` by default) is what the session may use to read its workspace:
  one without a tool that reads files, such as `Read` or `Bash`, leaves it unable to read
  `history.jsonl`, `issues.jsonl`, the knowledge records and `results/`, and since a controller has
  no history queries, it decides from its prompt and what `get_knowledge` returns (the owner's
  decision 52).
- Each consulted round's decision line records the answer, the `advice.next` it saw, `default`
  (the advised tool, or `stop`), `through` (the journal line its context was made through),
  `tokens` (what token budgets count) and `cached_input_tokens` (the part of the input read from
  the model's cache). A round a stopped worker interrupted is recorded `unavailable`, with what its
  saved receipts say it used, before the next round is admitted.

The agent decides every step, delivery included. When it is unavailable, answers unusably or is
out of budget, the round takes `advice.step`, read again once the round has ended (the round's
own tokens may have spent the owner's limit, or the author time run out while it ran). Only a
delivered job or a stop the agent may not override (a fail with nothing held, a pause after
repeated refused output) ends the loop without asking. Four stops are overridable
(`strategies.Stop(overridable=True)`): an original baseline that is no usable oracle
(`BaselineUnusable`: the newest capture under the contract in force and the original's
environment revision, else the sealed one, so a usable capture clears it), a comparison that saw
frozen inputs change (`CheckpointInvalid`), and a fail or a wait for budget (the job's time or the
owner's tokens ran out with nothing accepted, `execution.budget_wait`) while the job holds a saved
candidate, drafts an author call left that no save took, or an implementation workspace (one
`create_implementation_workspace` made, or one of a `run_parallel_agents` group that started,
such as a group that saved nothing because a session could not run). Such a stop never
cuts the agent's batch: its pending calls run first, then the agent is asked, and the stop
applies only when it does not answer. The first two (and the stop of an unsafe baseline before
`seal_contract`, `BaselineUnusable` too) would end the job for good, as in the fixed pipeline;
where a resume asks the agent again (its round had no usable answer, or the launch asks it no
more: `max_failures`, `usage_unknown`) the job is `paused` instead (`waits_for:
controller_unavailable`, `execution.ControllerUnanswered`), with its candidates and evidence,
also before its first checkpoint (the resumed freeze goes on after the steps it ran). Out of
rounds, seconds or tokens nothing would ask it again, and the stop stands.

The author's feedback for each call of a controller job carries the controller's request
(`controller_request`: `{role, instructions, capabilities, issue_ids}`), `handoff`,
`repair_history`, `repair_context`, the owner's `clarifications`, why the contract in force was
saved (`contract_refinement`) and, after a refusal, `rejected_output`;
the catalog's `author.prompt.controller_job` is appended to the author prompt. Fixed jobs keep exactly the
feedback and prompts plugin gave them.

**Advice** (`strategies/advice.py`). Plugin's repair policy on a progress rebuilt from the
ledger for every call (`recorded`: candidate records, refused author calls and saves, and the
author calls of the journal); nothing of it is stored:

```json
{"next": {"action": "restore_best", "reason": "repair_stalled", "stop_reason": "repair_stalled",
          "candidate": "candidate-5", "behavior_accepted": false, "restore": "candidate-2"},
 "candidates": [{"candidate": "candidate-1", "mode": "initial", "source": "author", "failures": 5,
                 "scope": "full", "accepted": false, "signature": "3f9c0a1b77de"}],
 "best": "candidate-2", "accepted": null, "stalled_rounds": 3, "alternating": false}
```

`next.action` is the author mode to call, `verify` (`missing` names the evidence kinds the
current candidate lacks, `screen` the checks to compare first after a behavior repair), `restore`
or `restore_best` (with `restore`: the candidate), `deliver`, `fail` (no author call is left and
nothing can be delivered) or, in a controller job, `pause` (output was refused
`MAX_CONSECUTIVE_REJECTIONS` times in a row in a job without an attempt limit); there `fail` and
`pause` name the newest refusal (`rejected`), and before it fails the advice verifies a current
candidate without evidence, else restores the newest candidate a workspace saved. `failures` and
`signature` are null until a candidate has evidence; a screen's count is a lower bound. `best` is
the repair round with the fewest failures, `accepted` the candidate that passed behavior
acceptance, `stalled_rounds` the repair rounds since the best, and `alternating` is true when the
last three authored, fully compared candidates failed the sets A, B, A. For `stalled_rounds` a
screen in which no check has fewer failing items than when it was last observed is a stalled
round, so narrowing the screen is no progress by itself. What was last observed is the newest
full comparison, brought up to date by the screens after it, and it is held against a screen
only where it is certainly about that candidate: one an author repaired from the candidate of
the round before and the job compared once (the policy reads a candidate's newest comparison
alone). After a restored candidate, a workspace's drafts, a candidate without a counted round
or one compared several times a screen is counted by its own items alone, until the next
full comparison. An author call without a receipt (raised, stopped, interrupted, running)
counts only when its charge was sealed. A call the
job gave back to the owner's limits counts not at all: one stopped at nanolize's time limit with
drafts (`time_limited`), and one the model service refused (`unavailable`, on the receipt and on
each call of a workspace batch, whose line keeps its calls' results when it stops the job for one).
Stopped at nanolize's time limit means that nanolize stopped the author's process there, or that
its runner ended its session for that time (`NANOLIZE_RUNNER_DEADLINE`) at most 300 seconds, and
at most a fifth of the call's time, before it, with exit status 124, as the Claude Code author
adapter does to report its usage (`execution.reporting_time`). A runner that exits 124 earlier
stopped at a limit of its own (a wrapper such as `timeout`): an ordinary failed call, counted.

In a job with performance acceptance on the policy reads the performance comparison as well,
folded into the report it decides on, and the order of its chain is
the priority: behavior repair, delivery repair, performance repair. `missing`
names `performance` while the code of a behavior-accepted candidate has no such comparison
(never in a job whose project declares no performance: nothing can be measured there).
`next.action` is `performance_repair` (reason `retrying_performance`) for a behavior-accepted
candidate whose comparison failed, before any optimization and as long as the owner's
`max_repairs` allows one. When it does not (`performance_repair_limit_reached`) that is no stop:
the advice is to deliver, and the delivery has the gap. A count check that did not pass in the
behavior comparison changes none of this: it is no failed check, so it asks for no behavior
repair and keeps no candidate from behavior acceptance, and its criteria fail in the performance
comparison, which reads them from that comparison. A behavior repair the advice decides for
failed behavior checks is told the count criteria the same comparison showed failing, and no
performance repair is scheduled before `compare_performance` measured a behavior-accepted
candidate. Two more restores of `accepted` (reason
`restoring_accepted_candidate`): after an optimization that left a benchmark failing which the
accepted candidate passed, recorded among the failed optimizations with the reason
`performance_not_preserved` and the benchmarks' ids, and after a performance repair that broke
behavior, which stays counted. `accepted` is ranked by performance before size (a candidate
whose comparison passed replaces one whose comparison did not, whatever their sizes), and each
row of `candidates` has `performance`: `passed`, `failed` or `not_measured` (also for an
inconclusive measurement and a contract without a criterion), null until the candidate's
evidence is complete. As with behavior over size, this is advice in a controller job: no tool
refuses an optimize call on a candidate whose benchmarks fail.

`advice.step` translates the advice into a call: before the seal the next freeze tool of
`freeze.order` (in a controller job without the steps its leaf test policy turns off; with
recipes, the original's and then the candidate's preparation after `create_workspace`; a step
that ran is known as the freeze tools know it, by its name, and a preparation by its target,
`original` when the call named none, whatever recipes it ran; `capture_baseline` again before
`seal_contract` while the job owes one, which the seal refuses: `baseline-result.json` was captured
for the plan before a design that committed files, or, in a controller job, at another revision of
the original's environment); then
`save_candidate` for an author call's drafts (also those of a call
that ended without a result once no operation runs it, when it changed them); under a diagnostic
contract `save_contract` without `check_names`; the re-freeze (`contract.pending`); then an author
mode is `run_agent` with its role; `verify` the tool of the first missing kind (`run_checks` with
the delivery checks, `compare_behavior` with the screen, `check_installation`,
`compare_performance` in a job with performance acceptance on whose project declares
performance); a
restore `restore_candidate(candidate_id, reason)`; `deliver` a full
comparison first when the candidate's is a screen, `select_candidate` unless it is selected, then
`deliver(reason)`. When the worker takes an advised `compare_behavior` and no saved baseline
supports the original any more, or an advised `seal_contract` and the baseline it would seal no
longer does, it captures the baseline first (`advice.taken`; only the worker fingerprints, so the
context may still name `compare_behavior` or `seal_contract`). A restore or delivery whose
reason is a stop reason (`repair_stalled`, `attempt_limit_reached`, `repair_limit_reached`,
`time_exhausted`, `token_limit_reached`, `inconclusive_checks`, `controller_stopped`,
`frozen_inputs_changed`)
records that stop: later advice delivers the restored candidate once it is verified instead of
repairing it again, and the job announces the stop once (event `repair_stopped`).
`repair_limit_reached` is the stop at the owner's limit on behavior repairs: the policy would
call for a behavior or delivery repair and `repair_attempts` has reached `max_behavior_repairs`
(a performance repair is counted apart and never stopped by it). As on any stop, an unaccepted
candidate gives way to `accepted`, else to `best`, which is restored, verified again and
delivered, as `delivered_with_failures` with the failed checks listed when it still fails. A
fixed job does exactly this; in a controller job it is the advice. It is no stop for a budget
the owner can add to (`BUDGET_STOPS`: `time_exhausted`, `token_limit_reached`), so the job
never waits for its owner on it.
`frozen_inputs_changed` is the stop a comparison that saw frozen inputs change makes while a
behavior-accepted candidate is saved: that candidate is restored in its place (without one, or
on the restored candidate itself, the advice still delivers nothing on such evidence). Files a
candidate's own code wrote into the project while its checks ran are no frozen inputs changed:
they are a defect of the candidate (`checks_added_files`), whose paths a repair is given. The
contract's instructions tell an author both costs before it writes (a source, test or dependency
file that appears sets the results aside; one that is changed or removed, or added where a file
of the verifier's is read, stops the repair). How the defect, and a repair that is blocked for
inputs that changed (`checks_modified_inputs`), are told after a comparison stands with the other
defects of a candidate ([graph-rewrite.md](graph-rewrite.md), "The candidate's source").

**The parallel mainline.** While its owner's parallel mode is on, a controller job's `advice.step`
takes some of these steps with several authors at once; a fixed job takes exactly the steps
above, and a controller job without the mode all of them but one: it too writes a first
implementation of several scopes by dependency layer (`job_tools.layering`: a layer of two or
more scopes is one split, which runs without the mode for this alone, at most 4 sessions at a
time, and what its candidate lacks is written again as below), with no round before those
calls. Where the advice would start the first implementation or verify
(`initial`, `verify`), a first implementation of several scopes (`scopes.partition`) is written
group by group, and not by dependency layer as without the mode (`advice._waves`), unless the
owner's `layers` keeps the layers (as a job whose saved mode has no such setting does): all
scopes in one group, or in two where two take at most 15% longer by the estimate of
`scopes.ways`, taken before its minutes are rounded (the first layers, then the others; of a
plan of two layers the layers themselves; every author is lent the original's source of what its scope
builds on, so none has to wait for another scope to be written). A group of two or more scopes
is one `run_parallel_agents` split
with an `implement` request for each scope no call wrote yet (more than 20 in calls of at most 20,
as even as they can be), and a group of one scope is `run_agent(role="implement", scope=...)`,
whose drafts the next step saves. The requests whose work a split's candidate lacks, those its
merge dropped (its `rerun`) and those whose drafts were not saved (`not_saved`), are written again
one by one, each with `run_agent` as it was requested and saved, before the next group; one whose
call or save is refused is written again, whichever author mode the advice then retries (a repair
request's is a repair). A controller's call with a request's role and its scope, else its
capabilities, writes that request again whatever instructions or issue ids it gives and in
whichever order it takes them (as the run page tells such a call, `run_flow.reruns`, decision 65),
and the mainline goes on with the ones left.
A scope holds at most 72,000 tokens of original source, and its brief names at most 200 knowledge
records for every 45,000 tokens of that source (a part of 45,000 counts as a whole);
`omitted_knowledge_ids` counts the rest.
A group of capabilities cut into parts (`part` k of `parts`) is written by one call for each part,
and each call is told which original files are its part: the index of the files it is lent names
them (`reference.json`: `part`), and its rule (`scope_brief.rule`) says to write what those files
implement and to leave the rest of the group to the calls for the other parts. That division is
the first draft's: a repair, an optimization or a review that names a part's scope is for the
scope's capabilities, in whichever file, so it reads the rule of any call for capabilities and
its index names no part. In a job whose plan says how it is cut, a part's scope may hold other
capabilities whole, a small scope that was joined to it (`scopes._join_small`): its first draft
is lent their files before the group's and its index names them with the part's; its brief
names the capabilities (`scope_brief.whole`), lists their knowledge records as the scope's own
whichever file they name, and says that what the rule says of parts is said of the capabilities
it does not list there. Every part gets its call, alone or in a split with
the other scopes of its group (without the mode: of its layer), and in a fixed job its session,
whatever the author of an earlier part
wrote: whether a part is written already cannot be read from the files with the certainty that
leaving out its call would need (a part that is left out with work in it is delivered with no
check failing), so nothing reads it. What is said instead is a fact. Where the workspace a part's
call starts in already holds files at the paths of the part's original files (the author of an
earlier part wrote there), its brief says how many (`scope_brief.present`, in a fixed job
`scope.json`: `files` of `of`, counted by `authoring.part_present`), and that its work for those
files is to check them against its part's original files and to write what is missing or wrong.
After the last group the advice verifies the candidate as before. What the
job wrote is read from its journal: a scope counts once a candidate holds it (the split's merge,
also one sealed before a worker that died could write the split's line, which the merge's record
names with its parts and the versions' records and workspaces tell the rest of; or a save of the
drafts its call left, which hold what every author call since the last save wrote, a refused
call's output excepted, also one sealed before a worker that died could write the save's line: the
candidate of an author's drafts that no line names, numbered after the candidates the lines before
the save name), so a controller's own implement calls for one scope,
alone or in a split, count too, and a refused call or save leaves its scope to be written again.
A split holds what its `base` held besides what it wrote: one built on another candidate than the
one the job held (its files go back to the drafts first, as a restore puts them) does not hold
what a later candidate added, whose scopes are then written again.
Any other author call that writes drafts (a workspace batch too; a reviewer's call, or a batch of
reviewers alone, writes nothing and changes nothing here), a restore, a merge or a selection ends the
groups and drops the reruns, and so does an author that failed (a `run_agent` call that ended `failed`, or a
split one of whose authors failed): what was saved is verified as it is, as the fixed pipeline's
scope-by-scope call ends at a failed session (the owner's decision 58). The groups also end where
no author call can start (attempts, time, tokens), and a request of a split is written again only
where its call can start: a repair request on a candidate whose performance comparison failed is a
performance repair, any other repair request a behavior repair, and once the owner's limit on
its kind is spent it is left and the candidate is
verified as it is (a step of the mainline is never one its tool refuses). Before any scope is written the whole
selection is one call, as without the mode, when the owner's attempt limit leaves fewer author
calls than the mainline's groups take (one a group, or one for every 20 scopes of a larger
group; without the mode, than the layers take). Where the advice decides a repair (`behavior_repair`,
`delivery_repair`) and every issue that fails on the current candidate lies in exactly one scope,
two to 20 scopes in all, the repair is one split with a `repair` request for each scope and its
issue ids, in the partition's order; failures in one scope, an issue of several scopes or of none
(a check of the whole selection, of a group cut into parts, an owner's check without capabilities)
or in more than 20 scopes take one repair call as before, and so does the repair right after a
group that saved nothing (`no_candidate`): another one like it would most likely make nothing
again, and with no refusal on record the pause after refusals in a row would never stop it (as the
groups end there). A performance repair is one repair call too, never a split: a failed benchmark
is no issue of a scope. The mainline never speculates: only a controller groups authors so. A
delegation takes these steps as any other (a group that ended `done` or `partial` is an outcome it
goes on from) and still stops before a repair, a repair split included, and before a repair or
optimization request written again, which reports its role's decision.

## The fixed strategy

`strategies/fixed.py` is plugin's pipeline order on the same tools, adopting the repair
policy's advice as plugin's pipeline did. `tests/test_fixed_parity.py` compares a fixed job's
invariants with a recorded golden (`tests/fixed_parity_golden.json`): its configuration, the
author's inputs, the public record and events, the run page, the job's files, the delivery copy
and the resources it uses, also after a stop and resume at each recorded point.

- The freeze in the shared layout's order (`freeze.SHARED_ORDER`).
- An author call is `run_agent(role, charge="after")`: the author works from the feedback the
  adopted decision installed, and the call is counted when it ends and sealed only with what
  follows, so a call interrupted before that runs again under its number and is counted once.
  Its drafts are saved by `save_candidate(reason, restore_drafts=true)`, or a restore is
  `restore_candidate(candidate_id=<advice.restore>, reason)`.
- Each new candidate is verified once, in plugin's order: `run_checks` with the delivery checks
  and `stop_at_first_failure=true` (`check_names: []` when none are configured), `compare_behavior`
  with the scheduled screen and again in full once a screen clears, `check_installation`.
  What ran is read from this session's journal, so a resumed job verifies
  again. A job with performance acceptance on whose project declares performance has one more
  step, `compare_performance`, after `check_installation` (`decide.verify_steps`; a job whose
  project declares none takes the steps of a job without the option); its record is
  folded into the comparison report the adopted decision reads, so
  the decision stays a function of that report. The count checks of such a job have no step of
  their own: both comparisons of `compare_behavior` run them (the screen those of the
  capabilities it screens), and `compare_performance` reads what they showed from the full one.
- `evaluate_acceptance(adopt=true)` (`job_tools.decide.adopt`) records plugin's decision for a
  candidate verified in this session, or for refused output: the accepted and best snapshots,
  the verified checkpoint with the author's next feedback, `repair.json`, the events and the stop.
  The advice then gives the next author call, restore, `deliver(reason, adopt=true)` (plugin's
  delivery, status from the repair policy's stop), or the stops plugin makes.
- `charge="after"` and `adopt=true` are refused (blocked) in a controller job;
  `restore_drafts`, `stop_at_first_failure` and `check_names: []` are available to every job.

**The shared layout** (`job_tools.layout(config)`: `shared` for a fixed job, `separate` for a
controller job, from the strategy the job was saved with; no key is written). `create_workspace`
makes the one worktree on the job's branch and plans on it; `prepare_environment` prepares it
once (target `original`, every recipe, also without recipes) and plans again;
`capture_baseline` captures the original baseline there before the seal (refused after): once,
and again after a design that committed files, which ends at its commit as in a controller job;
a comparison reads the sealed `baseline.json`; and after the first candidate the original is no
longer observable there. A performance comparison of such a job therefore takes the original
from the same repository: exports of the original's commit, lent that worktree's built native
binaries, where a controller job exports them from its original worktree.

**A fixed job's records** (`job_tools.pipeline(config)`) are plugin's: the delivery checks run by
plugin's kernel with its record (also as the job's copy), the screen and the report the decision
reads kept as compared, plugin's restore
wording, and each record's digest checked by the adoption. It keeps the ledger as an internal
detail (`artifacts/`, `candidates/`, the state head, the op lines' `candidate`, `artifacts` and
`binding`), but has no start lines, no strict journal, no owner requests or background
operations and no progress check (plugin's pipeline leaves progress for a later step to seal),
and its run page shows no ledger. It keeps `hold.json`, and a hold never stops it between an
author call and the save that seals it.

## Issue memory, diagnostics and history

- **Issue memory** (`controller_memory.py`): every delivery-check, verification and
  installation artifact is replayed into issues identified by a digest of the check
  declaration, with every observation; against the current candidate an issue is `unresolved`,
  `verified_resolved` or `awaiting_retest` (with `unstable` when both verdicts exist on the code
  of its latest observation), by the newest observation of the current code: in a controller job
  one made on another candidate with the same files, contract, revisions and check environment
  counts while `evidence_reuse` is on (`ledger.same_code`), as acceptance and the advice read
  evidence, also one made before the check first failed. Views: the `handoff` (at most 80 active and 20 resolved issues),
  `repair_history` (omitted, repeated and reopened issues) and each author call's
  `repair_context` (the targeted issues by `capabilities` or `issue_ids`, else those whose last
  observation did not pass, with related issues, repairs to preserve and the calls in between).
  A failed check's issue lists its errors from a closed vocabulary, never a message: the
  exception type, who raised it and the frame of the candidate's own code. Where the
  interpreter's own message is one of its fixed sentences about a value of the wrong kind, the
  error also says what was being done and to which built-in types (`operation`, `value`,
  `other_value`), in words of closed tables. An error a fixture
  raised before a test or after it (pytest's case report says "failed on setup with" or "failed
  on teardown with") is listed the same way and says which (`phase`: `setup` or `teardown`).
  For a delivery or
  installation check the errors are read from its output where it ran. The candidate's files are the
  ones listed before the checks ran (for an installation, the private copy as it was made, with
  each file's bytes): what a check makes, renames or stages is none of them. A frame of a file
  installed from the candidate (same bytes as the candidate's file) names that file. A missing
  module, import or module attribute is named only when the check's own program names it: the
  code after `-c` or on its stdin imports it or reads it from what it imports, or the command
  runs it with `-m` (that name, or a package above it; a script the command runs is not its
  program). The author's feedback carries the same under `installation_obligations`.
  It guides; it never decides acceptance.
- **Owner diagnostics** (`job-diagnose`): a source-free explanation of issues that failed in one
  evidence artifact, kept with the candidate and commit it explains; attached after the statuses
  are set, so it never resolves an issue. Which issues failed in the artifact is read under what
  it was observed under: the owner's configuration as the authorizations in force at its owner
  revision extend it, and the plan of its contract. So a check that an authorization added can
  be explained where it failed, also after a later contract selected other checks. One text of a
  comparison's report is not to be repeated in them, nor in an answer or anything else that the
  controller or an author reads: what the report says of the issue `check_report_not_trusted`. It
  says how a report that was rewritten is found, which is kept from the author whose code did so;
  the job tells that author which checks the defect is about, and no more. Nothing filters what
  an owner writes, so this is the owner's and its host's to keep.
- **Questions**: `record_unknown` and `request_clarification` (answered with `job-answer`) may
  cite evidence artifacts; the same question is asked once. `record_unknown` returns `recorded`
  with the question's status beside it (a `blocked` question is no refused call, so a batch goes
  on after it); an update (`unknown_id`) keeps the fields it does not pass, and null clears one.
  The status says what a question holds: `open` (the default) is a note; `blocked` says that the
  controller cannot settle the question in this job and that it concerns the behavior of selected
  capabilities, and a delivery made while it stays so has the gap `unresolved_unknowns`
  (`completed_with_gaps` at best); `resolved` and `dropped` settle it. The controller's guide asks
  for `blocked` only when both hold, and for a reviewer's finding that was neither repaired nor
  dismissed to be recorded so, with the review's artifact as evidence.
- **History queries**: `get_run_state`, `get_operation_status` (`not_found` for an unknown id;
  `running` or `interrupted` for an operation that has not ended), `get_operation_history`
  (pages bounded by `through`, a journal sequence number, because every query is itself
  journaled; the `status` filter takes every status above) and `get_feedback_history`. They are
  the owner's: a controller reads the same in its round's context, `history.jsonl` and
  `issues.jsonl`, and its handoff and `repair_history` name that file (`history_file`) where an
  author's name the tool (`history_tool`).

## Operation protocol

One operation changes a job at a time: every call but a query and `cancel_operation` holds the
job's operation lock while it runs, and the worker does not start a call that changes the job
while a background operation runs; queries and `cancel_operation` answer beside it.

- **Background calls** (controller jobs): `job-call --background`, `control JOB TOOL
  --background`, MCP `job_operation(action="call", background=true)` and a controller answer's
  `background: true` return `{"outcome": "running", "operation_id"}` once the operation's start
  line exists; the call runs in a thread of the worker and journals its op line when it ends. A
  background operation lives only as long as that process: one whose process died is
  `interrupted`, and a call by hand runs in the foreground (below). A worker ends a run, stops
  for a hold and takes a stop only after its background operations ended, serving the owner's
  requests while it waits; what one raised that would stop the job in the foreground is raised at
  the worker's next step, and a worker that stops for another reason stops them first (their
  lines say `stopped`).
- **`cancel_operation(operation_id)`** stops only the processes the operation started (those of
  its thread, and of helper threads while it is the only background operation) and answers
  `cancelled`, `cancelling` (its thread has not ended within 30 s), `ended`, `not_found`, or
  `blocked` for an operation that runs in the foreground (cancel the job instead). The cancelled
  call ends with status `cancelled` and the job returns to its last sealed checkpoint, as a
  resume does: what the call sealed stays (a cancelled `run_agent` keeps its attempt and drafts),
  its unsealed work is undone, and drafts stay where an author left them.
- **Owner calls on a running controller job** go through the worker's request queue: `job-call`
  (and `control`, MCP `call`) checks the tool and parameters, names the call (`owner-<16 hex>`
  without a request id, so it runs once whatever happens to the worker), writes
  `requests/<ticket>.call.json` and waits for the answer the worker writes after running it
  (`<ticket>.taken.json` while it runs, then `<ticket>.answer.json`). Queries and
  `cancel_operation` are served at once: between two steps, while a background operation runs
  and while a controller round asks its agent. A call that changes the job is served between two
  steps once no background operation runs, so the agent decides from the job as it was. A call
  the job refuses before it runs (an unknown tool, parameters its schema does not allow, a
  malformed request id, an id that names another call) is answered with its error and the job
  goes on. Whatever a call raises once it runs stops the job, as the controller's own call would
  (an integrity error, a stop, a bug): the answer says so and the owner's call raises
  `RuntimeError: The job's worker stopped on this call (<type>): <message>`. When the job stops
  before its worker answered, the call becomes a call by hand under the same request id; an
  owner who stops waiting withdraws a ticket no worker took. A ticket no worker takes within
  60 s (`job_runner.TAKE_WAIT`: the worker is in a long step, or gone) is withdrawn and the call
  refused (`RuntimeError: The job's worker did not take this call within 60 seconds, ...`):
  nothing ran; hold the job to call it by hand, or check it with `job-status`, which also
  settles the record of a Slurm worker that is gone (until then a Slurm lease is taken at its
  word). The ticket says when it expires and a worker never takes it later, so a ticket whose
  owner was killed while waiting does not run either.
- **Calls by hand** (`job-call`, `job-step`) run on a fork or on a held, paused or resumably
  failed job, never beside a worker: each (and `job-authorize`) takes the repository's execution
  lock and names itself in its holder record, after checking the job's record under the job's
  `control.lock`, which a resume, cancel or hold holds while it decides (a call by hand that comes
  then waits up to 2 s and is refused). They run in the foreground: a call by hand refuses
  `background`, and `job-step` runs a call its controller chose with `background: true` in the
  foreground, so the call ends, and releases the lock and the job, only once its tools have ended.
  They execute only the job's owner-authorized argv, and the checks they start (and a preparation)
  run in the environment a job worker gets (the system variables a worker inherits and
  `PYTHONNOUSERSITE=1`, `runtime_guard.inherited`): evidence a worker observed is current for a
  call by hand and the other way round, and only the call's own context gets that environment, so
  manual calls on different jobs may run at the same time. A controller job's query by hand
  leaves its public record alone; any other call shows the job running and leaves it as it was
  stopped (paused, or a job an error stopped keeps its status and error); a paused job keeps what
  it waits for (`waits_for`) through calls by hand and authorizations. An owner's cancel during a
  call by hand shows the job `cancelling` until that call ends: the call stops at its next event,
  `job-step` starts no further step, and the job is then `cancelled`, resumable as any cancelled
  job ("Manual tool calls ended; the owner cancelled the job meanwhile.").

## Lifecycle

**Paused jobs.** A controller job that waits for its owner is `paused`, never "failed,
resumable":

- `job-hold` (MCP `hold_execution_job`) and, in a job its owner attends (`owner_attends: true`),
  `request_clarification` with `wait` and `request_revision` with `wait` end the worker and leave
  `status: paused`, `phase: paused` and no `error`; so does a stop the controller's agent may
  override when it did not answer (`controller_unavailable`, see above).
- The status operation (`job-status`, MCP `execution_job_status`, the pages' `/api/jobs/<id>`)
  adds `pause: {"reason", "awaiting"}`, read from the job's records when the status is read:
  `awaiting_clarification` (the unanswered questions), `awaiting_authorization` (the revision
  request), else what the record waits for (`waits_for`: a budget, the compute node,
  `controller_unavailable`, ...), else `owner_hold`. A resume is offered once nothing is awaited;
  `cancel` always.
- A job runs on the nanolize code that created it (its configuration's `runtime`: version and
  content digest), and a resume by other code is refused. The owner's
  `nanolize job-resume --adopt-runtime` takes the job onto the code that resumes it where both run
  by the same operation contract: `runtime` then names that code and keeps the earlier ones with
  the time each was left (`runtime.history`), and the record gets one event (`runtime_adopted`)
  before the launch, and `runtime_adopted_not_started` after it where no worker could be started.
  The delivery's result lists the earlier codes (`result.runtime_history`: version, 12 hex digits
  of the digest, the time each was left, and `started: false` for a code the job was taken onto
  and never ran on), as do the report's data (`summary.runtime_history`; the report page has no
  line for it) and a trajectory (`settings.runtime_history`); a job that ran on one code has no
  such key. Only a job that has stopped is taken: while its worker runs it, or while the draft job
  of the pair it is the main job of is under way on its own code, the resume is refused before
  anything is touched (pending holds and the owner's stop stand), so hold the job and resume it
  once it, and its draft job, are paused (a job that is being cancelled ends cancelled, and is
  then resumed as any other). The status of a job that only such a resume continues offers no resume and
  says `adopt_runtime_available: true`. Another operation contract is refused with both digests
  named, and so is a job whose plan says that its scopes are cut by a rule the resuming code does
  not have (nothing of the job changes, and the owner's stop stands: the version that made the plan
  resumes it); a public
  review's visitor never adopts, and the MCP tool has no such parameter (it would
  change the operation contract).
  To a session of other code than the job runs on, the status says what the job is to it in
  `other_code`, whether the job runs or has stopped: `job` and `session` (version and 12 hex digits
  of the digest of each code); `since`, `by` (`owner`) and `before` where the job's owner took it
  onto that code (the last time it was taken; `left_this_code` says when it left the session's own
  code, where the history has that code); `read: true` and `resume: false`;
  `adopt_runtime_available` where that holds; and
  a `note` that says the same in a sentence, with what to do (follow the job to its end). A job of
  the session's own code has no such key. A refused resume of a job that was taken onto other code
  says that note and offers no new run. Such a session can still cancel the job: the cancel is the
  owner's and is recorded as that, the job's worker stops, and the code the job runs on resumes it.
  A session of code that has no such field reads `resume_available: false` and `actions` with the
  cancel alone for such a job, and nothing else: nothing reaches a host that already runs.
- A job that its owner has in hand says so by the code of an event, whatever its status is: the
  owner's hold begins with `owner_hold_requested`, the owner's calls by hand with `owner_by_hand`.
  The event with which a hold takes effect has `owner_hold_requested` again (the worker's pause,
  a fixed job's `failed` record, and the record that calls by hand leave), so a hold asked after
  a resume and before its worker's first event is still the latest of the coded events.
  A controller job that is held is `paused` (`pause.reason` `owner_hold`). A job of the fixed
  strategy that is held is `failed` with the `error` "Held by the owner between two steps; resume
  the job to continue." and `resume_available: true`, never `paused`. A call by hand whose process
  died leaves the job `running` until the next status read settles it `failed` ("Execution worker
  is no longer running."), resumable. A host goes by the codes: until an event of the phase
  `queued` or `resuming` follows them, the job is its owner's (the run skill, stages 03–06). A
  job with a `result` has ended whatever its events say (its owner may have delivered it by hand).
- `paused` is in `execution.TERMINAL` (no worker runs the job) but not in `execution.ENDED`: the
  review service keeps serving, the run page keeps polling and `run-watch` ends with "the job is
  paused and waits for its owner".
- A first implementation's author session for one scope that ends with exit status 0, changes no
  generated file and leaves none of the scope's files in the workspace is said on the record
  (event code `author_wrote_nothing`, with the scope and the attempt): the scope is unwritten.
  The call stays counted and completed, and the job goes on; a session whose commands could not
  start ends this way.
- `job-call` and `job-step` run on a paused job and leave it paused; a fork of a controller job
  is created paused. An unavailable author runner and repeated rejected output stay `failed`,
  resumable: they are errors, not waits. `nanolize stop` cancels running jobs (`cancelled`): one
  with a checkpoint can be resumed, one stopped before its first checkpoint cannot.

**Holds.** A controller job's hold is a request (`requests/hold.json`): the worker claims it
(`requests/held.json`) between two steps, waits for its background operations (serving the
owner's requests) and stops; the job is paused. That holds in the freeze too, before the first
checkpoint: a freeze step that is running (a baseline, the test design) ends
first, the job is paused between two of them (also between a design and the capture it owes), and
a resume goes on after the steps that ended
(a freeze step runs once for a job, whichever launch ran it). A fixed job's freeze is one step
and nothing of it is resumable: a fixed job still in its freeze holds once its contract is
sealed, which writes its first checkpoint and can be hours away, and only a cancel stops it
earlier. The hold's event says which case it is, and the
answer of `job-hold` and every status read while the hold waits carry
`hold: {"requested": true, "takes_effect": "first_checkpoint" | "current_step"}`. A resume removes both; a
hold no worker took yet is withdrawn by the resume, and a resume that finds the worker stopping
(its hold taken, or its record already settled) waits up to 30 s for it to exit, else asks to be
tried again. The worker that took a hold writes `paused` a moment later, and a job can pause or
end by itself just after a resume read its record. So a resume that read a job as not stopped
and then finds that no worker runs it reads the record again, once, and judges the job by that
record as if it had read it first: a job that ended is answered as any job that ended and
nothing is started; a job that waits for more run time or tokens is told what it lacks and keeps
waiting; a job paused in its freeze is resumed and no checkpoint is validated, since it has
none; any other stopped job has its checkpoint validated, and is refused where that is invalid.
A record that is still not settled at the second read asks for the resume to be made again, and
nothing is recorded on the job. A resume that meets a worker which has written `paused` and has
not exited yet, with no hold taken, answers with the job's status and starts nothing: it is made
again once the worker is gone. A fixed job keeps `hold.json`. The owner's hold or cancel
(`job-hold`, `job-cancel`,
their MCP tools, the owner's own page) is recorded (`owner-stop.json`): the browser that
submitted the job on a public review can still cancel it, but its resume is refused ("The owner
stopped this job; only the owner can resume it") until the owner's resume takes the stop back.
A job only that browser stopped resumes as before.

**Two jobs (a pair).** A submission is two jobs when its owner said `pair` on, and for no other
reason: an owner who said `pair` off, or nothing, gets one job, whatever the size of the
selection and wherever its checks run. (Earlier versions made two jobs by themselves for a
selection of 20,000 original tokens or more where a compute node could be used.) Two jobs need
a controller job and a second clone of the repository that is the reviewed original, and they
are refused, with the reason, where its installation checks or preparation recipes
declare GPUs that this machine has not: such a job asks its owner whether to run without them
before it prepares anything, and that answer, which chooses what the baseline and the tests are
made in, is not given while a draft job's authors write (a resume with `exclude_unrunnable` is
refused on a main job). Where the main job's checks run makes the pair one of two kinds. A
compute node that can be used (`check_executor.detect`): the pair described below. No scheduler
installed on the machine (`pair.local_possible`: none of the scheduler's commands is on the
`PATH` of the server process, and
the system is not Windows): the two jobs are made on that machine all the same, a **local
pair**, with no floor of cores or memory and no condition on what a session can see. A
scheduler that is installed and cannot be used stays a refusal, and so does an owner's
`check_executor` that keeps the checks on a machine which has one. A main job whose draft job
could not be made says so in an event (`pair_not_made`) and writes the first implementation
itself.

- A **local pair** says so in the first event of each job (`pair_started` with the codes
  `local_pair` and `processes_isolated` or `processes_by_instruction`, and what was looked for:
  none of `sbatch`, `squeue`, `scancel`, `sinfo` on the server's `PATH`) and in both pair records
  (`place: "here"`, `processes`, `warnings` for a machine under 8 cores or 32 GiB). Its main
  job's executor reads as `local`: its checks run on
  this machine from the start, beside the draft job's sessions and checks, it is bound to no
  node (`check_executor.bound` is false), and a resume with `checks_local` is refused because
  nothing is left to move. A check that declares GPUs on a machine without one refuses the
  submission where it is a check of a selected capability or one of the owner's own; the checks
  the selection retires are named in the job's configuration (`unselected_gpu_checks`) and stop
  nothing, in a single job either. How the sessions of the two jobs are kept from each other's
  processes is found by
  trying when the pair is made (`pair.processes`): `isolated`, every session in a process space
  of its own, where that is known of every runner command of the job (a Codex runner's own
  sandbox is tried inside the wrapper at the submission); `by_instruction` otherwise. In both,
  every session is told in its prompt to leave processes it did not start alone, and a session
  with the shell tool has the tool that stops its own background commands. A check, a benchmark
  run or a performance command of either job that ends as a process stopped by TERM or KILL
  does is started once more before it counts
  (`check_rerun_after_signal`; the job's `check-reruns.json`). The draft job's worker runs at
  lower processor priority and runs no check that declares GPUs, and a job of the pair runs two
  test designers for each core at once where its owner names no number. Nothing takes turns
  between the two jobs: what the main job's
  gates lose to time or to instability while the draft job works is listed at the import
  (`beside_draft_job`) and in the delivery
  (`result.pair.beside_draft`), with the kind of pair, the second runs (`second_runs`), what a
  reading of the sessions' commands found (`session_commands`, the event
  `session_commands_read`) and the warnings of the submission.

- The **main job** freezes the contract (baseline, test design, the second baseline, the seal),
  then takes the draft with `import_draft` and goes on as any job does after its first author
  call: comparison, installation check, repairs, delivery. Its checks run on a compute node and
  nowhere else, except in a local pair (above) (its executor reads as `slurm` whatever the owner's `auto`, with an allocation
  that waits 900 seconds for the next batch unless `keep_alive` says otherwise): which of its
  tests pass their gates must not depend on the load of the draft job's authors. A node that
  cannot be used pauses it (`check_executor_unavailable`), also in its freeze, with the freeze
  steps that ended kept; a resume with `checks_local` is refused.
- The **draft job** runs on the second clone, `<state root>/pair-clones/<name>/<the
  repository's folder name>` (a repository of its own: no hard link, alternate or remote; it
  holds its own execution lock, so the two jobs run at once). It has no leaf test policy: its
  freeze is the workspace, one baseline on this machine and the seal; checks that declare GPUs
  this machine has not are left out of that baseline, which is no evidence of anything, so it
  never asks its owner about them. It is made right before its own launch, after the main job's.
  Its mainline writes the
  first implementation scope by scope, saves it and calls `finish_draft`; the job's status is
  then `draft_ready` (in `execution.TERMINAL` and `ENDED`; nothing resumes it). It has no
  controller round, compares nothing and refuses `select_candidate` and `deliver`. One that
  cannot finish ends `failed` without a resume offer. **In parallel mode** the draft job does
  not end with its first implementation. While the main job has not sealed it compares what it
  wrote with its own baseline (the checks the original came with: no designed test, no
  knockout) and repairs what fails, as a single job would: it holds controller rounds, before
  each author call of the first implementation and at every step from its own first comparison
  on, so what is repaired and for how many rounds is its agent's decision (`finish_draft` is in
  that agent's tools table, `deliver` and `select_candidate` are not; the context's
  `draft_job.main_sealed` says whether the main job has sealed). The mainline calls
  `finish_draft` by itself, whatever batch the agent chose, as soon as the job holds a candidate
  and the main job has sealed, when the candidate passes the draft job's comparison, and when
  the advice stops (attempts, the limit on behavior repairs, time or tokens); a restore the
  advice decides comes first, so at the repair limit (`repair_limit_reached`) a draft job
  restores its best candidate and ends where a single job would restore it and deliver. The
  agent is asked before that restore while the main job has not sealed; once it has, the
  mainline takes the restore as it takes the end, whatever batch the agent chose, since the
  main job only waits for its import. A
  candidate that passed is not measured for performance, also where the owner turned
  performance acceptance on: a draft job has no performance contract, and the mainline ends
  the job instead of calling `compare_performance`. Its agent is told of none either: the
  round's context has no `job.performance`, so the prompt has no paragraph on performance, and
  the tools table leaves `compare_performance` out (by hand the tool answers `not_evaluated`,
  as it does wherever nothing can be measured). The
  groups of a first implementation that is not written yet are written before that, also after
  the main job's seal. When the main job seals right after one of the draft job's author calls
  ended, that call's drafts are saved first and the new candidate is handed over, not compared
  here. An author that failed does not end such a draft job: the comparison
  shows what is missing, and it is repaired here or in the main job. Nothing the draft job
  observed is evidence: the main job compares the imported candidate in full. An unusable
  baseline of its own never stops a draft job.
- **What crosses.** Nothing of the draft job reaches the main job before the main job's seal
  (`import_draft` is blocked until then), and afterwards only the generated files of the
  candidate the draft job sealed, each checked against that record (and the draft job against
  this job: the same owner, commit, manifest and selection, each naming the other), copied into
  the main job's own workspace, which holds its own contract, knowledge and verifier paths. The
  main job measures their overlap with the original itself and verifies them itself; no
  observation of the draft job is evidence. The import is one checkpoint: the candidate (or the
  refused attempt), the attempt charged for it and the import's record are sealed together, and
  a worker that dies before it leaves nothing on record. One that dies right after it leaves the
  outcome open, and `pair.import_state` reads it from what that save left: the candidate with
  the import's own attempt number, or that attempt's refusal. A draft whose files do not match
  what its job sealed, or change under the copy, is `unavailable` (`mismatch`), and nothing of it
  stays in the workspace. The ledger artifact `draft_import`,
  which the sealed import names, holds the draft job's id, its candidate, scopes and files,
  what its authors used and what they were lent (`job_tools.pair.ledger_record`).
- **What each job's sessions cannot read.** A job's private paths name its partner's state,
  the repository the partner runs on and the partner's temporary trees
  (`codex_boundary.private_paths`), and a Codex session is denied the temporary directories all
  sessions of the account share (below).
- **Before the main job's seal only its own steps change it.** A call by hand of any tool that
  changes the job is refused there (queries are answered): whoever runs the two jobs sees what
  the draft job wrote, and a design for chosen leaves or for none, a flagged check, a
  preparation of chosen recipes or one more capture chosen with that in view would let an
  author's result reach the tests or the baseline. After the seal a call by hand is what it is
  in any job. An owner's authorization needs the seal in any job, and a draft job takes none.
- **Control.** Both jobs are the same owner's. A cancel of the main job cancels the draft job
  and a hold holds both; such a stop is the main job's and records no owner's stop on the draft
  job, so whoever may resume the main job (a public review's visitor who stopped it, too)
  resumes the draft job with it. A resume of the main job, once nothing refuses it and while
  the import is still to come, resumes a draft job that stopped and withdraws a hold a running
  one has not taken (the main job's worker goes straight to the import); a draft job that
  cannot be resumed is named on the main job's record, and one whose worker is still stopping,
  or that is being cancelled, refuses the resume of the pair for a moment. A draft job that is
  paused for its scope baseline (`waits_for: scope_failures`, see *The scope baseline*) is not
  taken along either: it stays paused through a resume of the main job, which says so
  (`draft_not_resumed`), until it is resumed by its own id. A main job that ends
  without a delivery stops its draft job. A cancel or hold of the draft job by its own id is its
  owner's word on that job: a resume of the main job leaves it stopped and says so, and it
  reaches the main job as `import_draft`'s `unavailable`, which also ends a draft job that only
  waited. The import waits at most half of the run time the main job has left; the owner's hold
  is taken during the wait, and queries are answered.
- **By hand, and in a fork.** With no worker of the main job running (a call by hand, a step
  taken with `job-step`) the import is refused while the draft job has not ended: nobody is
  there to wait for it, and nothing is given up. A fork of the main job takes a draft that is
  ready and otherwise none (`unavailable`, `fork`); it never waits for the draft job or ends it,
  and its checks make their temporary trees in a directory of its own.
- **Limits.** The two jobs have the same time limit, counted for each from its own launches. A
  main job's token count (`max_total_tokens`) holds what its draft job reported, its authors and,
  in parallel mode where it holds rounds, its controller, imported or not; the import itself
  takes none. The draft job's author calls are no attempts of
  the main job; the import is one. Every other limit is counted in each job by itself: its
  behavior repairs against the same `max_behavior_repairs` (6 each by default: a draft job
  that repairs in parallel mode may spend the limit, and the main job still has it whole after
  the import, which charges one author attempt and no repair), and its controller's rounds,
  seconds and tokens (`max_rounds`, `total_seconds`, `total_tokens` of `controller_policy`).
  Only the owner's token total is counted for the run.
- **Pages.** The run page follows the main job and shows the draft job beside it
  ([run-page.md](run-page.md)): what it does, in a line under the run's own until the main job
  has taken its files; its steps under the first lap of the flow, one row and in parallel mode
  one more for each time it went back to repair; what it used (its controller rounds, author
  calls and tokens) in a row of the progress, whose tokens are the main job's count as the
  owner's limit takes it, the draft job's authors and controller included; and one row of the
  author stage,
  with a link to its public record (`/api/jobs/<id>`). The review service never takes a
  draft job for the job of a submission. Where the selection is in two scopes or more, the layers
  of the first implementation name the import as the call that wrote them: done once the draft
  is the job's candidate, a gap where integration refused it. After an import that found no
  draft the main job's own calls fill the layers.

**The verifier's temporary trees, and the temporary directory of sessions.** While a job runs,
the exports of the original with a leaf knocked out, the copies of a tree for checks that run at
once, a check's own temporary directory, its case and scenario reports, the Git stores of its
trees and the copies of the repository a replay of designed tests runs in
are made in `<temporary directory>/nanolize-verifier-<account number>/<job id>`
(`confinement.scratch`), which the job names among its private paths. Where that lies is settled
when the job is made (`scratch` in its configuration), so every launch and call by hand names the
same place; a fork has one of its own. The directory is removed, once empty, when a launch of
the job or a call by hand ends, and made again by the next. A directory of that name that is not
the account's own is never used; the system's temporary directory serves then, as it does
outside a job. On a compute node the directory is made on the node's own disk and stays there,
empty, after the job's batches.

A Codex session is denied the machine's and the account's temporary directories whole
(`codex_boundary.shared_temporary`): its own `TMPDIR` and its workspace are opened again below
them. Before, every Codex session read and wrote `/tmp`, so a file a test designer left there
could reach an author, and with two jobs at once an author's file a designer. (A session of the
Claude adapters always had a temporary directory of its own.) The rules of a session's profile
name only the outermost denied paths: a rule below another keeps the sandbox from starting. The
proof a job makes at its first step runs under everything a session is denied, and its command
also tries to read and to write in one of those temporary directories (reason `temporary` when
it can). A temporary directory that holds the account's home directory cannot be closed and
stays open; the job says so in an event (`temporary_directory_open`).

**The execution lock.** One job runs on a repository at a time. Whoever holds
`<repo>/.git/nanolize-execution.lock` writes `nanolize-execution-holder.json` beside it (job id,
job directory, `by` `worker` or `owner`, process identity); a record whose process is gone
counts as none. A worker that finds the lock held records one event naming the holder (again only
when the holder changes), and the wait is not charged to its time budget: its launch window moves
on and its watchdog starts once it holds the lock. The lock and the record do not change in one
step (a holder writes its record after it took the lock and removes it before it lets the lock
go), so a worker that looks in between finds the lock held and no record: it names a holder
without a record ("another job on this repository") only when its next look, one wait for the
lock later, finds none either. A call by hand refused because the lock is
held names the holder. While the owner's call by hand holds a job, a status read never takes it
for a dead worker, and a resume is refused until the call ended.

## The run page

The run page (`run-dashboard`) reads the job's own records. Its top is the run's flow
(`run_flow.py`, [run-page.md](run-page.md)): what the run is doing now and who is doing it, the
path it took through the stages, each actor's state, the budgets and every step, read from the
journal for a controller job and a fixed one alike. Below it, each stage has its detail panel.
For a controller job the panels also show the run ledger (`run_dashboard._ledger`).

- Stages 04 and 05 list the **candidates** instead of the attempt rounds once the job has one:
  how each was made (author and mode, restore of which candidate, merge of which parts,
  workspace), the newest comparison, delivery-check run and installation observed on it, whether
  that evidence shows its behavior accepted, and which one is current and selected, with the
  selection's reason.
- Stage 05 lists the **controller's rounds**: the answer, every call it chose with its receipt
  (`pending` until the call has a line), the advice it saw, whether the round's first call took
  it, and its tokens once any round was metered; the verify stage sums the rounds' tokens and the
  cached input among them.
- Stages 03 and 05 show the contract (and the requirements' contract when it differs), the
  owner revision and both environment revisions.
- Where the job is, the page lists the operations that started and have not ended (`running` or
  `interrupted`; background ones marked), the unanswered questions and the revision requests not
  yet authorized. A paused job's stage says what it waits for, and the page offers the controls
  its record lists.

## Owner interfaces

```bash
nanolize job-tools --job-dir JOB                 # tools and which ones the job's state allows now
nanolize job-state JOB                           # checkpoint, progress, operations, rounds, next step
nanolize job-state JOB --artifact verification-3 # one ledger artifact, with what it was observed on
nanolize job-fork JOB                            # private copy at the sealed checkpoint (own worktrees and branch)
nanolize job-call FORK compare_behavior --allow-execution [--params '{"check_names": ["check-1"]}'] [--request-id ID]
nanolize job-call JOB run_checks --background --allow-execution   # a running controller job: its worker runs the call
nanolize job-step FORK --count 3 --allow-execution   # the job's own strategy (a controller job asks its agent)
nanolize job-hold REVIEW JOB --state-root STATE  # a running job stops after its current step (a controller job is paused, also between two steps of its freeze; a fixed job still in its freeze holds once its contract is sealed)
nanolize job-answer JOB clarification-1 --answer "A present value is returned even when it is false."
nanolize job-diagnose JOB --evidence-id verification-3 --diagnostics diagnostics.json
nanolize job-authorize JOB --revision revision.json --request-id revision_request-9 --allow-execution
```

`diagnostics.json` holds `{"diagnostics": [{"issue_id", "summary", "module", "expected",
"actual", "cause"}]}` (`issue_id` and `summary` required). Owner writes (`job-answer`,
`job-diagnose`, `job-authorize`) take `--expected-revision`: when given it must be the job's
owner revision (`initial` before any authorization), so a decision made on a stale view is
refused.

A question a paused job waits for can also be answered where it is shown: on the run page, in the
box under the question. The page sends the answer to the job's review (`/api/jobs/<id>/answer`
with the question's `request_id` and the `answer`), which takes it from its owner alone and
records what `job-answer` records (`ExecutionController.answer`): nothing runs, and the job stays
paused until its owner resumes it. A revision request is authorized by `job-authorize` only.

A fork copies the job with its ledger (not its `requests/`, launches, controller rounds or
delivery copy record), gets its own worktrees at the sealed commits, starts from the progress its
checkpoint sealed and never publishes or writes a delivery copy; a fork of a running job is
refused when the job seals another checkpoint while it is copied. A fork's sessions and checks
are kept from what its job's are: the state it lies in and the state of the job it was forked
from. A fork made with `--output` elsewhere is also kept from the directory that holds it, as
every job that lies in no controller's state is (other forks may lie beside it): give such a
fork a directory of its own to lie in, never one that also holds what its sessions need (the
test environment, a home directory).

The controller branches' command names are aliases of the same functions: `control JOB`
(`job-state`), `control JOB TOOL --arguments params.json [--request-id ID] [--background]`
(`job-call`), `control-answer JOB --request-id ID --answer answer.json --expected-revision R`,
`control-diagnose JOB --evidence-id ID --diagnostics diagnostics.json --expected-revision R` and
`control-authorize JOB --revision revision.json --expected-revision R --allow-execution`. MCP has
no aliases: `job_state` reads a job (and one artifact), and `job_operation` takes the actions
`fork`, `call` (with `request_id` and `background`), `step`, `answer`, `diagnose` and `authorize`;
the controller branches' `controller_state` is `job_state`, and `controller_operation`,
`answer_controller_clarification`, `record_controller_diagnostics` and
`authorize_controller_revision` are `job_operation` with action `call`, `answer`, `diagnose` and
`authorize`. `hold_execution_job` holds a job.

## Kept differences from the controller branches

The controller strategy has the controller branches' behavior with these deliberate differences:
the controller runs as its own read-only runner with structured output and a round budget; when
it cannot answer, the job takes the advised step instead of failing; after a call of a batch that
changes the job failed or was refused, only the later calls that have a condition (`when`) are
judged and the others are skipped, a refused call that only reads or communicates ends nothing, and
an invalid call drops the calls after it; cancellation, budget exhaustion and integrity
errors are raised, never ordinary results; refused author output and saves are observations
(`rejected`), not failed operations; a reviewer's changes are discarded; a delivery with failures
is `delivered_with_failures`; every observation is kept and contradicting ones are unstable; the
controller sees check aliases, never names; an unavailable author runner stops the job
resumably; and
`--strategy fixed` keeps plugin's pipeline on the same tools.

## Known limitations

- An interrupted delivery that exported its local copy (`export.json`) and is resumed keeps that
  one export when a different candidate is delivered later without a reopen
  (`execution._export_delivery` exports once per job); only an authorization's reopen clears it.
- Recovery does not rewind `original-worktree`: a stray file a killed check left there makes
  every capture, comparison and preparation of the original fail closed until the owner removes
  it.
- `{baseline_path}` in owner checks of a controller job names `job_dir/baseline.json`, which a
  controller job does not have (its baselines are in `baselines/`). Appended checks of an
  authorization may use the job-private placeholders (`{plan_path}`, `{baseline_path}`,
  `{job_dir}`); the owner reviews the argv when authorizing. Where checks run in the sandbox
  (docs/graph-rewrite.md, "Where a check runs"), the job directory is out of a check's sight:
  a check that names one of these placeholders has to say `"sandbox": "none"` and then runs
  as the account.
- `contract_sha256` in comparison reports stays the first contract's after an authorization.
- After an authorization whose appended checks freeze a file that the job's candidate had
  changed or removed, nothing saves that candidate again by itself: its first comparison stops
  the mainline ("saw frozen inputs change", overridable), and the job's controller or owner
  restores the candidate (`restore_candidate`), which then holds the original's files.
- The directories a check freezes whole are read from the first seal's baseline. A file an
  author adds to a directory that only an authorization's check names is not left out at
  integration; the comparison then reports the changed input.
- A wait for an authorization ends only with one: the owner cannot decline a revision request,
  so a job that waits for one resumes only after an authorization (cancelling it does not end the
  wait).
- The run page shows the newest evidence observed on each candidate without judging it stale, so
  after an authorization a candidate still shows what was observed under the old contract.
- The advice replays every candidate's evidence on each call, and the advice and `run_agent`
  read the clock separately, so an author call advised a moment before the author time runs out
  can be blocked by the tool.
