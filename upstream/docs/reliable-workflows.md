# Evidence, execution and delivery in nanolize

The capability graph, feature selection and Submit remain the user entry point. This
workflow includes bounded evidence queries, portable original comparisons,
verification obligations, repair budgets and owned job recovery behind that entry
point. The usable core and its dependencies start selected. Editable Core features / All features
presets and individual choices determine scope. Every new run independently rewrites that selected functional contract.
The page has no code-size input. New runs aim to retain 50% of source/configuration tokens internally; CLI/API callers can override this advisory target. Necessary repairs may exceed it, and size alone never changes the selected scope.
See [graph rewrite](graph-rewrite.md) for the distinct authoring/verifier roles.

## Discover only what the next decision needs

```bash
nanolize discover-evidence /path/to/repo --entrypoint src/app.py \
  --capabilities capabilities.json --store-dir /path/to/private-evidence --json
nanolize evidence /path/to/repo --id RETURNED_EVIDENCE_ID \
  --store-dir /path/to/private-evidence --capability core --limit 25 --json
nanolize evidence /path/to/repo --id RETURNED_EVIDENCE_ID \
  --store-dir /path/to/private-evidence --check-id core-behavior --json
```

Discovery returns a summary, an evidence ID, an identity and `cache.reused`.
Focused pages preserve total counts, the next offset, unknown references and
source truncation. `--references references.json` accepts structured citations,
for example `[ {"kind":"symbol","path":"src/app.py","symbol":"predict",
"capabilities":["core"]} ]`. References must resolve inside the selected scope.
Legacy explanatory strings remain unknown references, not verified citations.

Static cache reuse checks repository contents (including new files, tests,
documentation and dependency inputs), scope, configuration, parser environment
and the current operation contract. Cache hits still hash the files; they avoid
repeating AST analysis and returning the entire discovery result. Incomplete
analysis never becomes complete by caching it. Execution results are not cached.
The original `nanolize discover` / `discover_capabilities` interfaces remain available.

## Deliver the same original comparisons to CI

Capture `scope-baseline` before editing as shown in the main README. Then export:

```bash
nanolize export-bundle /path/to/original-worktree \
  --baseline /path/to/scope-baseline.json \
  --output /path/to/verification-bundle.json --json
```

Save the returned `bundle_sha256` separately in trusted CI configuration. In a
fresh candidate checkout with its declared dependencies and inputs prepared:

```bash
nanolize verify-bundle /path/to/candidate \
  --bundle /path/to/verification-bundle.json \
  --expected-sha256 PINNED_BUNDLE_DIGEST \
  --python /path/to/target-env/bin/python \
  --output /path/to/new-verification.json --allow-execution --json
```

The module entry point `python -m nanolize.verification_bundle verify --help` exposes
the same CI operation. A zero exit requires the frozen checks and every retained capability's declared obligation to pass, plus a measured size result. For new advisory plans, a measured target miss does not fail verification. Older required-target plans retain their original budget gate. An output mismatch fails even when the check process exits zero.
A bundle holds digests of what the original printed, not the output itself. For a check whose
output on the original names the tree it runs in (`tree_dependent_output`, which only a job
that keeps the original in a worktree of its own finds), any difference on the stream that
names the tree is therefore unverified in `verify-bundle`, also a changed value beside the
path, which the job's own comparison holds against the candidate; its other stream, its exit
status and its cases compare as any check's.
Changing the bundle and recomputing its own hash does not satisfy the independently
pinned digest. Protect the CI pin with the same review policy as the original
contract; a digest is an integrity identity, not a signature or an execution grant.

Bundle v1 carries original metadata and result fingerprints, not a source copy or
an environment installer. Oracle/input paths and runtime roots must be portable
repository-relative paths; a single explicit Python executable can be rebound.
The checks a conversion took out of acceptance are held to the same rules: the
manifest keeps each with its owner's entry (`original_checks`), and a bundle
states that entry as it states a check of acceptance, with `{python}` for the
same one interpreter and portable runtime roots. Nothing runs such a check
where a bundle is verified, so none of its `env` values is asked for there
and none is committed: each is stated as the word `withheld`, and the export's
receipt lists the fields. Its interpreter counts as the one interpreter where
the entry names it by an absolute path; any other name of an interpreter
(`python`, `venv/bin/python`) is stated as `{python}` and is not counted.
The same holds for a command claim of the manifest (`performance_commands`:
the project's own benchmark command, which starts with the test environment's
interpreter): nothing runs it where a bundle is verified, so its interpreter
is stated as `{python}`, counted as the one interpreter where it is named by
an absolute path, and each of its `env` values is stated as `withheld`;
everything else of the claim is held to the rule below, so a directory of
this machine written into its command is rejected as in a check's.
The directories a manifest declares for its checks outside the repository
(`asset_directories`, `cache_directories`) are places of the machine the job
ran on: a bundle states neither list, the export's receipt names each entry
under `withheld`, and where a bundle is verified the checks run without them.
Other embedded local absolute paths or unsupported runtime bindings are rejected
with a reason that names the field. A device file every POSIX host has, by its
whole name (`/dev/null`, `/dev/zero`, `/dev/stdin`, `/dev/stdout`,
`/dev/stderr`), is no path of this host: a check that runs `pytest -c /dev/null`
exports as written, and anything else under `/dev` is rejected like any other
path. The name counts only where it ends as a word does (at the end, before
white space or a quote, at most a closing bracket and the `.`, `,`, `;` or `:`
of a sentence in between): `/dev/null:/home/alice/x` is a path and is rejected.
One kind of text is not a reason to export
nothing: a part of the leaf test policy that names this host. It is not
read where a bundle is verified, so it is stated as the word `withheld` and
the export's receipt lists the fields under `withheld`. A bundle carries the
signatures of the plan's production files only, which are the ones a
verification compares; a test file is frozen by its hash. The identifiers of
test cases are compared one by one where a bundle is verified, so they are
stated as the test runner wrote them, parameters included
(`test_value[/etc/app/.env]`). An identifier in which something shaped like a
path follows a space, a quote, `=` or `(` holds a value the product is given
as often as a location (`test_quoted[python_version == "C:\ x"]`), so it does
not stop the export: it is stated as a digest of the identifier behind the
test's name (`tests.test_markers::test_quoted[case-sha256:...]`). Where the
bundle is verified the same digest is made from that run's identifiers, so
each case is compared with itself and the report names it as that run does;
the frozen baseline of the exporting host keeps the runner's identifiers. A
bundle that states a case this way gives `nanolize-frozen-capability-v2` as its
`verifier_revision`: a nanolize that does not know these identifiers refuses
it as unsupported instead of counting the case as not executed. Every other
bundle is of the first revision and the same file as before. An
identifier that names the repository still stops the export, with
`case_status key` as the field, in whatever spelling it holds the root: as
the plan states it, resolved, or through a symbolic link to the checkout. One
whose parameter is another path of this host (a test parametrized by a
runtime directory) is stated, as written or by its digest; the test has
another identifier on another host and counts there as not executed, so keep
such tests out of a portable check. Explicit environment
values are committed by hash; provide matching values via the current environment
or `--environment environment.json`. Keep that file private. A relative entry of
`PATH` or `PYTHONPATH` (`src`) is read from the repository's root, where checks
run, so it is the same environment from any working directory and in any
checkout; an entry into a virtual environment inside the repository keeps that
environment's absolute identity, relative or not. A baseline captured by an
earlier version with a relative entry no longer compares equal: a job captures
it again where it can, and a fixed job frozen before the upgrade reports a
changed environment when it is resumed and is started anew.
A baseline, and a bundle with it, also records one digest for each of the ten
variables every check's environment is held to (`PATH`, `PYTHONPATH`,
`PYTHONHOME`, `PYTHONNOUSERSITE`, `PYTHONSAFEPATH`, `VIRTUAL_ENV`, the three
thread counts, `CUDA_VISIBLE_DEVICES`) that is set. A changed environment names
by them the checks and the variables that differ, never a value; a baseline
without the record names the checks and no variable, and says to capture it
again to have the variables named.
Nothing verifies these digests, so a published bundle shows which of the ten
are set, and a short value can be recovered from its digest by trying. What a
job froze is a changed environment from a shell, for a check that inherits
its environment whole, until the shell gives those variables the job worker's
values (the manual's section on verification gives the line, and says what
holds for a check with an `env_allowlist`).
Missing or incompatible runtime evidence remains unverified.
Bundles carry the frozen test-runner settings, including ignored local pytest
files present at capture, so a CI checkout without them reports
`test_runner_config_changed`. Bundles exported before those settings were
recorded recompute them from original content that matches its frozen hash, such
as the original commit in the CI clone; otherwise changed configuration files stay
`test_runner_config_unverified`.
Live runs report an unavailable portable export explicitly while continuing to
use their original local verification contract; no successful bundle receipt is
invented.

A bundle judges behavior only. The timed benchmarks of a job with performance
acceptance on, the performance contract and the performance records are not part
of it: a time measured on one machine has no meaning on another, so
`verify-bundle` says nothing about performance. The count files of such a job
are checks of its manifest, marked `count`, and the bundle carries them there:
`verify-bundle` runs them with the behavior checks and reports them apart, under
`count_checks` and not under `checks`. They do not decide the bundle's result,
and no performance criterion is judged from them. A nanolize that does not know
the `count` key refuses such a manifest instead of judging the check as a
behavior check.

Verification and run reports include `obligation_ledger`. Each selected capability
has `verified`, `failed`, `partial` or `unknown` evidence; removed capabilities are
`retired`. Empty evidence, missing cases and unresolved mixed checks are not passes.
Neither is a check whose case report says that no case was executed on the original
or on the candidate (every test skipped): its obligation is `unknown` with the reason
`no_case_executed`. A selected leaf that the baseline found without a valid test
(`leaf_coverage.missing`) because its checks passed with the leaf knocked out, or
only broke importing, keeps an open `coverage` obligation with the reason
`no_valid_leaf_test`: its capability is not `verified` by checks that were shown
not to test it. A leaf the owner exempted is not affected, and neither is one
whose knockouts were never assessed (nothing committed to export, the budget ran
out, a check too heavy to repeat): nothing was measured either way, the leaf
coverage warns of it, and the ledger is what its checks say. On the website, the
context of a capability that holds others sums up the checks of the capability and
of its descendants on each side, while its status stays the capability's own record.
The website shows these results independently of the source-budget outcome and
invalidates their display when the selected scope changes. The ledger describes
the supplied checks and observed cases, not all possible behavior.

## Diagnose the task and control repairs

`doctor` reads explicit prerequisites without importing target modules, installing
packages or submitting work. Requirements may contain `cpus`, `gpus`, `nodes`,
`files` and `executables`; shared dependencies can affect the whole baseline.

```bash
nanolize doctor /path/to/repo --capabilities capabilities.json \
  --requirements requirements.json --runner runner.json --json
# Limit optimization to one attempt (the default is two); functional repair keeps its own default limit.
# The two timeouts are an owner's own limits, shorter than any default: without them
# a live job gets 4 to 48 hours and one runner call 1 to 4, by the original's size.
nanolize review /path/to/repo --capabilities capabilities.json \
  --state-root /path/to/private-state --max-optimization-attempts 1 \
  --runner-timeout 1200 --job-timeout 7200 --allow-execution --json
```

`runner.json` is the existing fixed argv array; the default is the installed Codex
runner. Static readiness does not verify model login, queue permissions, future
compute-node devices or model behavior. No checks are inferred from a repository's
README. An incomplete or blocked diagnostic has a nonzero CLI exit.

Authorized live jobs default to `max_attempts=None`: completed original-versus-candidate behavior
failures trigger repair and reverification without a fixed attempt-count ceiling.
Every attempt uses the same frozen baseline, selected scope and checks, structured
failure feedback, and per-attempt source/patch identities. Checks that did not run
or did not complete reliably are unverified for repair decisions and do not trigger
code repair or count as passes. Original verifier and job statuses stay unchanged;
a timeout can still leave verification `regressed` and the job `failed`.
A live job's behavior repairs have a limit of their own, `--max-behavior-repairs N`
(default 6, 0–20; `off` for none; MCP `max_behavior_repairs`, `"off"` for none): the repair calls
for failed behavior checks and for the owner's delivery checks, a parallel group of authors
counting as one. At the limit a further such call is refused and repair stops
(`repair_limit_reached`).
An explicit `--max-attempts N` (1–20, including the initial implementation) caps
the total author invocations and also permits bounded repairs for runner or installation
failures. Author output the verifier refuses to integrate (no generated files, generated
files it does not accept, or commits, references or remotes in the authoring repository,
whose Git metadata nanolize discards) is a rejected attempt with feedback and an
`output_rejected` timeline event carrying only rejection codes. It counts toward an
explicit cap; at that limit the last verified candidate is delivered, or the job stops.
A job without a cap pauses after 3 rejected attempts in a row until the owner fixes the
runner and resumes; the count is kept with the job, so each resume allows one more
attempt before pausing again unless an attempt is accepted. The first save refused again on drafts no
author call of the job has touched since is not counted (a further one is, and so is every
refused restore or merge), and a runner the model service refused or failed
(authentication, an API error 401, 403, 429 or 5xx) pauses the job at once with what it said,
as an account limit does, instead of counting as rejected output. Behavior repair also stops when it stalls: the verifier counts each round's failing items (every failing pytest or unittest test of a retained check, limited to its declared test files when it declares them; a check whose run names no test counts as many items as its originally passing tests that no longer pass, at least one), and after 3 rounds in a row without fewer of them — a round that ran only the targeted screen can show a stall but never becomes the best, and a screen in which no check has fewer failing items than when it was last observed is a stalled round however few checks it ran, so narrowing the screen is no progress by itself — the candidate with the fewest is restored without an author call, fully verified again and delivered as `delivered_with_failures` (final, not resumable, source-branch publication blocked). The public job record keeps only counts. Report sites list each check by name with its regressed or failed status, as for any job; the failing test ids and one-line problems stay in the owner's private `unresolved-failures.json`, never in author feedback or report sites. An explicit cap, the limit on behavior repairs (after which the candidate with the fewest failures is restored and delivered the same way), the time budget and cancellation still win when they come first. Functional repair may add local code even above the token target. New advisory-target jobs stop size-only optimization once behavior is accepted. A measured target miss alone does not block delivery. Live jobs save a checked generated snapshot; the separate `--max-optimization-attempts` allowance (default 2, 0–20) still bounds optimizations. Repairs do not consume that allowance; an explicit total cap still applies to every author call. Regressing simplifications restore the saved generated snapshot and undergo full verification without another author call. Recovery snapshots and counters remain checkpoint-bound. Report actual behavior and size outcomes separately, including the measured miss; missing measurements remain gaps.
The job budget counts active run time: queueing while a worker exists, checks and runner calls count, while time spent cancelled, crashed or awaiting a resume does not. Each launch, including a resume, gets a window of the remaining budget. Unless the owner sets them (`--job-timeout`, `--runner-timeout`), a live job's budget and its limit per runner call follow the original's source and configuration tokens: 4 h and 1 h below 50,000 tokens, 12 h and 2 h below 200,000, 24 h and 3 h below 500,000, 48 h and 4 h above; the review page names the limits a job gets. The standalone verification and repair commands default to 7,200 and 3,600 seconds.
Cancellation, deadline expiry and frozen-input integrity checks still stop work.
Reaching a limit preserves the candidate, feedback and missing evidence; it does
not imply that every code defect can be fixed automatically. Token usage and
monetary cost are reported as unavailable when the runner supplies no measurement,
never as zero. Older saved reviews without an attempt setting retain their former
one-attempt budget rather than gaining new execution authorization.
With performance acceptance on (`review --performance on`, off by default) a live job
keeps a third counter. Performance repairs are repair calls on a behavior-accepted
candidate that a frozen benchmark shows slower than the owner's tolerance, at most
`max_repairs` of that setting (default 2, 0–10). The benchmarks are of two kinds:
workloads that `compare_performance` times once the behavior is accepted, and count
tests, which are count checks of the contract. Every full behavior comparison runs those
with the behavior checks (a targeted one those it names or screens) and reports them apart
(`count_checks`): one that fails there fails no comparison, and `compare_performance` reads
what they showed instead of running them (count files of a contract that an earlier version
froze are in no manifest, and it still runs those). A behavior repair whose comparison also showed count tests failing is
told them in the same call and stays a behavior repair. Performance repairs consume neither the behavior
repairs nor the `--max-optimization-attempts` allowance; an explicit total cap still
counts them. After a performance repair that breaks behavior, and after an optimization
on which a benchmark does worse than on the candidate before it (it fails where that one
did not, or a failing one is slower still by more than its allowed difference), the saved
accepted candidate is restored. When the repairs are spent and benchmarks still fail, the
job is not failed: its controller may still call for the optimizations the owner allowed, and
it is delivered with the gap `performance_not_preserved`, as `completed_with_gaps` where nothing else fails
(see "Performance benchmarks" in [graph-rewrite.md](graph-rewrite.md)). A delivery whose
comparison did not pass, and in which no criterion failed, has the gap
`performance_not_measured` where a claim of the project
should have been measured, and no gap where every claim is not applicable or cannot be
measured as the review said before Submit (`performance_not_preserved` in
[job-tools.md](job-tools.md) has the rule).
Baseline capture only freezes original evidence. Standalone verification and
report generation default to repair as described below; explicitly use
`--no-repair` for evidence-only operation.

Every new rewrite audits selected check coverage, mixed-check adaptations and
original output contracts before authoring. A job stops at freeze, before
authoring and without a resumable checkpoint, when a retained original check failed
or when every original output contract gave different results on its repeated baseline
runs, since no candidate could then be accepted. That is a fixed job. A controller job
does not stop there: it says when the capture ends that its baseline is no usable oracle
(the event `baseline_unusable`, with the kinds of problems), goes on, and can at most
deliver with gaps. For such a job an output contract whose output names the tree it runs
in counts with the unstable ones (`tree_dependent_output`: its candidates run in another
worktree, so only such a job asks): a candidate is then judged by exit status and cases,
may be accepted on them, and the delivery names the gap. For Python delivery, add
`--installation-checks install-checks.json` to run explicit build/install/business
checks in a fresh environment for every candidate. Failed
installation blocks publication and is a bounded repair condition when an explicit
attempt cap permits it. Its evidence is bound
to the candidate commit, attempt and owner recipe, including across resume.
See [the combined workflow](structure-index.md#combine-planning-with-behavior-and-installation-gates).

The integrated job also guards configuration/data resources against mutation by
checks. When using standalone `install-check` and `report`, include important
non-source resources in the original checks' `inputs`; their source/test/dependency
and commit bindings alone are not an inventory of every package resource.

## Standalone verification and report repair

`verify`, `scope-verify`, `verify-bundle` and `report` default to automatic repair.
Their MCP equivalents use `auto_repair=True`. The verification commands still
require `--allow-execution` for the explicitly authorized checks and repair
runner. Invoking `report` enables repair without an additional execution flag;
use `--no-repair` (`auto_repair=False` in MCP) to explicitly render saved evidence
without an agent. Baseline capture, static analysis and publication-status checks
do not start repairs.

The working repair contract is a frozen capability baseline with its reviewed
semantic rewrite plan and selected knowledge. Ordinary legacy verification or a
portable bundle may lack that context; they can still record check evidence, but
report repair as blocked with its missing prerequisites. A graph alone or an
arbitrary failing command does not supply an original behavioral contract. Do not
invent missing knowledge or recapture the candidate as the original baseline.

For a candidate already produced from that scoped contract:

```bash
nanolize scope-verify /path/to/candidate \
  --baseline /path/to/run/original-scope-baseline.json \
  --repair-state-root /path/to/private-repair-state \
  --output /path/to/run/verification-with-repair.json \
  --allow-execution --json
```

A completed original-pass/candidate-fail comparison or output mismatch starts the
fresh repair author in an empty workspace. The initial candidate is not copied
into that authoring workspace because its source provenance is not assumed.
The author uses selected semantic knowledge and bounded feedback, without
original implementation, tests or history; subsequent attempts reuse only code
generated in this repair session. The verifier uses
an isolated candidate branch/worktree, screens failed and dependency-related checks
first, then reruns **all retained checks** after the screen clears, including previous
passes. Omitted screen checks remain unrun rather than inherited passes. Output the
verifier cannot integrate (for example files in unmeasured directories or modules
shadowing what the checks import) is a rejected attempt: its drafts are set aside,
the next attempt receives the rejected paths, and it counts against `--max-attempts`;
without a cap, three rejections in a row stop the repair. Necessary
local code growth is allowed; standalone repair never forces compression before
fixing behavior and does not start an optimization phase. The caller's checkout and earlier failed
records remain untouched. Inspect the returned `repair` object: `candidate_path`,
`branch` and `verification_path` identify the resulting candidate and evidence;
`status`, `reason` and attempt records describe completion or a blocker. Use those
returned artifacts for subsequent delivery, not an older checkout's records.

If verification was already saved, report generation can drive the same loop:

```bash
nanolize report /path/to/candidate \
  --verification /path/to/run/saved-failing-verification.json \
  --repair-state-root /path/to/private-repair-state \
  --site /path/to/new-report-site \
  --output /path/to/run/report-after-repair.json --json
```

The candidate must still match that saved evidence. Stale source, revision,
checks or inputs are rejected. Report generation binds its result to the latest
verified repair candidate and preserves the input failure record. Installation
evidence must also match the candidate; after code changes rerun its explicit
recipe or record missing installation evidence rather than carrying over a pass.
The resulting HTML is a read-only report, not another execution surface.

Both entrypoints accept `--repair-runner runner.json` (one fixed JSON argv array),
`--repair-state-root`, `--max-attempts`, `--job-timeout` and `--runner-timeout`.
The default runner uses the owner's installed `codex exec` and existing login;
commands are not taken from repository prose. A `codex exec` in the
`workspace-write` or `read-only` sandbox mode is started as a job starts one:
it cannot read the repair's state, the caller's repository or the agents' saved
sessions (docs/graph-rewrite.md, "What a Codex session may read"). State must be outside the candidate
repository. There is no default attempt-count cap; the repair deadline is 7,200
seconds and each runner invocation is limited to 3,600 seconds. Standalone
`--max-attempts N` caps repair invocations, while a live review's cap includes its
initial implementation attempt. Limits and failures preserve honest diagnostics;
there is no guarantee that every defect will be fixed.

Missing resources, unavailable configuration, skipped checks and timeouts do not
trigger code repair or count as passes. A mix of failures and gaps repairs only
the failures, retaining gaps. Frozen tests, expected outputs, selected capabilities
and baseline remain fixed. Passing the declared checks never proves complete
functional equivalence.

To explicitly preserve a historical result without repair, add `--no-repair`:

```bash
nanolize report /path/to/unchanged-candidate \
  --verification /path/to/run/historical-verification.json --no-repair \
  --output /path/to/run/historical-report.json --json
```

## Cancel and resume the existing job

The live page exposes **Cancel run**, **Resume checkpoint** and **Retry cleanup**
when the corresponding action is available. The owner can also use:

```bash
nanolize job-status REVIEW_ID JOB_ID --state-root /path/to/private-state --json
nanolize job-cancel REVIEW_ID JOB_ID --state-root /path/to/private-state --allow-execution --json
nanolize job-resume REVIEW_ID JOB_ID --state-root /path/to/private-state --allow-execution --json
nanolize job-cleanup REVIEW_ID JOB_ID --state-root /path/to/private-state --allow-execution --json
```

These controls remain available from the CLI after the review HTTP service stops.
`review-stop` only closes admission to new submissions (on a service that already
stopped and recorded it, it reports `stopped` with `already_stopped` and exits 0). Job cancellation, process
exit and successful resource cleanup are distinct states; browser disconnection
does not cancel or restart a job. Local process identity includes the owner and
Linux `/proc` start time, preventing a stale PID lease from signalling another
process. Cleanup stops owned computation and preserves worktrees, branches,
baselines and logs for review.

Checkpoints after freezing, editing and verification bind source, inputs, baseline,
operation identity and owned resources. Candidate checks and verification must
leave tracked files and nonignored resources unchanged, including configuration
and model data; delivery pushes the exact verified commit. Resume validates the
checkpoint before it writes anything, cleans up an old owned execution, returns the
job's own worktree to the checkpoint's candidate commit (discarding files a killed
check or verification left there) and continues missing stages. It does not recapture
the baseline or accept a changed source tree as the candidate. Resuming consumes the
original job budget; it does not grant another unlimited time or attempt allowance. A
job that recorded no runtime cannot resume; resume checks the checkpoint read-only and the
worker recovers and validates it before continuing. A job whose outcome is final, or whose checkpoint, sealed evidence or tool
contract can no longer be validated, stops offering a resume, and its timeline records
the refusal. A job whose worker was stopped during its freeze, before its first checkpoint (its
machine restarted, its session or allocation ended, a kill), says so: its record's error and the
refusal of a resume read "Interrupted during the freeze … An interrupted freeze cannot be resumed
…; start a new job", and the record carries `interrupted: "freeze"`. Uncertain scheduler submission remains uncertain and is not blindly submitted
again; a resume that fails before submitting anything is not reported as uncertain. A job is bound to the nanolize code that created it: a session on another version neither offers nor performs its resume and names both digests. Failures a resume would repeat (a candidate check that changed committed files) end the job without a resume offer; untracked files a candidate check leaves are removed and noted privately. The review service stops itself once its jobs are final and need no cleanup.

## Local and Slurm execution

The agent runner and execution backend are separate. The local backend starts the
trusted worker on this Linux host. The Slurm backend runs that same worker under
`sbatch` / `srun`; it does not implement another verifier. Example owner config:

```json
{
  "kind": "slurm",
  "shared_root": "/shared",
  "partition": "cpu",
  "account": "my-project",
  "cpus": 4,
  "memory_mb": 8192,
  "gpus": 0,
  "time_minutes": 120,
  "nodes": 1,
  "python": "/shared/nanolize-env/bin/python"
}
```

A local worker is a process of the machine that started it, and its lease names that
machine (host name, boot id, PID namespace). A status read, a resume, an owner's call or a
reset made on another machine or in another container of the same shared state directory
cannot see that process, and does not take it for stopped: the worker's heartbeat decides (the
job's `budget.json`, rewritten every 5 seconds). While the heartbeat is younger than 30 seconds
the job is left as it is, and the status names the worker's host and the heartbeat's age
(`executor.worker`). Such a reader takes the worker for gone only after it has also watched the
heartbeat for 20 seconds without a change, and it leaves the job's deadline to the worker, whose
own clock the deadline is a time of: two machines' clocks that differ never end a running job. A
worker that ends by itself says so beside its lease (`exited.json`), so that reader knows at
once; only a worker that was killed is found by its silence, and that watch is made once
(`silent.json`). A cancel made there signals nothing: the worker stops itself at the job's
cancel request, also while it still waits for its repository, and the cleanup is confirmed once
the worker has said that it ended or its heartbeat has stopped. Where the worker runs is told to
the job's owner; a public review's visitors and the run page are not given the machines' names.
The run page says, in the stage the job is in, that the worker runs on another machine and how
old its heartbeat was when the status was read, and nothing else of it.
The boot id and the PID namespace decide whose process table a lease names; the host name alone
decides only on a system that tells neither.

Replace the example paths, account and partition with cluster-specific values.
Put the nanolize package/interpreter, execution state and target worktrees on shared
storage visible to the compute node. Pass the JSON through `doctor --backend` and
`review --backend`. Preserve the cluster's `SLURM_CONF` when required. Backend
readiness reports command availability and requested resource support before
submission; it cannot prove scheduler permission or future queue availability.

This backend is where the job's worker runs. Where the job's checks run is a
separate setting, `--check-executor` (described with the owner settings in
[graph-rewrite.md](graph-rewrite.md#what-a-repair-is-told)), and its default
needs no configuration: the checks, the behavior checks and the measurements of
performance acceptance alike, run on a compute node whenever the machine has a
usable scheduler, also when the worker itself runs locally, and the job's first
event says where they run. A batch of checks whose submission the scheduler did
not answer is looked for by its unique name before anything is decided, and its
request goes out again, as another batch, only after that name was cancelled:
three submissions in all. A job that then waits for its owner says what happened
(no answer, a refusal, the queue limit, a scheduler that stopped answering, an
allocation that ended, a node without a result). The batches that need a GPU
(checks that declare `gpus`, a performance measurement on a GPU) can have a
partition of their own (`gpu_partition`, `gpu_qos`), so that only they go where
GPUs are; checks are sent by need, so one that declares none never waits for
the GPUs of another. How a batch writes its request for GPUs and the fewest
it asks for are settings too (`gpu_request`, `gpu_minimum`), for a site that
refuses `--gpus=N` or gives a job whole nodes only: nothing guesses either.

The [scheduler end deadline](https://slurm.schedmd.com/sbatch.html#OPT_deadline)
equals the remaining nanolize budget at submission plus the requested allocation runtime,
guarding the latest start without shortening that allocation. Queue time after
submission counts against that budget, and a resume submits only what remains.
Scheduler deadlines, cancellation and owned process cleanup take effect through
scheduler and process lifecycle checks; a cancellation request or elapsed deadline
does not claim instantaneous resource release.

The initial Slurm adapter supports one node. Distributed checks need an explicitly
configured launcher; multi-node orchestration is not inferred. Queued, running,
exited and behavior-verified are different outcomes. Backend tests use a fake
scheduler command interface; they are not a claim that a real cluster job or GPU
test has run. Cluster-specific accounting and environment policies still need a
real acceptance job when the owner chooses to use that cluster. For example, on the
cluster where LongLive was rewritten ([longlive-nano](https://github.com/nanolize/longlive-nano)),
the GPU partition refused batches that requested no GPU, so every check batch had to
ask for one.

## Keep client and service contracts aligned

```bash
nanolize identity --json
nanolize identity --expected-digest PREVIOUS_OPERATION_DIGEST --json
nanolize workflow --json
```

The operation identity hashes actual advertised input/output schemas, effects,
descriptions and package version. An absent expected identity is `unknown`; a
mismatch is not `aligned`. Live pages carry their originating digest. Missing or
stale identities are rejected before creating a job, with a reload instruction.
New static exports and submissions use schema 3 with five fields:
`schema_version`, `manifest_sha256`, `retain_percent`, `locked`, and `excluded`.
There is no mode field. Old schema-1/2 submissions require a fresh review; they
are not silently reinterpreted. Historical frozen evidence retains its original
planning semantics. A protected portal carries the operation identity
separately; it must never silently attach the latest
health endpoint's digest to an old selection.

The operation registry describes filesystem, command, job and publication effects.
These annotations do not authorize execution or create isolation. Existing task
authorization remains the basis for `allow_execution`; a new identity is not a
reason to add another approval conversation.

## Accept the actual installation artifacts

```bash
python scripts/sync_workflow_docs.py --check
python scripts/build_distribution.py --output-dir /path/to/new-release-artifacts
```

This builds one Python wheel and one separate plugin ZIP, then installs that wheel
in a fresh environment outside the source checkout. Acceptance checks the fixed
32-tool specification, real stdio MCP through both plugin configurations, CLI
identity, focused evidence, and portable verification including a deliberately
wrong output with exit zero. The receipt records hashes of the accepted artifacts.
CI uploads those original artifacts; it does not rebuild after acceptance or
publish to a package index. The wheel includes Python and browser/workflow assets;
the ZIP contains plugin manifests, skills, their launcher and referenced public
documentation and examples.

Workflow tables in the English README, Chinese README and skill are generated
from `src/nanolize/assets/workflow.json`. Run `scripts/sync_workflow_docs.py` after editing
that definition, and use `--check` to detect stale copies.

[`docs/prompts.md`](prompts.md) shows what each agent reads, made by the code that makes it for
a job. Run `scripts/prompt_catalog.py format` and `scripts/sync_prompt_docs.py` after editing the
prompt catalog (`src/nanolize/prompts/prompts.json`), and the second also after changing a tool
description, a text in the code that an agent is given or the code that builds a prompt;
`--check` fails when a text an agent reads changed and the page was not written again.

For core selection, `required` means a permanent foundation, never a temporary full-scope request. Review composite entrypoints by user workflow (for example, inference versus training CLI), preserving real dependencies without forcing unrelated commands to remain. `--scope all` explicitly retains the full feature set; changing the code target never changes scope. Only retained behavior is accepted and repaired.
