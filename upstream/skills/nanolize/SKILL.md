---
name: nanolize
description: Short entry point. `$nanolize <folder> [model=NAME] [effort=LEVEL] [agent=codex|claude|agy|pi] [unattended=on|off] [performance=on|off] [parallel=on|off] [pair=on|off] [account=NAME] [partition=NAME] [qos=NAME] [gpu_partition=NAME] [gpu_qos=NAME] [public=on|off] [scope=core|all] [index=on|off|require] [carry=auto|PATHS] [untested=keep|rewrite|drop] [--cn]` starts the full nanolize run on that folder immediately, with defaults for everything else, and opens the live six-stage progress page (in Chinese with `--cn`). In Claude Code, `agy` (`/nanolize`) or Pi, invoke this skill of the nanolize package/plugin with the same arguments. `$nanolize stop [--all]` stops what earlier runs left running.
---

# `$nanolize <folder>`: start a run with defaults

The user typed `$nanolize` (or `/nanolize` in `agy`, `/nanolize:nanolize` in Claude Code,
`/skill:nanolize` in Pi)
followed by a folder, optional `key=value` options and optionally the `--cn` flag.
Start immediately; do not ask for information this page defines.

## `$nanolize stop [--all]`

When the first word is `stop`, start no run: call `stop_nanolize_processes` with
`include_current=true` only for `--all`. It cancels running jobs, of every run on
the machine and not this conversation's alone (`resume_execution_job` resumes a
cancelled job only if it reached its first checkpoint; one stopped in its freeze says
`interrupted: "freeze"`, as `cancelled` or as `failed`, and nothing resumes it), ends an
installation of a test environment that still runs, and stops run pages, review
services and MCP servers of older code; with `--all` also other conversations'
current-version servers. Report what it cancelled, stopped or could not stop, and
which of the cancelled jobs can be resumed.

## Prerequisite: the nanolize MCP tools

These steps call the nanolize MCP tools (`start_run_dashboard`, `propose_test_environment`,
`start_execution_review`, ...). Some clients list only the server namespace, for example
`mcp__nanolize` (Claude Code: `mcp__plugin_nanolize_nanolize__<tool>`; `agy`: `nanolize_nanolize`),
and load its tools on demand; load them before deciding they are
missing. Stop only when no nanolize MCP server is available at all, and tell the user to
check `/mcp`, the plugin list of their agent (`codex plugin list`; in Claude Code
`claude plugin list` and `claude mcp list`, where the server is `plugin:nanolize:nanolize`;
`agy plugin list`),
and that `nanolize` is on the `PATH` the agent starts with.
Do not substitute the `nanolize`
CLI from a sandboxed shell: the run page, review service and runner need loopback
sockets and network access that the sandbox blocks.

## Read the arguments

- **folder** (required): resolve it against the conversation's current working
  directory. It must be a Git checkout with its source committed, and its tests where it
  has any, and no uncommitted changes. If it is missing, not a Git repository, or dirty,
  stop and tell the user why; never stash, reset, commit or clean it yourself. A folder
  without tests is none of these and no reason to stop or to ask, with `unattended=on` or
  without: the job designs its tests where a test runner for them is installed or, for C,
  C++, Rust and Go source, where it has a build shell, and you
  write none ([nanolize-run](../nanolize-run/SKILL.md), **A repository without tests**,
  says which runner, and which step tells when the manifest names a build shell). (A run writes
  nothing into the folder and commits nothing on the user's branch: what has to be
  committed before a job goes to a branch of nanolize's own, **What the invocation
  authorizes**.)
- `agent=codex|claude|agy|pi` (default: the kind of agent you are): which agent the job's runners
  are — the author, the controller and the designers of leaf tests. Started from Codex the
  default is `codex`; started from Claude Code it is `claude`; started from Antigravity CLI
  it is `agy`; started from Pi it is `pi`. `codex` uses nanolize's built-in commands; `claude`,
  `agy` and `pi` use the adapters that ship in `nanolize.runners` (**With `agent=claude`**,
  **With `agent=agy`** and **With `agent=pi`** below). A job's runners are all of one kind. With `codex`
  there is no settings file and no list of paths to hide: a Codex session runs under a
  profile that keeps the job's state, the original checkout, the account's logins and
  the agents' saved sessions from it, and reads everything else on the machine. So
  where the machine holds other copies of the project or earlier rewrites of it (other
  working roots under `nanolize-runs/`, an installed copy in an environment, an
  archive), say so before the review: the job's sessions can read them, and only the
  user can put them out of reach (move them, take the read permission away, run under
  another account). Unattended, say it in your first summary and in `issues.md`, go
  on, and say in the final summary that those copies were readable.
- `model=NAME`: the job's runners use this model. When absent, Codex runners use the owner's
  configured Codex default, Claude Code runners use `claude-fable-5-2`, Antigravity CLI
  runners use `gemini-4-neon` (the adapters' own defaults), and Pi runners use the owner's
  configured Pi default (in Pi, `provider/id` selects both provider and model). (For the roles
  beside the author, nanolize reads the model and the reasoning level from the owner's Codex
  configuration and passes them itself; nothing else of that configuration reaches those
  sessions.)
- `effort=low|medium|high|xhigh|max` (default `high`; `xhigh` for `agent=agy`; `agent=claude`,
  `agent=agy` or `agent=pi` only; `agent=pi` also takes `off|minimal`): how hard every session of the
  job's runners reasons. The Claude Code and Antigravity CLI adapters pass it as `--effort` (for
  `agent=agy`, omit it if `model` ends with an effort suffix like `gemini-4-neon-xhigh`); the Pi
  adapters pass it as `--thinking`. If it comes with `agent=codex`, stop and say that Codex runners
  keep the reasoning setting of the owner's Codex configuration.
- `unattended=on|off` (default `off`): with `on` nobody will press Submit or answer while
  the run goes. You start the review with `unattended=True`, submit the selection the
  options name yourself with the `submit_code` of its receipt, and follow **When the run is
  unattended** in [nanolize-run](../nanolize-run/SKILL.md). With `off` you pass neither:
  the review's code then reaches no tool, and only the user's Submit starts the job.
- `performance=on|off` (default `off`): performance acceptance. With `on` the job holds the
  rewrite to what the project itself declares about its performance, and to nothing else.
  Before the review starts you find where the project states or measures its performance
  (`discover_performance_claims`), write the list of its claims, each with its source, and
  pass it with the option ([nanolize-run](../nanolize-run/SKILL.md), stage 01, step 10).
  The job's test designers write benchmarks for those claims while the contract is frozen
  (one more designer session for each selected leaf a claim names that has its valid tests),
  each in the language of its leaf's own source; a claim that names the project's own
  benchmark command (a command claim of the manifest) is measured by that command.
  The review's answer says before Submit how each claim will be measured, or why not.
  Every candidate whose behavior is accepted is measured against the original, a
  slower one gets at most two performance repairs, and what stays slower (or fails a
  benchmark's run or build) is delivered with the gap `performance_not_preserved`, never as
  a failed job. Where the comparison did
  not pass, no criterion failed and a claim should have been measured, the gap is
  `performance_not_measured`; claims that are not applicable in this edition, or that
  the job has no way to measure as the answer said, leave no gap. A project that declares
  nothing about its performance is held to nothing, and the result says so. The benchmark
  runs execute files the designers wrote, which the invocation authorizes as it does their
  tests. It needs the leaf test design, which is on by default. With `off` nothing of it is
  done or reported.
- `parallel=on|off` (default `off`): the job's parallel mode. With `on` its controller may run
  up to eight authors at once, so more of the job's agent sessions run side by side, and the
  job checks more of its knockouts and runs more of its checks at a time. A test design runs
  one session for each of its leaves with the mode or without. Several authors also write at
  once without the mode: a first implementation of more than one scope (a scope holds at
  most 72,000 tokens of original source) is written layer by layer, the scopes of one
  dependency layer at once, at most four author sessions at a time with `off`. That number
  is not `max_parallel_agents` of `controller_policy`, which bounds only a batch of author
  calls that the controller starts itself, and no setting of that policy lowers it. With
  `on` those scopes are written in one group, or in two where that takes little longer,
  whatever they build on; the controller is asked before each of those calls, and it may
  repair in groups of authors and try versions side by side. The option switches the mode
  on with its defaults; its other settings are the owner's, in `controller_policy`
  (`max_agents`, `speculation`, `widen`, and `layers`, with which those scopes are written
  layer by layer as without the mode).
- `pair=on|off` (default `off`): whether the run is two jobs, a main job that freezes the
  contract and verifies, and a draft job that writes the first implementation meanwhile.
  Without the option, as with `off`, the run is one job: on a cluster too, whatever the
  size of the selection. With `on` it is two, and where they run follows from the machine.
  A scheduler that can be used: the main job's checks run on a compute node, away from
  the draft job's authors. No scheduler installed (none of `sbatch`, `squeue`, `scancel`,
  `sinfo`): both jobs run on this machine, always (a local pair). What counts is the
  `PATH` of the nanolize server: on a cluster whose server does not find those commands,
  `pair=on` is two jobs on the login machine. Nothing is refused
  there for what sessions can see or for the size of the machine: the job keeps the
  sessions of the two jobs from each other's processes (a process space of its own for
  each session where that is known to work for every runner of the job, an instruction
  in every session's prompt otherwise) and says which of the two in its first event
  (`processes_isolated` or `processes_by_instruction`). What is still refused:
  a scheduler that is installed and cannot be used, also where your `check_executor`
  keeps the checks on a machine that has one; Windows; checks of selected capabilities,
  or of the owner's own, that declare GPUs on a machine without one; and a second clone
  of the repository that cannot be made or is not the original. For the checks that
  declare GPUs, settle their capabilities as `untested=` says and submit the pair again.
  For the others an attended run asks whether the run should be one job, and an
  unattended one becomes one job and says why (stage 02 and **When the run is
  unattended** in [nanolize-run](../nanolize-run/SKILL.md)).
- `account=NAME`, `partition=NAME`, `qos=NAME`: the scheduler account, partition and QOS the
  job's checks are submitted with, on a machine that has a scheduler. What the user gives
  is used as it is, and each one they leave out you find yourself (step 9 of stage 01 in
  [nanolize-run](../nanolize-run/SKILL.md)). On a machine without a scheduler they change
  nothing: say so and go on.
- `gpu_partition=NAME`, `gpu_qos=NAME`: the partition and the QOS of the batches that need
  GPUs (checks that declare `gpus`, a designed test that asks for one, a measurement on a
  GPU). They become `"gpu_partition"` and `"gpu_qos"` of the `check_executor`, used as
  given, whatever their names say they are for; without them you find both in step 9
  where the run has something that needs a GPU.
- `public=on|off` (default `off`): a public selection link needs `cloudflared` or a
  configured `public_origin`; `off` keeps it on `127.0.0.1`.
- `scope=core|all` (default `core`): the selection page's starting preset. The user can
  still change it before submitting; with `unattended=on` it is the selection you submit.
- `index=on|off|require` (default `on`): the structure index. With `on`, stage 01 builds
  an index of the folder's code (one tool call: nanolize downloads the pinned codegraph
  into its own tools directory when it is not there yet and runs it itself on a copy of
  the repository) and binds the capability manifest to it before planning. When no index
  can be built (no network for the download, no package for this machine, no local disk)
  or the manifest cannot be bound, the run goes on without one and says so. `require`
  stops stage 01 there instead. `off` builds no index, binds nothing and installs
  nothing: the mapping comes from static evidence alone. One reason is not gone on
  from, with `on` as with `require`: a file in the folder that is no test, is in no
  commit and that no rule ignores (`source_untracked`) has to be cleared first,
  because no job starts beside it (steps 2 and 5 of stage 01 in
  [nanolize-run](../nanolize-run/SKILL.md)). With `off` nothing reports such a file:
  a job beside it stops when its workspace is made. Nor is a folder gone on from for
  which a review is refused too, which the answer's `next_step` says: one of which
  nanolize cannot take every file as it is (`source_incomplete`: a link that leaves the
  repository, more files than a snapshot holds), one in which a submodule among the files
  that are no tests is checked out (one that is not fetched is no reason), one without a
  commit.
- `carry=auto`, paths, or both (default: nothing is kept by this option): files that stay in the
  delivery as the original's, byte for byte, written by no author and outside the job's
  size ratio. Without the option no code is kept by a list or by a rule; files that are
  pure data tables are carried as before, which is no part of this option (the
  conversion's `carry=false` turns that off, and nothing asks you to). Paths are files or folders of the repository, written from its top and
  separated by commas (`carry=awq/kernels/csrc`, `carry=pkg/fast_path.py`,
  `carry=auto,pkg/tables`); a folder is every file below it that is no test. `auto` is
  the rule that keeps device kernel code and nothing else: a compiled extension whose
  device source (`.cu`, `.cuh`, `.metal`, `.cl`, `.ocl`) is at least a quarter of it, as
  a whole; the device files alone of an extension below a quarter; Python files that are
  half or more kernel code for a device; never a test file. You give the list to the
  conversion of stage 01: `propose_contract(..., carry=["auto", "<path>", ...],
  inputs=[<the paths the preparation recipes declare as their "inputs">])` (step 4 in
  [nanolize-run](../nanolize-run/SKILL.md); `inputs` is given without the option too).
  Its report says what is kept and why
  (`carried`: the files, their tokens, their share of the source, by reason) and, with
  the option or without it, what could be kept (`carry_candidates`: what `carry=auto`
  would keep, and the other compiled code, each with the exact text to type after
  `carry=`). The candidates are also in the review's receipt and on the review page,
  before anybody submits. Say both in the stage summary, and in an unattended run also
  in `issues.md` and in the final summary. A kept file goes with its capability: where
  the selection leaves the capability out, its kept files are not in the edition. A path that matches nothing is refused by the tool: show the
  user the refusal and work around nothing (no other spelling, no run without the
  path); an unattended run ends at stage 01 with the refusal as the reason. A path under
  `carry=` is never dropped and never rewritten, whatever `untested=` says.
- `untested=keep|rewrite|drop` (default `keep`): what becomes of a selected capability
  that cannot be verified on this machine. `keep`: it stays as the original's code,
  outside the job's size ratio. `rewrite`: an author rewrites it with no test that would
  notice a mistake. `drop`: it is not in this edition. You write the value into the
  manifest as `"untested_capabilities"` (stage 01, step 11 in
  [nanolize-run](../nanolize-run/SKILL.md)). The causes are of three groups, which every
  summary keeps apart. `environment` (a module that does not import after your repairs;
  cases that are skipped for a package that could not be installed, or for a cause
  that cannot be read; a check that fails,
  or runs no case, on the original; a GPU batch that only did not start in time): the
  capability is always kept
  as the original's, with the advice to repair the test environment and run again; only
  `rewrite` overrides that. `hardware` (a GPU that no node or this machine gives, every
  case skipped here for want of a device, checks that ask for more GPUs than a node
  has) and `no_valid_test`
  (compiled code that no knockout reaches, tests that do not notice a broken capability,
  none that could be designed) follow the option. Before the review you apply it to what
  the trial shows, and to nothing the trial does not know. What only the job's freeze
  finds, the job settles by itself before it seals, and you neither cancel nor submit
  again for it. Never dropped: a required
  capability, a path the user's `carry=` names, and what code that stays, or a check of
  a capability that stays, needs. The result names first what is not in this
  edition and what was kept as the original's, by group.
- `--cn` (default off): open the run page in Chinese. Pass `language="zh-CN"` to
  `start_run_dashboard` and write your progress summaries, step labels and metric rows
  in Chinese. Without it the page is English (`language="en"`). The embedded selection
  page and the job's own event messages stay in English.

Unknown options: stop and list the supported ones.

**What the default `keep` means for a user who types nothing.** A selected capability
that cannot be verified on this machine stays in the edition as the original's code:
no author writes it, and it is in no size figure of the job (where something is kept,
the result's `repository_size` is the whole repository's figure). The result names it
(`untested_capabilities.carried`, `carried_files`), and that is no gap of the delivery.
Kept code is verified by nothing here, and of what it uses of the rewritten code only
the names it imports at the top of a module are looked for.
`untested=rewrite` has it rewritten with no test that would notice a mistake;
`untested=drop` leaves it out of this edition, with the exceptions listed above.

**One consequence of `untested=drop`, to tell the user.** What stays "needs" a
capability by a declared dependency, by an import the plan's table shows, or by a check
of what stays. A capability that kept code reaches only by a name built at run time (a
dispatcher that picks a backend by a string, a registry) is not seen as needed. Under
`untested=drop` it is left out when nothing here can verify it, also where it is the
backend for the hardware the user has, and no check notices: that is why it had no
valid test. `carry=<path>`, `carry=auto` or `untested=keep` keep it. Say so once, with
the names of what was left out (step 11 of stage 01 in
[nanolize-run](../nanolize-run/SKILL.md) says when).

## With `agent=agy`

Headless `agy` sessions started by `nanolize.runners.agy_*`, using the same settings
schema, isolation (`hide`, `expose`, `bwrap`), non-Python `path`/`prompt_prefix` rules,
and `-P` requirement as **With `agent=claude`** below (isolated `HOME`, stripped token copy,
locked-down `nanolize-runner` agent; in Antigravity CLI only the first 24 KB of a skill is
auto-loaded, so read the rest of this `SKILL.md` and [nanolize-run](../nanolize-run/SKILL.md)
in chunks before starting):

1. Write S=`<working root>/agy-runners.json` at the end of stage 01:

   ```json
   {"model": "NAME", "effort": "LEVEL",
    "hide": ["<folder>", "<working root>", "<working root>/state/code-index",
             "~/.cache/nanolize"],
    "expose": ["<working root>/test-env"],
    "record_dir": "<working root>/model-calls",
    "author": {"base_python": "<working root>/test-env/bin/python",
               "dependencies": "<the site-packages directory of test-env>",
               "forbidden_in_dependencies": ["<the target's modules>"]},
    "role": {"path": ["<working root>/test-env/bin"]}}
   ```

   Defaults: `model`=`gemini-4-neon`, `effort`=`xhigh` (omit `effort` if `model` ends in
   `-low|-medium|-high|-xhigh|-max`); keep `"sandbox": "bwrap"` on unless `bwrap` is absent
   and the user permits `"sandbox": "none"`. If P's venv/environment lies under a hidden
   path or `/tmp`, add it to `expose` too (for `P -P -m nanolize count-tokens .`).
2. Call `try_runners(..., allow_execution=True)` (step 8 of stage 01 in nanolize-run) with
   the exact `runner_argv`, `controller_policy`, and `check_validation` of step 3.
3. With P (`runtime.nanolize_python` from `task_doctor`), pass to `start_execution_review`:
   `runner_argv=[P, "-P", "-m", "nanolize.runners.agy_author", "--settings", S]`,
   `controller_policy={"runner_argv": [P, "-P", "-m", "nanolize.runners.agy_controller", "--settings", S, "{result_path}", "{schema_path}"]}`
   (with `parallel=on` also `"parallel": {"enabled": true}` in that object) and
   `check_validation={"runner_argv": [P, "-P", "-m", "nanolize.runners.agy_role", "--settings", S, "{result_path}", "{schema_path}"]}`.
4. Read **What the invocation authorizes**, **Defaults** and **Then run the workflow** below,
   then follow [nanolize-run](../nanolize-run/SKILL.md) from **Open the page first** to the end,
   stopping at **Submit & start** unless `unattended=on`.

## What the invocation authorizes

Typing `$nanolize <folder>` is the user's explicit authorization for this run to
install the folder's runtime and test dependencies into a new environment outside it (this may
use the network and runs third-party installers), to download and unpack the pinned
codegraph into nanolize's own tools directory and to run it on a copy of the
repository (the network for the one download, whose content is checked against a hash
fixed in nanolize's code; no installer runs, and nothing is written into the
repository or the home directory except nanolize's own cache), to execute the declared
checks, and to launch the configured runner and the runners that design leaf
tests, so pass `allow_execution=True` to those tools. Say this in one line at the
start, with the branch the run makes in the repository (next paragraph).

In the repository itself it authorizes exactly one thing outside the job's own branch: a
branch of nanolize's own, `nanolize/input-<id>`, made from the commit that is checked out
and checked out in a second worktree under the run's state root (`open_input_branch`,
the first call of stage 01). The conversion of stage 01 writes the tests it recovered
from the checks it left out into new files there (`test_nanolize_recovered_*.py`), and
exactly those paths are committed on that branch: a job runs from a commit, so without
it those tests are not in it. The user's own branch gets no commit, and nothing is
written into their checkout. The invocation is the user's yes to commits on the input
branch: make them without asking, in an attended run as in an unattended one, and never
stop stage 01 to have one confirmed. The only thing an attended run waits for is the
user's Submit in stage 02. Say in the stage summary which files were committed on which
branch, and after the run where the user finds them and what becomes of the input
worktree (**Finish** in nanolize-run). A user
who said with the invocation that no test is to be recovered gets the conversion without
recovery instead, which writes nothing (stage 01 of nanolize-run, step 4, says how). It
does **not** authorize any write to the user's checkout or commit on their branch:
ask before adding characterization checks, which go to the input branch as well and which
a folder without tests does not call for (the job designs its tests where it can). Never push, merge, or press
Submit for the user.

`unattended=on` is the one exception, and only for Submit: the user who types it authorizes
you to submit the selection their options name, and so to start the job and its cost. It
authorizes nothing else of that sentence. There is then nobody to tell at once either: name
the commits on the input branch, which the invocation authorizes in every run, in your
summary (the files, the branch, the commit); and add no characterization checks that the
invocation did not ask for.
Nor does it authorize a written reason for a Submit that the scope check refuses
(`scope_reason` of `submit_execution_review`): such a refusal is lifted by a
selection that keeps the capability a finding names (`locked`, on the same review) or
corrected in the manifest, and a reason is passed only where the user's own
instructions for this run let the job start as selected. One case is covered by the
options themselves: `bind_missing` for a manifest that this run leaves unbound on
purpose, where the reason says that the manifest runs unbound (**When the run is
unattended** in nanolize-run).

## Defaults

- Working root: `<folder parent>/nanolize-runs/<folder name>/` with `state/` (the
  `state_root`), `notes/` and `test-env/`. If that root already holds a previous run,
  use `nanolize-runs/<folder name>-2/`, `-3/` and so on, so earlier evidence is kept.
  The state has to lie outside the repository, not only outside the folder: where the
  folder is below the repository's top level (`git rev-parse --show-toplevel` names
  another directory), take the top level's parent and name in the folder's place.
- The input branch: `open_input_branch(path=<folder>, state_root=<the state root>)` is
  the first call of stage 01, and the `path` it answers is the repository of every later
  call (nanolize-run, **The input branch comes first**).
- Test environment: prepare it in `test-env/` (step 0 of stage 01) with the folder's
  runtime dependencies and its test tools, unless the user supplied an interpreter
  (nanolize-run, **Before starting**, point 4). Its installation runs in the background
  and may take 60 minutes in all; what is missing is added to it, in three rounds at
  most, and any `https` package index is yours to name.
- The trial: before the review, `capture_capability_baseline(..., trial={...})` tries
  the checks where the job will run them (step 11 of stage 01). A call answers within
  about 100 seconds: `status: running` with a `trial_id` means that the trial goes on in
  a worker of its own, and the same call with that `trial_id` in the trial object reads
  on until it has ended, sending nothing again. What cannot be verified
  here after it is kept, dropped or left to its author as `untested=` says: kept where
  nothing is typed, and kept where the test environment is the cause.
- Structure index: `build_code_index` in step 2 of stage 01 and `bind_understanding`
  before the plan of step 5; with `index=off` neither. nanolize runs the pinned tool
  itself: you type no command for it, and a `codegraph` on the `PATH` is never used.
  Whether the run had an index is in the job's own result (`structure_index`: `bound`,
  `unbound` or `none`, with a reason), which your final summary reads.
- Scope check: as soon as the first manifest is written (step 3 of stage 01), plan it
  once as a draft, `plan_capabilities(path, manifest_path=<that manifest>,
  plan_output="<working root>/notes/plan-draft.json", state_root=<the state root>)`,
  with the scope the review will open with (the core preset by default,
  `scope_preset="all"` with `scope=all`),
  read `scope_check` in the answer and correct the manifest before the conversion: what
  `kept_uses_removed` names, but for a finding marked `guarded`, which is left as it
  is (where the answer has `closing`, it names every capability the scope needs beyond
  itself at once: keep them as the original's where they fit under `carry`, with the
  reason `needed_by_scope`, and selected where they do not, plan again with
  `locked=<closing.locked>`, pass that list on to the review and to the Submit, and
  never stop an unattended run for these findings: nanolize-run, stage 01, step 3);
  what `runs_at_import` names, which is a removed module
  that executes calls at import when kept code imports it, in any form (whole, by a
  star, or by names; `init_imports_removed_module` and `init_reexports_removed` list
  the imports of a kept package's `__init__.py`); `undeclared_dependencies`; and the
  files of
  `unreachable_resources` that kept code or kept tests name or that have `kept_with`
  (they go with capabilities kept whole as the original's, which nobody writes: beside
  their source or under their paths),
  which go into the manifest's `carry`. Then convert, bind and plan again, again with `state_root` and
  with that scope, and
  say the classes and counts of that second report in the stage summary, and every
  capability the check made you keep. When
  `scope_check.index` is not `read`, say which classes `without_index` names; with
  `index=off` the check is made all the same, from nanolize's import table alone:
  leave `state_root` out of both plan calls then, so that no index is read and
  `bind_missing` cannot hold (the working root is new, so the review of stage 02
  finds no earlier run's index in its state root either). Hints
  never decide anything.
- `start_execution_review`: `public` and `scope_preset` from the options, and
  `unattended=True` only with `unattended=on`; `performance={"enabled": true, "claims":
  [...]}` with `performance=on` (the claims of nanolize-run's stage 01, step 10; an empty
  list when the project declares none), and nothing for it with `off`;
  `controller_policy={"parallel": {"enabled": true}}` only with `parallel=on` (with
  `agent=claude`, `agent=agy` or `agent=pi` that key goes beside the policy's `runner_argv`).
  With `model=NAME`, also pass
  `runner_argv=["codex", "exec", "--json", "--disable", "plugins", "--disable", "apps",
  "--sandbox", "workspace-write", "-c", "approval_policy=\"never\"", "-m", NAME, "--cd",
  "{worktree}", "-"]` (keep both `--disable` flags: the runner must not load your plugins,
  nanolize's own tools included; and keep `--sandbox workspace-write`: by that mode nanolize
  knows to start the session under a profile that also keeps it from reading the job state
  and the original). These are the `agent=codex` values; `agent=claude`, `agent=agy`
  and `agent=pi` pass the adapters' commands instead (the section of each: **With `agent=claude`**,
  **With `agent=agy`**, **With `agent=pi`**).
- With either kind of agent, `start_execution_review` also gets `pair="on"` or `pair="off"`
  only with that option, and nothing for it without (the run is then one job); and the
  `check_executor` that step 9
  of stage 01 settles from `account=`, `partition=`, `qos=`, `gpu_partition=`, `gpu_qos=`
  and what you find (none on a machine without a scheduler, also with `pair=on`: the two
  jobs of a local pair check on this machine).
- The manifest gets `"untested_capabilities": "keep"`, `"rewrite"` or `"drop"` from
  `untested=`, and nothing for it without the option, which is `keep`. What step 11 of
  stage 01 keeps goes under its `carry` and `carried_capabilities`, what it leaves out
  under its `dropped_capabilities`, each with the reason.
- Every review of a Python package also gets `installation_checks`, and `prepare_checks`
  where the folder builds a compiled extension or generates files that its code imports;
  stage 02 of nanolize-run has the format and an example of each.
- The manifest is converted to a graph-contract manifest before the plan that is reviewed
  (stage 01 of nanolize-run; only the draft plan of the scope check comes before the
  conversion), so nothing is passed as `carry` to the review: the conversion writes what
  it carries into the manifest, beside what you listed in the manifest's own `carry`.
  The user's `carry=` goes to that conversion as a list (`carry=["auto", "<path>"]`).
  With the option or without it, give the conversion `inputs`, the paths the
  preparation recipes declare: by them the rule knows a compiled extension. Without the
  option nothing is kept by a list or by the rule, and the report's `carry_candidates`
  still says what `carry=auto` would keep.
  The conversion writes test files into the input worktree
  (`test_nanolize_recovered_*.py`, the public tests of the checks it left out): commit
  exactly the paths its report lists under `recovered_files.commit` on the input
  branch, with `open_input_branch(path=<the worktree>, commit=[...])`, before planning.
  Do that yourself, without asking, whether the run is attended or not, and say in the
  stage summary which files, which branch and which commit.
  If the conversion refuses or the commit fails, plan
  nothing (stage 01 of nanolize-run, step 4, says what to do in each case).

## With `agent=claude`

The job's runners are Claude Code sessions started by the adapters in `nanolize.runners`
(for Claude Code only). They read one settings file, which each call reads anew. Write it at the end of
stage 01:

1. `<working root>/claude-runners.json`:

   ```json
   {"model": "NAME", "effort": "LEVEL",
    "hide": ["<folder>", "<working root>", "<working root>/state/code-index",
             "~/.cache/nanolize"],
    "expose": ["<working root>/test-env"],
    "record_dir": "<working root>/model-calls",
    "author": {"base_python": "<working root>/test-env/bin/python",
               "dependencies": "<the site-packages directory of test-env>",
               "forbidden_in_dependencies": ["<the target's modules>"]},
    "role": {"path": ["<working root>/test-env/bin"]}}
   ```

   NAME is the value of `model=` and LEVEL the value of `effort=`; without the option write its
   default, `claude-fable-5-2` and `high` (the adapters use the same two for a file that leaves
   the key out). Every runner of the job then runs that model at that effort: the author, the
   controller, and the designers and reviewers of leaf tests, which share the `role` block.
   `record_dir` is also where the delivery of a local pair (`pair=on` on a machine without
   a scheduler) reads the commands its sessions ran: keep it.
   The test environment is exposed read-only because the test command's interpreter lives
   there: the test designers run the project's tests with it (`role.path` puts it first on their `PATH`, so
   `python -m pytest` is the checks' interpreter), and the author gets the third-party
   dependencies from it (its `python` is then one with them, without the target). The target's modules are `isolation.target_modules` of
   `prepare_test_environment`; the adapter refuses to start an author when one of them lies
   in that directory. Where the test environment is another directory (step 0 made a new
   one, or the user supplied an interpreter), `expose`, `base_python`, `dependencies`
   and `role.path` name that one, and with a supplied interpreter the target's modules are
   `project.import_names` of `propose_test_environment`. Every sandbox keeps back by itself, whatever the file lists, the
   account's logins and keys (`~/.ssh`, `~/.config/gh` and the like), Claude Code's own
   directory with every saved session (`~/.claude`; a session gets a copy of the login with the
   access token alone), other agents' directories (`~/.codex`) and where the account's and the
   machine's services listen (the scheduler among them), and a job
   hides its state root and the original checkout from the runners it starts; none of that
   has to be listed. The index store, `<state_root>/code-index`, is listed by name all the
   same: it holds the names, signatures and docstrings of the whole original, its tests
   included, and it must stay hidden wherever the state root lies. Add to `hide` every other place on this machine that holds a copy of
   the target or an earlier rewrite of it: other working roots under `nanolize-runs/`,
   package caches, and the target's own directories under the `site-packages` of every
   Python environment it is installed in (those directories, not the environment itself:
   the test environment's interpreter may live in one). When the environment of P (step 3)
   lies under the working root, another hidden path or `/tmp`, add its directory to `expose`
   too: the author counts its tokens with P (`P -P -m nanolize count-tokens .`, which its
   prompt names and which needs no network), and the author adapter refuses to start a
   session that would not find P, naming the directory. The sandbox is on unless the file
   says `"sandbox": "none"`; keep it on, and if `bwrap` is missing or cannot start, stop
   and say so. A session writes its workspace and a home directory of its own that goes
   with the call, and nothing of the account's; its home directory starts empty, so what a
   session's programs look for there (`~/.gitconfig`, an interpreter manager) is added to
   `expose`, which also puts it at the same place in the session's home directory.
   The sandbox hides files; it does not
   cut the network, which a session needs to reach its model, so what keeps a published
   original out of a rewrite is the author's instructions and the job's comparison of what
   it writes with the original, not the sandbox.

   The `author` block above is a Python project's. The author adapter reads `base_python`
   only to make the author a Python environment of its own, and `dependencies` and
   `forbidden_in_dependencies` only with it: without `base_python` it makes none. A project
   without Python source writes none of the three. A Node project names the Node
   environment's `bin` instead, `"author": {"path": ["<working root>/test-env/bin"]}` and
   `"role": {"path": ["<working root>/test-env/bin"]}`, so that `node`, `npm` and `npx` are
   the environment's on the `PATH` of the author and of the designers and reviewers of leaf
   tests, who run vitest or Jest with it; `expose` names the environment as above. A path under
   `hide` cannot lie inside a path under `expose`: the adapter then refuses to start a
   session ("A session would see ..."). So where the environment itself holds a copy of the
   target (a Node project whose dependencies include an earlier version of the package),
   hide that copy and expose the environment's `bin` in the place of the whole environment.

   A project of another language names its toolchain's `bin` in the file's own `"path"`
   (every adapter's, after its block's), and exposes it where it lies under `/tmp` or a
   hidden directory: an adapter refuses a `path` entry that a session would not find. A
   session gets the environment the adapter was started with, less a fixed list of
   variables that name places of the account (`TMPDIR`, the `XDG_` directories and the
   like), and the settings file sets no variable. So where a variable the toolchain writes
   through points into a hidden place (Go's `GOCACHE`, `GOPATH` and `GOMODCACHE` below a
   directory of `hide`), a session cannot compile with it: give the author a
   `prompt_prefix` file (`"author": {"prompt_prefix": ["<working
   root>/notes/author-notes.md"]}`, whose text goes before its prompt; the controller block
   takes one too) that tells it to set them below its own home directory before it builds,
   and keep in that file facts of the machine alone. 2. Try the runners (step 8 of stage 01
   in nanolize-run) with exactly the commands of the next step. 3. With P the Python
   interpreter the nanolize server runs in (`runtime.nanolize_python` in the result of
   `task_doctor`) and S the settings file, pass to `start_execution_review`:
   `runner_argv=[P, "-P", "-m", "nanolize.runners.claude_author", "--settings", S]`,
   `controller_policy={"runner_argv": [P, "-P", "-m", "nanolize.runners.claude_controller",
   "--settings", S, "{result_path}", "{schema_path}"]}` (with `parallel=on` also
   `"parallel": {"enabled": true}` in that object) and `check_validation={"runner_argv":
   [P, "-P", "-m", "nanolize.runners.claude_role", "--settings", S, "{result_path}",
   "{schema_path}"]}`. The `-P` belongs to the commands: an adapter runs in the session's
   workspace and refuses to start when Python would import from there.

## With `agent=pi`

The job's runners are headless Pi sessions (`pi -p --mode json`) started by the adapters in
`nanolize.runners` (`pi_author`, `pi_controller`, `pi_role`). They read one settings file using the
same structure and sandbox rules as **With `agent=claude`** above:

1. `<working root>/pi-runners.json`:

   ```json
   {"model": null, "effort": "high",
    "hide": ["<folder>", "<working root>", "<working root>/state/code-index",
             "~/.cache/nanolize"],
    "expose": ["<working root>/test-env"],
    "record_dir": "<working root>/model-calls",
    "author": {"base_python": "<working root>/test-env/bin/python",
               "dependencies": "<the site-packages directory of test-env>",
               "forbidden_in_dependencies": ["<the target's modules>"]},
    "role": {"path": ["<working root>/test-env/bin"]}}
   ```

   Set `"model"` to the value of `model=` (or `null` to use Pi's configured default; `provider/id`
   selects both provider and model; optional `"provider"` is also accepted alongside `"model"`),
   and `"effort"` to the value of `effort=` (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`,
   `max`; default `high`, passed to Pi as `--thinking`). Every sandbox hides `~/.pi` (and
   `PI_CODING_AGENT_DIR`), copying only `auth.json` and `models.json` into the session's ephemeral
   home directory so saved sessions, extensions, MCP servers and skills never enter a job session.
   If a provider in `models.json` resolves credentials via a `!command` helper that reads another
   kept-back credential directory (for example `~/.aws` or another CLI login directory), list that
   directory in `expose` so the sandbox mounts it read-only. Apply the same Python / Node /
   other-language `author`, `role`, `hide`, `expose` and `path` rules as **With `agent=claude`**
   above.
2. Try the runners (step 8 of stage 01 in nanolize-run) with the exact commands of step 3.
3. With P the Python interpreter the nanolize server runs in (`runtime.nanolize_python` in
   `task_doctor`) and S the settings file `<working root>/pi-runners.json`, pass to
   `start_execution_review`:
   `runner_argv=[P, "-P", "-m", "nanolize.runners.pi_author", "--settings", S]`,
   `controller_policy={"runner_argv": [P, "-P", "-m", "nanolize.runners.pi_controller",
   "--settings", S, "{result_path}", "{schema_path}"]}` (with `parallel=on` also
   `"parallel": {"enabled": true}` in that object) and `check_validation={"runner_argv":
   [P, "-P", "-m", "nanolize.runners.pi_role", "--settings", S, "{result_path}",
   "{schema_path}"]}`. Keep `-P` on every command.

## Then run the workflow

Follow [nanolize-run](../nanolize-run/SKILL.md) from **Open the page first** to the end,
using the values above instead of asking. Give the user the run page URL as soon as it
exists, keep the page updated through stages 01–02, stop at **Submit & start** (the
selection is embedded in stage 02 of the run page), and observe stages 03–06 after the
user submits. With `unattended=on` you do not stop there: you submit as nanolize-run's
**When the run is unattended** says, and go on observing.
