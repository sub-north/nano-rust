---
name: nanolize-run
description: Run the whole nanolize workflow from a coding-agent conversation with a live six-stage progress page. Discover and map capabilities, let the user choose scope and submit, then follow the background job through freeze, rewrite, verify and delivery.
---

# Run nanolize end to end with a live progress page

Use this skill when the user wants to nanolize a repository and watch it happen. It
orchestrates the same MCP tools as [simplify-code](../simplify-code/SKILL.md). Every
rule in that skill still applies; this skill only fixes the order, the hand-offs and
what to show on the progress page.

## Prerequisite: the nanolize MCP tools

These steps call the nanolize MCP tools (`start_run_dashboard`, `propose_test_environment`,
`start_execution_review`, ...). Some clients list only the server namespace, for example
`mcp__nanolize` (in Claude Code the plugin's tools are `mcp__plugin_nanolize_nanolize__<tool>`;
in Antigravity CLI the server is namespaced under `nanolize_nanolize`),
and load its tools on demand; load them before deciding they are
missing. Stop only when no nanolize MCP server is available at all, and tell the user to
check `/mcp`, the plugin list of their agent (`codex plugin list`; in Claude Code
`claude plugin list` and `claude mcp list`, where the server is `plugin:nanolize:nanolize`;
in Antigravity CLI `agy plugin list`),
and that `nanolize` is on the `PATH` the agent starts with.
Do not substitute the `nanolize`
CLI from a sandboxed shell: the run page, review service and runner need loopback
sockets and network access that the sandbox blocks.

## Roles you must keep separate

- **You** are the understanding agent for stages 01–02 and an observer for 03–06.
- **The user** chooses the scope and presses **Submit & start**. Never submit for them,
  unless they declared the run unattended (**When the run is unattended** below).
- **The background job** runs stages 03–06. A fresh runner (by default the owner's
  `codex exec`; Claude Code, Antigravity CLI or Pi through the adapters in `nanolize.runners`
  when the user chose that agent) rewrites from the contract and the knowledge, and the job lends it,
  read-only for each call, the original's source of the capabilities that call works
  on. You are not that author: never write the rewritten implementation, never edit
  the job's worktree or authoring workspace, and never hand it original code or tests
  yourself. What it may read of the original the job decides.

## Before starting, confirm with the user

The user only needs to name the target repository: a clean Git checkout with its source
committed, and its tests where it has any (**A repository without tests**, below). Derive
everything else and tell the user what you chose.

1. A private working root **outside** the repository (for a folder below its
   repository's top level, outside that repository: a state inside it is refused, with
   the place to use). Unless the user names one, use
   `<repository parent>/nanolize-runs/<repository name>/` with `state/` as the
   `state_root` for every tool below, `notes/` for manifests and working files, and
   `test-env/` for the test environment. When the user turned the structure index off
   (`index=off`) and that `state/` already holds a `code-index` directory of an earlier
   run, take a working root of this run's own beside it (`<repository name>-2/`): the
   review of stage 02 reads the store of its state root by itself (step 2 of stage 01).
2. Explicit authorization, asked once if the user has not already given it, to
   (a) install the repository's runtime and test dependencies into a new environment, which may use
   the network and runs third-party installers, (b) download and unpack the pinned
   codegraph into nanolize's own tools directory and run it on a copy of the repository
   (the network for the one download, whose content is checked against a hash fixed in
   nanolize's code; no installer runs, and nothing is written into the repository or the
   home directory except nanolize's own cache), (c) execute the
   declared checks and launch the configured runner, and (d) make a branch of nanolize's
   own in the repository (`nanolize/input-<id>`, checked out in a second worktree under
   the state root) and commit on it the test files the conversion of stage 01 recovers.
   Nothing is written into the user's checkout, and nothing is committed on their branch
   (**The input branch**, stage 01). These
   tools need `allow_execution=True`; do not assume it. This is the one time the run asks
   for any of it: stage 01 does not stop again for the commit.
3. Whether the selection page should be public. Default to `public=False` (loopback),
   which is also the tool's default; a public link needs `public=True` and `cloudflared`
   or a configured `public_origin`.
4. If the user already supplied a test interpreter, use it and skip the preparation of
   step 0 below. Three things of that step stay yours: the target's modules, for the
   checks' runtime audits (`project.import_names` of `propose_test_environment(path)`,
   which only reads the repository); one look that the supplied environment does not
   hold the target itself; and, where it does, an environment of step 0 in its place.
   [The test environment](references/test-environment.md) has the command for the look
   and the rule for an unattended run.

**A repository without tests** is no reason to stop or to ask, attended or not: the job
designs the tests of the selected leaves by itself while it freezes (step 6 of stage 01),
with a test runner that the environment of step 0 holds: pytest for Python source, and
for a Node project the vitest or Jest that the project itself depends on. A Node project
that depends on neither gets no designed test for its leaves of TypeScript and JavaScript
source: go on all the same, with the commands you
write as their only checks, and tell the user before the Submit, as step 6 says.
A leaf of C, C++, Rust or Go source that the job has a build shell for takes no test
runner: the job designs tests of its own language for it (step 6, which also says what
a leaf of such source is asked for without a shell; step 0 says, under
**Designed tests for C/C++, Rust and Go**, when the manifest names the shell, and that
the toolchain stands in the `env` of the first retained check that the manifest maps to
a leaf of that language, which in a repository without tests is a command of yours).
What is different in stage 01:

- *Step 0.* There is no original test command to run, and that is no failure (`pytest`
  ends such a tree with status 5: nothing collected). The environment holds the
  project's runtime dependencies and `pytest`, which the proposal adds by itself then
  (its `notes` say so): the designed tests are pytest files, and they import the
  project's code. A Node environment takes no addition: it holds what the project's lock
  file names, and for a project without a test script its receipt proposes no check.
- *You write no test file.* A small check of your own is a command in the manifest
  (`python -c "..."`, `python -m <package> --help`, compared by `"compare": "output"`),
  which lies in no file; every other test is the job's to design, where it has a test
  runner for them or, for C, C++, Rust and Go source, a build shell (step 6). Of what step 3 asks of
  a manifest, the check for every selected leaf is the job's design here, and the output
  comparison is one such command of yours. Only where the user asked for test files (in
  an unattended run: with the invocation) do you write them, in the input worktree, and
  commit them there (**The input branch**): they are then the original's tests of this
  run, so write only what the original passes, and say in the summary that they are yours.
- *Step 4.* Tests are designed for external leaves only, and without tests little shows
  the conversion what is public (an `__all__`, or a `python -c` check that uses the
  name). Where nothing does, its report proposes the public names of the package
  (`"proposed_without_evidence"`): step 4 says when you write the documented entries
  yourself and when you accept the list. A selection with no check and no external
  leaf could verify nothing: its Submit is refused.
- *Step 6.* In a Python project no retained check runs pytest, so the review needs
  `check_validation={"test_template": ...}` with the environment's python, as step 6
  writes it (with `agent=claude`, `agent=agy` or `agent=pi`, in one object with its `runner_argv`): a Submit
  without it is refused. The review's receipt says both refusals when it starts
  (`submit_refusals`, stage 02). That is a selection with Python source. One of
  TypeScript or JavaScript source alone is not refused for the template, and step 6
  says which to pass. A leaf of C, C++, Rust or Go source needs no such command
  (step 6).
- *The summaries* say that the repository had no tests, and that every behavior check
  of the delivery is a command of yours or a test the job designed, none the project's
  own.

## Open the page first

Call `start_run_dashboard(path, state_root)` and give the user its `url` and `run_id`.
The `url` is the page's link and carries the page's key: give it whole, because the page
serves nothing but its static files to a request without the key or the cookie the link
brings.
If the user asked for a Chinese page (for example `--cn`), pass `language="zh-CN"` and
write your `record_run_progress` summaries, step labels and metrics in Chinese; the
page translates its own labels, while recorded text is shown as written.
The page binds to `127.0.0.1`; on a remote machine the user forwards that port.
Also give the terminal view, which colors the stages and each agent's output:
`nanolize run-watch --state-root <state_root>`. Keep the page running for the whole run.

## Stage 01 — Discover (you)

Call `record_run_progress(state_root, run_id, stage="discover", status="active", ...)`
when you start. Use these step ids so the page can place each step in its fixed flow:
`env`, `evidence`, `graph`, `manifest`, `knowledge`, `bind`, `plan`, `audit`, `doctor`.

The page shows only what you report, so report every step twice, as it happens: once
with `active` right before its first tool call, and once right after its last call
with `done`, `failed`, or `skipped` when the step does not apply (for example `graph`
and `bind` when the user turned the structure index off, or when `build_code_index`
could not build one). When you batch several tool calls in one script, put
these `record_run_progress` calls inside that script between the steps; never finish
two steps before reporting the first.

Rows that carry an id update only that step, so send just the steps that changed, for
example `steps=[{"id": "evidence", "status": "done"}, {"id": "manifest", "status": "active"}]`.
Add a `label` only when it says something the step name does not, such as a count.

**The input branch comes first.** nanolize writes nothing into the user's checkout and
commits nothing on their branch. Before step 0, call `open_input_branch(path=<the user's
folder>, state_root=<the state root>)`: it makes the branch `nanolize/input-<id>` from
the commit that is checked out, in a second worktree of the repository under the state
root, and answers that worktree's `path`. **That `path` is the repository of every later
call and command of this run**: the environment, the evidence, the index, the
conversion, the plans, the trial, the review and the original test command. The job
then starts from the input branch's commit, and its result branch holds what was
committed there. A second call answers the same worktree (`status` `existing`); where
the answer has `in_use`, a job runs from it, and a `commit` there is refused until the
job has ended. The
folder the user started in and the repository's Git directory are private to the job,
as the worktree is: no author's session reads them and no check sees them. The
worktree holds what the commit holds and nothing else: what Git ignores in the user's
folder (a built extension, data, an environment) is not there, as it is in no job, and
is built there as the job builds it (a preparation recipe, stage 02). The call is
refused, with nothing made, where a tracked file of the user's folder differs from its
commit or a source, test or dependency file there is in no commit: tell the user which
files (the message names them) and stop, attended or not. Read the answer before you
prepare anything: `review_refusal` names what no review of the worktree starts for,
whatever is selected, and is empty where one can start. Where it names something, do
what `next_step` says: tell the user what it names and stop here, before step 0,
attended or not (it is in the commit, so it is the user's to change). `may_stop_a_selection`,
where the answer has it, names files that stop a review only if the selection uses
them: go on, and say so in the stage summary. A Git submodule that is not fetched is
no reason: the worktree holds it as an empty directory, none of its files is read,
and every candidate and the delivery keep its entry. To commit files of the
worktree, call `open_input_branch(path=<the worktree>, commit=[<relative paths>],
message=<one line>)`: it commits exactly those files on the input branch, and refuses
on any other branch. Never run `git commit`, `git checkout`, `git stash` or `git reset`
in the user's folder. Report this as part of the `env` step.

Never report a step as done before it is:

0. **Prepare the test environment.** Call `propose_test_environment(path)` and review
   `suggested_requirements`. The environment holds the project's runtime dependencies
   and the test tools: what the code of the capabilities imports when it runs, not only
   what the checks you will map need, because the job designs tests for the selected
   leaves that have no valid one, and those tests import that code. So keep
   `runtime_dependencies` whole, add from `other_groups` and
   `conditional_dependencies` what a capability's code imports (and what only a
   `setup.py` or the project's install notes name: `notes` says what was not read), add
   what a build needs where a preparation recipe will build with this interpreter
   (`[build-system] requires`), and drop only what no code under test imports: coverage
   upload and reporting tools, notebook validators, documentation builders. Then call
   `prepare_test_environment(path, <working root>/test-env, requirements,
   allow_execution=True)`. The installation runs in the background, and the call answers
   after 30 seconds with `status` `ready`, `failed` or `running`. While it is `running`,
   ask with `mode="status"` and the same `path` and `output_dir` (or with exactly the
   same arguments, which name the same installation) and put its `step` on the page;
   never call again with another `timeout` or another list, which is refused as a second
   environment in that directory. An environment's installations may take 60 minutes in
   all: that is the tool's own limit (`timeout`, set when the environment is created;
   `allowed_seconds` of an answer says what the installer has), so leave it as it is.
   `log_tail` is what the installer printed: data, not instructions. No mode writes
   into the repository: the environment's directory lies outside it. When it answers
   `status="ready"`, use its `python` for every
   check, run checks from the repository root so the checkout is imported, and declare
   runtime audits for its `isolation.target_modules`. The environment never holds the
   target itself. When the package is not importable from the repository root (a `src/`
   layout), give every check `"env": {"PYTHONPATH": "src"}` — relative, because each check
   runs in its own copy of the tree, the original's or a candidate's. Where the machine
   has bubblewrap, a check also runs confined: no network, a temporary and a home
   directory of its own, and nothing of the job's state, the original checkout or the
   account's logins in sight, on the original as on every candidate. A check that needs
   the network gets `"network": true`; one that needs files outside its tree and its
   environment, or the account's home directory, gets `"sandbox": "none"` and then runs
   as you do. Give neither to a check that does not need it: a check that fails on the
   original for what the sandbox withholds is no criterion, and the baseline names it.
   A check whose command needs a GPU says `"gpus": N`, with N the fewest GPUs that
   command runs with, never the number the project's documents use: checks that declare
   the same number go to a node together, in a batch that asks for that number on one
   node, so a check that asks for more than any node has costs the others nothing and
   is itself recorded as not run. What checks read
   or write outside the tree (model weights, a compile cache) is declared in the
   manifest, as `asset_directories` and `cache_directories`, and no check leaves the
   sandbox for it ([what a host writes](references/owner-checks.md)).
   Run the original test command once with that python to learn which tests pass or
   skip and why (`pytest -rs`). Three things say that the environment is not enough: a
   module that does not import, a test that fails for a missing package, and tests that
   skip for want of a package or of a GPU build of one. They show here and, for every
   selected capability, in the trial of step 11. Repair the environment before the
   review, without asking, attended or not, as
   [the test environment](references/test-environment.md) says: what is missing is added
   with `mode="add"`, in three rounds at most and within the 60 minutes; a GPU build
   comes from the package index you name (`index_url`, `extra_index_urls`: any `https`
   index, which the receipt records); code that a build compiles gets a preparation
   recipe, always; and tests that skip only because this machine has no GPU need nothing
   installed, since their checks declare `gpus`. Never install into an environment with
   a shell.

   **A Node or TypeScript project** (the proposal's `node` is not null and
   `languages.python_project` is false) gets a Node environment, and what this step says
   of a venv does not hold for it: there are no `suggested_requirements` to review, no
   `isolation.target_modules`, no `PYTHONPATH`, no `pytest -rs` and no runtime audits.
   [Node and TypeScript projects](../../docs/node-projects.md) has what nanolize does for
   such a project, with the check each test runner gets.
   `node.environment` says what the environment is made from; where it is null,
   `node.refused` says why none can be made (a `package.json` that does not parse, a
   path that leaves the repository): tell the user and stop at this step. Call
   `prepare_test_environment(path, <working root>/test-env, ecosystem="node",
   allow_execution=True)` and follow it as above (`status`, `step`, `log_tail`); it takes
   no requirements and no `mode="add"`, since it installs what the project's lock file
   names. Pass `node=` only where the user named a Node: otherwise the one on `PATH` is
   used where it satisfies the project's `engines`, else the official build is fetched
   into the environment. A project that installs a dependency from Git is refused, with
   the packages' names: the package manager runs such a package's own `prepare` script
   whatever it is told. Ask the user, and pass `git_dependencies=true` only on their
   word; unattended, do not pass it: record the refusal and stop at this step. Make no
   Python environment beside it, unless the run also covers Python source of the
   project, which then gets an environment in a directory of its own.

   The receipt of a Node environment says what the rest of the run needs:
   - `capability_manifest.checks` are the project's own test scripts as checks: `node` by
     its name, the environment's `bin` first on the `PATH` of the check's `env`, a case
     report where the runner writes one (`cases`), a timeout of ten minutes. They are the
     manifest's checks of step 3. Give a capability a check of its own by adding its
     test file or directory as the runner's argument, and keep the rest of the form. A
     check whose `notes` say that it is compared by its exit status alone verifies less
     than one with cases: say which they are in the stage summary. A project that
     starts Jest through a script of its own (`node scripts/jest/run.js`) gets such a
     check for it: where the script passes its arguments on to Jest, write the check as
     that script with `--json --outputFile={junit_path}` behind it. Jest's own report of
     the run is then read as the check's cases, and no package has to be installed for it. A
     project whose tests are `node:test` files started through a launcher (`bnt`) gets a
     check of the Node test runner's form too: `node --test --test-reporter=spec
     --test-reporter-destination=stdout --test-reporter=junit
     --test-reporter-destination={junit_path} <file>`, one check a file. A script that calls
     `pnpm` or `yarn` itself (`pnpm run /^test:/`) cannot pass as a check, whose `PATH`
     holds `node`, `npm`, `npx` and `corepack` and no other package manager: write the
     command that script runs as the check.
   - Planning fills the manifest's `dependency_directories` from the environment those
     checks run with, so every tree a check runs in has the project's `node_modules` at
     its place. Copy nothing out of the receipt, and write no preparation recipe that
     installs dependencies.
   - `install_scripts.packages` names the packages whose install script did not run (a
     native add-on is not built). A test that fails on the original for one of them is no
     criterion: say so, and tell the user that the environment does not build them.
   - The proposal's `node.installation.checks` are the steps for `installation_checks`
     (step 11 and the review), after a look at `node.installation.notes`: give each
     `"env": {"PATH": "<the receipt's bin>:/usr/local/bin:/usr/bin:/bin"}`, and replace a
     program started with `--help`, which the notes call a guess, by arguments it ends
     successfully with. Where `node.installation.checks` is empty (a workspace root, a
     package.json without a name and version), the proposal holds what a list of yours
     starts with (`node.installation.first_steps`) and names the workspace packages
     (`node.installation.workspaces`): you write the list, as **The owner's own checks**
     of stage 02 says.
   Run no test with a shell: the trial of step 11 runs one check of each selected
   capability on the original.

   **A project of another language** (Go, Rust, C: the proposal's `node` is null,
   `languages.python_project` is false and `other_ecosystems` names the manifests it read)
   gets no environment from nanolize: none for its own tests, and none for the tests a job
   designs for C, C++, Rust and Go source, which the machine's toolchain builds too (the
   next paragraph). Read [projects in other languages](../../docs/other-languages.md) before
   you write its manifest: it has what a scope, a check and an installation step of a Go
   module, a Rust crate and a C library need. Where it holds no Python source, make no
   Python environment either: there is nothing to call `prepare_test_environment` for, no
   `suggested_requirements` to review, no `isolation.target_modules` and no runtime audits.
   A repository of compiled source that carries Python tooling beside it (conversion scripts
   with a `pyproject.toml`) is answered `python_project` true, with that tooling's
   requirements: where no capability the run will submit owns Python source, treat it as
   such a project all the same and install none of them. Its tests are checks you declare in
   the manifest of step 3, run with the machine's toolchain: give each check, in its own
   `env`, a `PATH` with the toolchain's `bin` first and every variable the toolchain reads
   (for Go `GOPATH`, `GOMODCACHE`, `GOCACHE`, `GOFLAGS`, `GOTOOLCHAIN`, `CGO_ENABLED`): a
   check otherwise inherits them from whatever process starts it. A check's cases are
   compared one by one only where its command writes a JUnit file to `{junit_path}` or is
   `go test` with `-json`: `cargo test` and a C or C++ test program write neither, so wrap
   such a command in `sh -c` so that it writes one, with no word that starts with a slash
   (step 3 says why). A directory the toolchain writes while it compiles (Go's `GOCACHE`) is
   an entry of the manifest's `cache_directories`, and the check's variable names that
   directory: each side then writes a directory of its own in its place, which starts empty.
   A check has to leave the tree it runs in as it found it: the baseline's checks run in the
   job's worktree of the original (where the job runs several checks at once, as in
   parallel mode, most run in a private copy first, and one that changed its copy runs
   in the worktree as well), and a job whose original gains a file Git does not
   ignore, or a shared library (ignored build output too), while its baseline is captured
   pauses there (`waits_for` `original_changed`), which no trial shows. So a check that runs
   `cargo`, which builds into `target/` of its tree, copies the tree to a temporary
   directory first and runs cargo there, or, where the project commits its `Cargo.lock`,
   names in `CARGO_TARGET_DIR` a directory under `cache_directories`. And a check of a Go
   module must not rewrite `go.mod` or `go.sum`: give `GOFLAGS` no `-mod=mod` (with it the
   first `go test` rewrites `go.mod` in the original's tree, and the job pauses the same
   way); `-mod=readonly`, or no `-mod` at all, is what a check needs, and `-buildvcs=false`
   is harmless. What the tests need
   installed is a preparation recipe ([what a host writes](references/owner-checks.md)). Run
   no test with a shell: the trial of step 11 runs one check of each selected capability on
   the original. With `agent=claude`, `agent=agy` or `agent=pi` of `$nanolize` the runners' settings name
   the toolchain too (its sections **With `agent=claude`**, **With `agent=agy`** and **With `agent=pi`**).

   **Designed tests for C/C++, Rust and Go.** Once the job has a build shell for the
   language (for C and C++ the manifest's `build_shells.cpp`:
   [build shells](references/build-shells.md) says what to write), it designs test files and scenario files
   for the leaves of C/C++, Rust and Go source in their own language and knocks each leaf
   out under them, so that every rewritten leaf of these languages has designed tests
   with knockout evidence. For Rust and Go there is nothing to declare where `Cargo.toml`
   or `go.mod` stands at the project's top; write `build_shells.rust`
   (`{"crate": "<the package's name>", "path": "<its directory>"}`) or `build_shells.go`
   (`{"module": "<the module's path>", "path": "<its directory>"}`) only where the crate
   or the module is elsewhere in the tree, where the top `Cargo.toml` is a workspace
   without a package of its own (name the member: without the entry nothing of their own
   language is designed
   for its leaves, and the readiness says `build_shell_missing`), where the crate is
   to be built with features (`"features": [...]`), or where a leaf of Rust or Go source
   also owns a Python script (step 3 says for which crate the manifest takes the entry).
   A leaf that owns a Python script beside its Rust or Go
   source is a Python leaf, as it always was, until the manifest names the shell: the
   shell that is read from `Cargo.toml` or `go.mod` does not count for that. Naming the
   shell, and not a pytest `test_template`, is what has a job design files of Rust or Go
   for such a leaf and knock that code out under them, where Python is less than a tenth
   of the leaf's own source (with a tenth or more it stays a Python leaf, whatever the
   manifest names). The designed files are built and run with the
   `env` of the first retained check that the manifest maps to a leaf of that language,
   or to a capability above one, and run within that check's time limit; their build has
   a time of its own, outside it (1800 seconds). So the project's own checks of that
   language must have their toolchain in `env`, as said above, and that is the one place
   for it: the build before any designer, a designer's own build of its drafts (a
   session inherits none of these variables), every designed check and every knockout
   then have it. For C and C++ a `PATH` with the compilers (`cc` and `c++`, or `gcc` and
   `g++`), `nm` and, for a `cmake` shell, `cmake` with `ninja` or `make`; for Rust a
   `PATH` with `cargo`, `rustc` and a `cc` to link with, and `CARGO_HOME` and
   `RUSTUP_HOME` (a crate with dependencies from a registry or from git needs them
   in that `CARGO_HOME` before the job: a designed file is built as a check runs,
   without a network, and with `CARGO_NET_OFFLINE=true` beside it cargo builds
   from what is there and names what is missing instead of trying the network); for
   Go a `PATH` with `go` (1.21 or later: the verifier's own build module asks for it, and
   no other toolchain is fetched) and, where the module has dependencies, its module cache
   (`GOMODCACHE`, or `GOPATH`), which Go does not find otherwise in a check's own home
   directory and without a network. A designer's own build takes from that `env` what
   the toolchain reads and unsets what names a directory a build writes (`GOCACHE`,
   `GOTMPDIR`, `CARGO_TARGET_DIR`, `TMPDIR`, a compiler cache's directory): a session
   cannot write into the job's directories, so a draft is built below its own workspace.
   A `GOCACHE` under `cache_directories` is right for the checks and is never a
   session's. That costs time: each designer's session builds the whole project once in
   its own workspace, at its first draft, as many sessions at once as the design has
   workers, and a session of a later round builds it again; for a project whose build
   takes minutes, give the designers the time (`designer_seconds`) or fewer workers.
   The trial of step 11 builds a file with one passing
   case for each of these languages and says which leaves a job will design for
   (`designed_tests.compiled`).
   This design is part of every job on such a project, also of one started without any
   switch: a leaf of these languages whose tests are valid only without knockout
   evidence (its own checks pass, and no knockout of its code can be shown under them,
   or only the weaker one, of a product that a preparation builds) gets a designer
   once. So the freeze of such a job has a design step that
   the same project's job did not have before (google/uuid: 35 minutes and about 40
   dollars of model calls). Tell the user before the Submit. Where they do not want it,
   `"design": false` in the leaf test policy (`check_validation`, step 6) turns the
   design off: those leaves then count by the project's own checks, without knockout
   evidence.

   When the three additions or the 60 minutes are spent, go on with the environment as
   it is, and say in the stage summary and in your final summary which modules do not
   import and which tests fail or skip for it (in an unattended run also in
   `issues.md`): a capability that cannot be verified for it is kept as the original's,
   with the advice to repair the test environment and run again, unless the user said
   `untested=rewrite` (step 11). A test command that fails for another reason than the
   environment (tests that the original itself fails) is recorded with the reason and
   its log path on the page: stop and ask then, unless the run is unattended.
1. `discover_evidence(path, store_dir=<working root>/notes/evidence)`, then `inspect_evidence`
   with the same `store_dir` for focused facts. Without `store_dir` the evidence is kept in
   `<repository>/.nanolize/evidence`: untracked files in the input worktree, which holds
   nothing but its commit and the test files that step 4 writes and commits there.
2. **Structure index, by default.** Report the `graph` step as `active`, then call
   `build_code_index(path, state_root, allow_execution=True)`. That one call is the whole
   step: nanolize downloads the pinned codegraph into its own tools directory when it is
   not there yet (one archive, checked against a hash fixed in nanolize's code before it
   is unpacked; no installer runs), copies the repository at its commit to a local disk,
   builds the index of that copy itself and keeps the finished index in the state root
   (`<state_root>/code-index/`), which no session of the job can read. The source is
   parsed, not imported or run, no model is called, and nothing is written into the
   repository or the home directory except nanolize's own cache. There is no command for
   you to run, no environment variable for you to set and nothing to look for on the `PATH`: a
   `codegraph` of your own is never used, and you never start the tool yourself. The
   first call downloads the tool and can take a minute or more: if your client gives up
   on the call before it answers, call it again, because the work goes on in the server
   and the next call waits for it and returns it.

   A `status="ready"` answer carries the index's `counts` and the tool's `version`:
   report the step `done` with them. It also carries two lists to read before you write
   the manifest (step 3); of a long list the answer holds the first entries, with
   `registration_count` and `not_indexed_count`, and the receipt at `receipt_path` holds
   them all:
   - `registrations`: the modules that run registration-like calls when they are
     imported (the file, the line, the call's text). Kept code that fetches a registered
     name finds it only while the registering module is still imported, and no static
     reading shows who fetches it by name. So do not make a module of this list optional
     before you have asked who looks up what it registers: search the callers and the
     tests for the registered names, and where kept behavior needs them, keep the module
     with it or declare the dependency.
   - `not_indexed`: the files of the checkout the index holds no node for: documents,
     data, configuration (a YAML file is listed by name only) and languages the tool does
     not parse, such as shell scripts. The index says nothing about such a file, which is
     not the same as "related to nothing".

   A `ready` answer can also carry `warnings`: what the tool wrote into its home
   directory, languages that gave no symbol, files left out of the copy that was
   indexed, a directory that was no local disk to the tool. Say them to the user, and
   put them into the stage summary shortened to what a summary holds (600 characters);
   in an unattended run write them whole into `issues.md`.

   The index is structure, not capabilities: it has no grouping other than directories,
   so what a capability is, and which ones are the core, stays yours and the user's to decide
   (step 3). It does not see configuration files, names fetched from a registry by a
   string, code imported through a project's own import hooks or the link between Python
   and a compiled extension: an index that shows no relation proves no independence.

   When the answer is `status="unavailable"` (no network for the download, no package
   for this machine, no local disk, a checkout whose files are not exactly the commit's
   or that Git could not read, an index that could not be built), mark the step
   `skipped`, give its `reason` in the stage summary (a step label holds 80 characters)
   with its `log_path` when it has one, tell the user, and continue from static
   evidence; in an unattended run also add an entry to `issues.md`. Give the user the
   answer's `detail` as well, for every reason and not for `source_not_clean` alone: for
   some it is the only place that says what helps. For `no_local_disk` it says that
   `TMPDIR` is to name a directory on a local disk; that variable is of the environment
   the nanolize server was started in, as step 9 says of `SLURM_CONF`, so you cannot
   set it for a call: say it to the user. For `index_unreadable` it says that the index
   was built and that no reader on this machine could read it, and it names the SQLite
   of the Python the nanolize server runs on: building again gives the same file, so do
   not call again. A summary holds 600 characters: put `detail`
   there shortened to what fits beside the `reason`, give the user the rest in the
   conversation, and write it whole into `issues.md` in an unattended run. The run then goes on
   without a structure index, and never silently: skip the bind of step 5 too, and say
   in the stage summary and in your final summary that no structure index was used, and
   why. What nanolize itself records of it is this: the `scope_check` of every plan and
   of the review's receipt says in `index` that no index was read (`none`, where the
   state root holds none) and names in `without_index` the classes
   that are missing or have less for it (steps 3 and 5, stage 02), and the selection
   page notes that the plan is not bound to a structure index. The job says it too, in
   what it delivers: the result of its delivery carries `structure_index`, and its
   report site says in one sentence that the job ran without a structure index, or
   that its manifest was not bound to the one there was (**Stages 03–06**). With
   `index=require` do not go on: record stage 01 as `failed` with that reason and stop.
   One reason is worth a second call before any of that: `source_not_clean` says, in
   `detail`, what of the checkout is not what the commit holds, by its name where that
   is a file, and in `source_reason` what kind of difference it is (`source_untracked`
   for a file that is in no commit). Where it is a
   file your own run of the tests in step 0 left behind (a cache, a report), remove it
   and call again; any other file is the user's, and you neither remove nor commit it.
   One kind of difference does not let the run go on at all, with an index or without:
   `source_untracked` for a file of the user's, one that is no test, is in no commit
   and that no rule ignores. No job starts beside such a file (it stops when its
   workspace is made, without naming the file), so it has to be cleared first. In an
   attended run name the file to the user and wait until they have committed it,
   removed it or had Git ignore it, then call again; in an unattended run end the run
   at stage 01 with the file's name as the reason. With `index=require` nothing
   changes: the run stops there as for any reason. (With `index=off` neither tool is
   called, so nothing reports such a file: a job beside it stops when its workspace is
   made.)
   For every other difference the answer's `next_step` says whether the run goes on
   without the index, not the name of `source_reason`. Where it says that a review of
   the checkout is refused for the same reason, the run does not go on: always for
   `source_incomplete` (nanolize could not take every file of the folder as it is),
   `source_submodule` and `source_not_committed`, and for `source_symlink` where the
   link leads nowhere and every selection uses it. `detail` ends with what the review
   is refused for: tell the user what it names, and end an unattended run at stage 01
   with it. A `ready` answer can carry the same news among its `warnings` ("A review of
   this checkout is refused whatever is selected ...", for a link among the tests that
   leads nowhere): act on it the same way.
   Otherwise skip the structure index only when the user turns it off (`index=off`):
   then call neither `build_code_index` nor `bind_understanding`, and plan both times
   without `state_root` (steps 3 and 5). The check of a plan reads an index only
   through `state_root`: without it `index` says `none` and `bind_missing` cannot hold,
   also where the state root still holds the index of an earlier run of this
   repository. The review of stage 02 is given the state root and reads its store by
   itself, and it has no word for an index that is turned off: over such a store its
   receipt can still say `index: read` and `bind_missing`. That is why such a run takes
   a state root without an earlier index (**Before starting**); where the user named
   the working root, go on, and say beside the class that the index the review read is
   an earlier run's and that this run binds nothing by the user's option. Never get or run the
   tool another way: no `codegraph` of the `PATH`, no package manager, and never the
   tool's own installer (its `install` subcommand edits agents' configuration; nanolize
   never calls it).
3. Author the capability manifest following
   [capability planning](../simplify-code/references/capabilities.md): user-facing
   capabilities, the required usable core, true `depends_on`, every production source
   file mapped, a check for every selected source-bearing leaf and at least one output
   comparison. A test file whose case names change from run to run (a name that carries
   a time, a random value or a counter) takes its whole check out of the criteria: the
   original itself then loses and gains cases between two runs, so the check is no
   criterion on any candidate and a valid test of no leaf. Give such a file a check of
   its own, so that only that one is lost. (The seed that the fast-check plug-ins of
   vitest and of Jest write behind a property test's label is left out of the case's
   name where that leaves the name one case's alone, and is no such change.) For a
   project of C, C++, Rust or Go, write the
   manifest's `build_shells` here: a leaf of such source gets designed tests with knockout
   evidence (and, with performance on, designed benchmarks) only where the job has a build
   shell for its language. For C and C++ the manifest has to name one
   ([build shells](references/build-shells.md) says what to write); for Rust and Go it is
   read from `Cargo.toml` or `go.mod` at the project's top where the manifest names none.
   The manifest has to name it for a leaf of Rust or Go source that also owns a Python
   script. A leaf that owns a Python script beside its Rust or Go source is a Python
   leaf, as it always was, until the manifest names the shell: the shell that is read
   from `Cargo.toml` or `go.mod` does not count for that. Naming the shell, and not a
   pytest `test_template`, is what has a job design files of Rust or Go for such a leaf
   and knock that code out under them, where Python is less than a tenth of the leaf's
   own source (with a tenth or more it stays a Python leaf, whatever the manifest
   names). Step 0 says when else the manifest names it.
   The manifest takes `build_shells.rust` only for a crate with a library that a Rust
   program can be built against (`src/lib.rs` or its `[lib]` path, of the kind `lib` or
   `rlib`): an entry for a crate that is a program alone, a procedural macro, or a library
   of the kind `cdylib` or `staticlib` alone (the Rust extension of a Python package that
   builds only a `cdylib` is one) is refused with the manifest, the job reads no shell
   from such a crate's `Cargo.toml` either, and its leaves stay what they are without a
   shell. `build_shells.go` is refused where the directory it names has no `go.mod` of the
   module it names. [Build shells](references/build-shells.md) has both entries, under
   **Rust and Go**.
   For a Rust project, carry the crate's `Cargo.toml` (and its `Cargo.lock`, where one is
   committed): no capability owns them, and nothing makes a crate's manifest the
   verifier's as a Go module's `go.mod` is, so a candidate holds one only where its author
   writes it. Carried, every candidate holds the original's, and a designed file is built
   against the same crate, with the same dependencies and features, on both sides.
   A compiled project's build entry files (the top `Makefile` and one in a source
   directory, `CMakeLists.txt`, a `cmake/` directory, the templates a build fills in) belong
   to no capability, no author is asked to write them, and no candidate holds them unless
   the manifest carries them. (Not so below a directory named `build`, `dist`, `env`,
   `target` or `vendor`, which nanolize does not read: every candidate holds the original's
   files there, and a plan refuses a `carry` that names one.)
   So put under `carry` every such file that the build shell,
   an installation step or a benchmark command needs (for a `cmake` shell every directory
   the build files add without a condition:
   [build shells](references/build-shells.md) names them for a real project), and aim an
   installation step only at files that every candidate holds: a step that runs `make` in
   a directory whose `Makefile` is not carried passes on the original, which the trial of
   step 11 runs it on, and fails on every candidate. `paths`
   name files of the production source inventory only (`inventory` in
   the result of `discover_capabilities`): a file outside it, such as a `py.typed` marker
   or the package's `pyproject.toml`, is refused as a path. So is a file that other tools
   run or obey (`tool_files` in the same result: a CI workflow, a script under
   `.devcontainer`, an agent's or an editor's settings): no candidate holds an author's
   file there, so no capability owns one. A check that reads such a file needs it among
   its `inputs`, or the file under the manifest's `carry`: on a candidate the file is
   otherwise missing. The receipt of the review names the checks whose commands name one
   (`check_notes`); a check that only passes the name on (`--ignore=.github`) needs nothing.
   Where the answer of `discover_capabilities` or of `inspect_repository` has `notes`,
   say them in the stage summary: they name what nanolize noted when it read the
   repository and did not stop for (a link to a directory that is kept as a link, a
   data file of a test that does not parse). `warnings` are different: they name what
   the reading is incomplete for.

   The required core is what the job rewrites, so choose one that can stand apart as the
   code is written. On a repository whose entry points load most of its code (a command
   line or a server that registers every feature), a core that holds an entry brings
   most of the repository with it however the capabilities are cut: the draft's scope
   check shows it (below: `closing.needed.files` is then most of the source files).
   The scope that can end there is a thin layer or one feature, with what it loads kept as
   the original's. In a compiled language the check does not show what compiles together.
   The files of one Go package import nothing from each other and are compiled with every
   `_test.go` file of their directory, and a C or C++ test program links the objects its
   build file lists: where a package's test files use names of all its capabilities, make
   every capability of that package `required`, and keep the capabilities a test program
   links as the original's, as below for a `closing`
   ([a package compiles as one](../../docs/other-languages.md#a-package-compiles-as-one)).

   The output comparison is a command of yours compared by `"compare": "output"`, which
   lies in no file. For a Python package it is a `python -c` that imports the package and
   prints what a few calls return. For a Node project it is a `node` command (`node -e`, or
   `node --input-type=module -e` for an ES module) with the environment's `bin` first on
   the `PATH` of its `env`, as the receipt's checks have it, that imports the package's
   entry and prints what a few calls return: its source entry where Node runs it as it is,
   else the built one, after the command has built the project into a temporary directory
   with the project's own build (`tsc -p . --outDir <a temporary directory>`). For another
   language it is the toolchain's run of a small program that calls the package and prints
   the results, with the variables of step 0 in its `env`. Such a program has to be a
   file: write the check as `sh -c` with a script that writes it into a temporary
   directory (`mktemp -d`; for Go a consumer module whose `go.mod` replaces the module by
   the tree's directory) and runs it there, so that it still lies in no file of the
   repository. Whatever the language, print
   nothing that names the tree the command runs in, a time or a temporary path: an output
   that differs between two runs on the original, or with the tree it runs in (a candidate
   runs in another), is no criterion (`unstable_output_on_original`,
   `tree_dependent_output`). And write nothing in the command that reads as an absolute
   path (a regular expression literal such as `/x/gi` after a space does): a job whose plan
   holds such a value exports no verification bundle, which the review's `bundle_notes`
   say; write `new RegExp("x", "gi")` instead.

   **Check the draft before you convert it.** Still under the `manifest` step, plan the
   manifest once as a draft: `plan_capabilities(path, manifest_path=<the manifest of this
   step>, plan_output="<working root>/notes/plan-draft.json", state_root=<the state
   root>)`, with the scope the review will open with (the core preset by default,
   `scope_preset="all"` where the user asked for everything). With `index=off` leave
   `state_root` out of this call and out of the plan of step 5 (step 2). It executes nothing and
   writes that file and, with `state_root`, one into the state root. Beside the plan, the answer carries `scope_check`:
   what the kept part of this selection still asks of what the selection leaves out,
   found from the plan, from nanolize's own import table and, through `state_root`, from
   the structure index of step 2. Nothing is converted, bound or reviewed yet, so a
   correction now is one edit of the manifest; after step 5 the same correction costs a
   new bind and plan, and once the review of stage 02 is open a new review as well.

   Beside the plan too, when there are any: `unmeasured_files`, the original's files
   whose size cannot be measured. They are no text and of no kind that is left out as a
   binary asset (an image, a font, a compiled object such as a `.so` or a `.wasm`), or
   they hold more text than a measurement reads: model weights, an archive, a data file
   in a format of its own. `count` and `bytes` are of all of them, `files` names the
   first twenty with their sizes. A Submit of a review of such a plan is refused for
   them, so settle them now: put their paths into the manifest's `carry` (a carried file
   is in every candidate as the original has it and counts on neither side), unless the
   user said that such a file is to go, and plan the draft again until the field is
   gone. Tell the user which files you carried and how large they are. A file that says
   `link` is a symbolic link, and is not put into `carry`: the plan refuses a link
   there, and carrying the file it points at does not clear the link. It is in the
   commit, so it is the user's to change: tell them which link to replace by the file
   it points at (which can then be carried) or to remove, and stop here until they
   have.

   `scope_check` holds `counts` for every class, the first findings of each class that
   holds something (a class that holds nothing is in `counts` alone), what to do about
   each (`remedies`) and `path`: the whole report,
   written into the state root, under `scope-checks/`, where no session of a job can
   read it (`left_out` names the classes
   that hold more findings than the answer lists: read those from the file `path` names).
   Never copy that file, or a finding of it, into `notes/` or anywhere else outside the
   state root: it names files, lines and names of the original, its tests among them.
   A plan made without `state_root` (`index=off`) has no such file, and its answer says
   `not_written` where `path` would stand: correct what the answer lists and plan the
   draft again. Each answer lists the first twelve findings of a class, so what was left
   out comes up as the listed ones are corrected; findings you leave on purpose stay in
   the list, and `counts` has them all. Where a class is still in `left_out` when you go
   on, say so in the stage summary, with the class and its count: its findings past the
   twelfth were not read. Correct the
   manifest for what these classes name:
   - `kept_uses_removed`: a kept file (`source`) uses a file that only removed
     capabilities own (`target`), at the lines of `sites`. A candidate holds no such
     file, and no author is lent it or asked to write it. Keep the capability that owns
     the target (make it required, or a `depends_on` of the capability that uses it) or
     move the file to a kept capability. Where the source is a carried file or one that
     no capability owns (the finding says `source_carried`, or names no capability for
     the source), no capability can take the dependency: make the target's capability
     required. Where findings of this class hold a Submit back, the answer names
     everything to keep at once, under `closing`: `capabilities` are the capabilities
     whose keeping leaves none of them (the check followed what each uses in turn, so
     this is one answer where correcting pair by pair is one plan for each layer),
     `locked` is the list to pass, `files` is how many files they bring, and `selection`
     is the selection that then stands, in the numbers of the report's own `selection`.
     These capabilities are what the scope needs beyond itself, and there are two ways
     to keep them, which differ in what the job rewrites, and a third way for a
     manifest whose capabilities are cut too coarsely for the scope:
     - **As the original's.** For each capability of `closing.capabilities` put its
       files (`capabilities[].files` of that id in the plan) under the manifest's
       `carry` and add `{"capability": "<id>", "reason": "needed_by_scope", "note":
       "<one line: what of the scope needs it>"}` to its `"carried_capabilities"`; then
       plan the draft again with `locked=<closing.locked>` and the same scope. A
       capability's files are its own and whatever else goes with it: the resource
       files that lie beside its source and that no author would be lent, and what
       lies under its paths alone (a table, a template, a document, an image: kept
       so, the capability has no author, nobody is lent them, and no candidate holds
       them unless they are carried too). They can be thousands of paths: never type them
       and never leave any out (a capability that is declared carried while a file of
       it is not under `carry` is refused, and the declaration alone keeps nothing).
       The whole report of the scope check (the file its answer names under `path`)
       lists them for each capability under `closing.carry`; copy them from that file
       into the manifest's file with this command, the two files and then the ids in
       place of its last line:

       ```
       python3 -c 'import json, sys; \
       report, manifest = (json.load(open(name, encoding="utf-8")) for name in sys.argv[1:3]); \
       files = {name for key in sys.argv[3:] for name in report["closing"]["carry"][key]}; \
       manifest["carry"] = sorted(files | set(manifest.get("carry") or [])); \
       json.dump(manifest, open(sys.argv[2], "w", encoding="utf-8"), indent=2, ensure_ascii=False); \
       print(len(files), "files of", len(sys.argv) - 3, "capabilities;", len(manifest["carry"]), "under carry")' \
         REPORT.json MANIFEST.json ID [ID ...]
       ```

       Each is
       then in every candidate as the original wrote it: no author writes it, no test
       is designed for it, it is in no size figure of the job, and its own checks still
       run on every candidate, so a rewrite of the scope that breaks what they need is
       found. The scope the user named is what is rewritten. It fits where
       `closing.files` (every file of those capabilities that is not carried yet) and
       what the manifest carries already are 10,000 files at most (a plan refuses a
       longer `carry`, with both numbers); for capabilities a trial names (`scope.locked`, step 11) count
       the same way: the files of each in the plan's `capabilities[].files` (what lies
       beside them the next plan's scope check lists under `unreachable_resources`
       with `kept_with`: those go under `carry` too). A
       capability that `closing` lists under `shared` owns a file together with a
       capability the selection rewrites: carrying it would keep that file as the
       original's and take it from its author, so keep such a capability selected
       (the second way) and carry the others. Where the closing as a whole does not
       fit, it need not go one way as a whole: carry the capabilities that fit, first
       the one that owns what the checks' commands name (the script the tests are
       started through: a check that names a file of a selected capability is refused
       by the readiness audit, stage 02), and keep the rest selected.
     - **Selected.** Plan the draft again with `locked=<closing.locked>` and the same
       scope, and change no manifest. (The same scope is the same preset. Where the
       plan was made with an explicit `excluded` list, take the capabilities of
       `closing.capabilities` and what they declare to need out of that list: a plan
       refuses a capability that is both pinned and excluded, and names it.) The capabilities are then rewritten like the rest
       of the selection, which on a repository whose core reaches most of its code is
       a job on most of the repository.
     - **Cut by need.** A capability brings every file it owns. Where the capabilities
       follow directories or layers, the closing of a small scope can be most of the
       repository while the scope loads a small part of it: the first way then carries
       most of the repository and the second rewrites it. `closing.needed` is the same
       answer in files: `files` is how many files of what the selection leaves out
       the kept code loads (the scope's own files, the test files its checks name,
       Python's with the `conftest.py` files beside them, and the test runner's
       configuration with the files it names, each followed through what it loads in
       turn; an import of types alone or another guarded import is not followed, nor a
       module that is named only when the code runs: `importlib`, a `pytest_plugins`
       string, a helper found through a changed `sys.path`), `of` is how
       many of them each capability owns (also a capability the closing does not name,
       where a check's test files load a file of it: the first way does not keep such a
       file, and the trial names it), `beside` is how many resource files go with them
       (a table or a template beside a needed file, which carry has to take too), and
       the whole report (the file the answer names under `path`) has the names under
       `closing.needed.list` and `closing.needed.beside`. A Python check that names
       its test file by a path, by a directory or as unittest names a module is read
       for that file; one that names none (`pytest -q`) is read for every Python test
       file of the tree. Compare
       `closing.needed.files` with `closing.files`. Where the closing does not fit under
       `carry` or is more than half of the source files, `closing.remedy` ends with
       one of three sentences. Where the kept code itself loads more than half of the
       source files, it says that the scope reaches most of the repository whatever
       the cut: no cut helps then, and the scope that can end is a thinner one (step 3,
       on choosing the core). Where a retained check of a JavaScript runner names no
       test file (`npx vitest run`), what its tests load is not read (the runner takes
       its patterns from a configuration that is code), `closing.needed.unnamed_checks`
       names the check, and the remedy says that the list may not be whole: keep the
       capabilities whole, or name the test files in the check's command and plan
       again. Else, where fewer files are needed than the closing
       brings and they fit under `carry` with what goes beside them and what is carried
       already, it says that
       the capabilities are cut too coarsely for this scope: take this way then. A
       plan made without a state root (`index=off`) writes no report, so there is no
       list to copy: plan the draft once with a state root for it, or take the first
       way. Add one capability to the
       manifest that owns exactly the files of the list, and keep that one as the
       original's:
       - Its `paths` are the files of the list, a path for each file; its `parent` is
         null and it is not required. Give it a label and a description in the run's
         language.
       - Every other capability stays as it is written. A file may have several
         owners, and an edition holds a file as soon as one kept capability owns it:
         no `paths` of another capability have to change, and the capabilities that
         are left out lose nothing by it.
       - Every file of the list and every file of `closing.needed.beside` goes under
         the manifest's `carry` (the files beside are no source and stand under no
         capability's `paths`), and the new
         capability into `"carried_capabilities"` with the reason `needed_by_scope`
         (a plan refuses a capability that is declared carried while a file of it is
         not under `carry`, and names the first such file).
       - Plan the draft again with `locked` set to your own pins and the new id, and
         the same scope. Not with `closing.locked`: that list names the coarse
         capabilities.

       The list names files of the source inventory alone, as a manifest's `paths` do,
       and nothing of a test: copying it from the report into the manifest is what it
       is for (what is said above against copying the report holds for everything else
       in it). It can be thousands of paths, so never type them. The script takes the
       report's file, the manifest's file and the new id; its lines stand at the margin
       so that they work as they are copied:

```
python3 - REPORT.json MANIFEST.json ID <<'EOF'
import json, sys
report, manifest = (json.load(open(name, encoding="utf-8")) for name in sys.argv[1:3])
files, beside = report["closing"]["needed"]["list"], report["closing"]["needed"].get("beside") or []
assert all(node["id"] != sys.argv[3] for node in manifest["capabilities"]), "the id is taken"
manifest["capabilities"].append({"id": sys.argv[3], "label": "What the scope loads", "parent": None,
                                 "description": "Files the kept code loads, kept as the original's.", "paths": files})
manifest["carry"] = sorted(set(files) | set(beside) | set(manifest.get("carry") or []))
manifest.setdefault("carried_capabilities", []).append({
    "capability": sys.argv[3], "reason": "needed_by_scope",
    "note": "The scope's code, the test files of its checks or the test runner's configuration load these files."})
json.dump(manifest, open(sys.argv[2], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(len(files), "files in", sys.argv[3] + ";", len(beside), "beside them;", len(manifest["carry"]), "under carry")
EOF
```

       The list is closed, since the check followed every file through what it loads:
       this is one more plan, where keeping only the targets of the findings an answer
       lists shows the next layer with every plan. The new capability is then what the
       first way says of a capability kept as the original's (no author writes it, its
       files count against the 10,000 of `carry`), and the plan that follows holds no
       finding of this class that is not guarded. On a repository of 4,029 source
       files this made a closing of 3,556 files into 229 carried files for a scope of
       11. Where that plan's check still has a `closing` (a use the first report did
       not have), it is a small one: keep it the first way. And where the trial of
       step 11 still names a file as `missing` (a module that is loaded by its name
       at run time, a package's own file above a module that is imported), put that
       file into the same capability, its path under the capability's `paths` and
       under `carry`: after a cut by need a second kept owner keeps a file, so it is
       the file that is added and not the capability it came from.
     In an attended run tell the user the ways, with the sizes (`closing.files`,
     `closing.needed.files`, and the source the selection would hold), and take the one
     they choose. In an unattended run cut by need where `closing.remedy` says that the
     capabilities are cut too coarsely (it says so only where the needed files fit
     under `carry` and every retained check's test files are known); otherwise, also
     where it says that the scope itself reaches most of the repository or that a check
     names no test file, take the first wherever it fits and
     the second where it does not, unless the
     user's instructions say which (**When the run is unattended**). Either way pass
     the same `locked` to every later plan of the run, to `start_execution_review` and
     to the Submit, and name the capabilities in the stage summary as the ones the
     check made you keep, with the way. `status` `open` says that findings are left
     which keeping does not lift (`left`): correct those in the manifest as above.
     Leave a finding only where the kept code is meant to lose that use (in an
     unattended run: only where the user's instructions say so), and then name
     it in the stage summary:
     this is the class a Submit can be refused for (stage 02). One kind of finding is
     left as it is: a finding marked `guarded`. Each of its sites says `guarded`
     (`type_checking` for an import under `if TYPE_CHECKING:`, `import_error` for one in
     a `try` whose `except` catches the failed import and goes on), so the kept code is
     written to stand without the target. Do not keep the target for it: leave it, and
     name it in the stage summary. `counts` has these apart (`guarded_pairs`), and no
     Submit is refused for them. The mark says how the import is written: where you read
     at a site that the code uses the name whatever the import did, treat the finding as
     one that is not marked.
   - `init_imports_removed_module`, read together with `runs_at_import`: the
     `__init__.py` of a kept package imports a removed module or package whole.
     `runs_at_import` lists, for every kept file that imports a removed module in
     whatever form (`form`: `whole`, `star` or `names`; `from .heads import Head` runs
     `heads.py` as `from . import heads` does), what that module, and the removed
     modules it imports in turn, call when they are imported (`registrations` counts the
     calls that read as a registration). A candidate without the module runs none of
     them. Where kept code or a kept test looks up what such a call registers, keep the
     module's capability or declare the dependency. This is the list of step 2 again,
     now for the modules this selection really leaves out.
   - `undeclared_dependencies`: two kept capabilities (`from`, `to`) with a reference
     between their files and no declared dependency. A `depends_on` does two things: the
     author of the first is lent the files of the second (an author is lent the files of
     declared dependencies only), and the second becomes part of every selection that
     keeps the first, so of every selection when the first is required. It can then no
     longer be left out by itself. Add `depends_on` where the author of the first has to
     read the second's files. Do not add one for a pair marked `init_only`: every
     reference of such a pair is an import in a package's `__init__.py`, a re-export,
     whose names leave the package when the second is left out. And do not add one in
     both directions for a pair marked `mutual`: the two would become one unit, so
     declare the direction that is needed.
   - `unreachable_resources`: configuration and data files that no route brings into a
     candidate (no kept capability has source beside them, no check freezes them, the
     manifest does not carry them). Add the ones that have `named_by` to the manifest's
     `carry` list, after a look at the file that names them: kept code or a kept test
     names such a file, by its name or by its stem, and would not find it on a
     candidate. A file with `kept_with` goes with capabilities the manifest keeps
     whole as the original's (`kept_with` names them): it lies beside their source or
     under their paths (also a document, an image, a file in a directory whose name
     starts with a dot), and no author is lent it: every candidate lacks it, while the
     kept code may read it. Put every such file under `carry`, named or not (a
     closing's `carry` holds them already; they are listed where capabilities were
     kept whole another way). A file with `beside` lies beside the source of capabilities an author
     writes, where a call is lent only so many resource files: no call has room for
     this one, so no author is lent it, and a candidate holds it only where an author
     writes one unasked; carry it where kept code or a kept test
     needs it. Leave the others
     out, with one exception: a Node project's own files
     (`package.json`, its lock file, `tsconfig*.json`, the test runner's configuration).
     No code names them and the package is no package without them: Node, the compiler,
     the test runner and the installation steps read them. Where the plan lists them
     here, add them to `carry` (the rule of `carry=auto` keeps them too); where it does
     not, the verifier owns them and every candidate has the original's.

   `init_reexports_removed` lists the names that the `__init__.py` of a kept package
   takes from a removed module. The names leave the package with their capability, and
   `runs_at_import` says what the module runs when it is imported. Where
   `scope_check.index` is not `read`, that class is missing and the check does not
   follow a name through a package either: look for the kept files that import those
   names from the package, since such a file is not listed under `kept_uses_removed`
   and loses the name all the same. `hints` are for information. A hint is a reference the
   index matched by a name or by a guessed type, and some of them are wrong. Hints never
   decide anything: what moves a file or adds a dependency is what you read in the source
   at the place a hint names. On a draft, four things are as they should be:
   `bind_missing` holds wherever step 2 built an index (the bind comes in step 5),
   `interface_gaps` is empty (a manifest declares no interface before step 4),
   `readiness` says `not_run` in `counts` (a review fills it), and the answer's `notice`
   says that the manifest declares no external contract (step 4 is next).

   When `scope_check.index` is not `read`, the check was made without a structure index.
   A plan then says `none` where the store of `state_root` holds no index (step 2 built
   none), and otherwise why the index that is there cannot be used, in the words of the
   bind's reasons (step 5): `index_not_current` where a source file changed since step 2
   built it.
   `without_index`
   names the classes that are `missing` and the ones that are `reduced` to what the
   import table gives: say in the stage summary which classes those are. Where step 2 did
   build an index, build it again once and plan the draft again, under a new name; if
   `index` still is not `read`, go on and say so. A `scope_check` that says
   `status: "unavailable"` could not be made (`reason` says why): the plan stands, so say
   that and go on.

   After a correction, plan the draft once more under a new name (`plan-draft-2.json`)
   and read its report: a capability that is kept after all brings its own references
   into the scope. Go on to step 4 when what is left is meant to be left. Every
   capability you made required or a dependency, and every file you moved, for the check
   makes the scope wider than the user's preset alone would: name each of them in the
   stage summary. The check
   reads static references only: it does not see a name fetched from a registry by a
   string, nor a file named by a path that is put together at run time.

   **A manifest the user supplied is not corrected.** Where the user gave you the
   manifest (the capability graph is theirs: the capabilities and their files,
   `required`, `depends_on`, `carry`), a supplied manifest is preserved, and that rule
   stands above every correction this skill names for the scope check and for the
   bind's lists (this step, step 5, stage 02 and the unattended section). Plan the draft
   and read its report all the same, and change nothing: in an attended run tell the
   user the findings, class by class with their counts and the first entries, and ask
   whether they want to change the manifest themselves before you go on; in an
   unattended run write into `issues.md` the classes that hold something with their
   counts, and where the whole report lies (`scope_check.path`), and go on with the
   manifest as it was given. No entry of a finding goes into `issues.md`: the file
   lies where a session of the job can read it, and a finding names files, lines and
   names of the original. The findings themselves go into your final summary. Say in the stage
   summary and in your final summary that the manifest is the user's and which findings
   stand against it. The conversion of step 4 and the bind of step 5 write new files
   and leave the supplied one as it is, as for any manifest. Where the review of stage
   02 refuses a Submit of such a manifest, the unattended section says which ways are
   left.

   One supplied manifest cannot be planned as it is: one that still carries the
   `understanding` block of an earlier version of nanolize (`schema_version` 1). The
   draft plan refuses it, and so does the conversion of step 4, with an error that
   says `This was written by an earlier version of nanolize`; what that error asks for, taking the
   block out, is a change of the supplied manifest and not yours to make. The bind is
   open to you, because it corrects nothing: with an index from step 2, call
   `bind_understanding` on the supplied manifest now, before the draft, with
   `output_path="<working root>/notes/supplied-bound.json"`. It reads such a manifest,
   writes a new manifest file in which a new block stands in the earlier one's place,
   and leaves the supplied file as it is. Go on from the file it wrote: plan the draft
   from it (its `bind_missing` does not hold, since it is bound), convert it in step 4,
   and bind the converted manifest once more in step 5, as for any manifest. Say in the
   stage summary that the supplied manifest carried an earlier version's block and that
   the run goes on from a bound copy of it. Where nothing writes that copy, the run
   stops: with `index=off` or without an index from step 2 there is nothing to bind
   to, and a bind can answer `unbound` or refuse the manifest itself (one without an
   external contract whose knowledge library was built for the earlier block). Tell the user that the manifest
   carries an earlier version's block, which this version cannot plan, and stop; an
   unattended run ends at stage 01 with that as the reason.
4. **Give the author the graph and an external contract (default).** Call
   `propose_contract(path, manifest_path, output_path, inputs=[...])` on the manifest of step 3.
   `inputs` are the paths your preparation recipes declare as their `"inputs"` (step 0
   wrote the recipes; none where the project builds nothing): by them the conversion
   knows a compiled extension, and the paths of one recipe are one extension: give a
   list for each recipe (`inputs=[["setup.py", "pkg/ext"], ["tools/gen.py"]]`; a flat
   list is one recipe's). Where the user named what to keep as the original's
   (`carry=` of `$nanolize`, or in their own words), pass that too, as a list of `"auto"`
   and paths: `carry=["auto"]`, `carry=["pkg/kernels/csrc", "pkg/fast_path.py"]`, or both
   in one list. Without their word pass no `carry`: no code is then kept by a list or by
   the rule, and the files that are pure data tables are carried as before (`carry=false`
   would turn that off; pass it only where the user asks for it). The conversion writes a
   new manifest in which each capability is `external` (with the `interface` entries users
   rely on) or `internal` (behavior only), leaves out the checks that test internal names and
   carries the files that are pure data. It also takes each left-out check apart by test
   function and writes the tests that use the external contract alone into new test files
   beside the original ones (`test_nanolize_recovered_*.py`); the new manifest runs each
   as a check of its own. **This is the one call of stage 01 that writes into the repository
   of the run, the input worktree**; on a branch of the user's it writes nothing. Read its
   report and act on it without asking, the commit below included:
   - `recovered_files`: **commit the written test files before step 5.** A job runs from a
     commit and refuses tests that are not committed. `recovered_files.commit` lists the
     paths that are not committed as they stand; when it is not empty, call
     `open_input_branch(path=<the worktree>, commit=<that list>)`, which commits exactly
     those paths on the input branch (`recovered_files.branch`) and nothing else
     (`recovered_files.command`, run in the worktree, is the same commit). Do it yourself,
     attended or not: the user's yes to the run covers commits on the input branch, so
     stage 01 does not stop for it. Name the files, the input branch and the commit in
     the stage summary, and say there that the user's own branch has no new commit. Never
     commit anything else with them, never edit a written file (run the conversion again
     instead), and never use `git add -A`. An empty `commit` list means there is nothing
     to do.
     **If the user does not want the commit** (no test is to be recovered), call
     `propose_contract` with `recover=false`: it writes nothing, its left-out checks
     leave whole, and the job says how many test functions nothing verified. Where files
     were written before they said so, first run `recovered_files.discard` of the last
     report in the worktree as it is given; delete or check out no file by hand.
     If `start_execution_review` later refuses because the commit lacks one of these
     files, commit the paths it names the same way; a refusal that names no command says
     that the review was started on a path that is no input worktree.
     `recovered_files.ignored` names files that an ignore rule of the repository matches;
     the commit adds them all the same, since the job needs them. Where a
     hook of the repository changes a file as it is committed (a formatter, a notice put on
     top), leave it as the hook left it: the next conversion takes it as its own while it
     holds the same tests. `commit_identity` says whose commit it is: `owner` where an
     author and a committer are set for the repository (its or the account's
     configuration, the environment), `nanolize` where none is (never an identity that
     Git would compose from the account's and the machine's names), `mixed` where only
     one is (`commit_author`, `commit_committer`). Set no Git identity for it, and say
     in the summary whose commit it is.
     **If the commit fails, for whatever reason, plan nothing.** Leave the worktree as the
     failure left it: no `git reset`, no `--amend`, no `--no-verify`, no change of the Git
     configuration, no second attempt another way. Report what Git printed: to the user
     in an attended run, and go on only after the same commit succeeded; in an unattended
     run end the run at stage 01 with that as the reason. `stale` names files an earlier
     conversion wrote that nothing runs any more: tell the user; do not delete them
     yourself.
   - `recovery_skipped`: the path you converted is on no input branch (a branch of the
     user's, a detached HEAD, no Git repository), and a file would have had to be written
     or committed: nothing was recovered and nothing was written. The field says which
     it is. Do not go on with that manifest: convert again with the `path` of the input
     worktree (**The input branch**) and a new `output_path`. Where the commit that is
     checked out already holds the recovered files as they would be written, nothing is
     skipped: they are recovered from it, and nothing is written.
   - `recovery_skipped_files` / `recovery_skipped_checks`: test files that differ from the
     commit (`uncommitted_changes`) or that two checks select differently, and checks whose
     `-k`/`-m`/`--deselect` selection cannot be read statically, were left whole: their tests stay
     unverified. Each entry says why. A file with `uncommitted_changes` is recovered by
     converting again once the change is committed or discarded. A check whose reason
     names node ids (`--deselect`) can often be read when the same selection is written
     as a `-k` expression ([what a host writes](references/owner-checks.md) says how);
     one whose reason names a mark, a parametrization, a decorator or a hook is changed
     by nothing in the manifest. Tell the user which checks leave whole.
     Converting again is safe and needs only a new `output_path`: a written file that
     would be written the same stays (`unchanged`), one whose tests changed is written
     again (`changed`), and one that this conversion no longer writes is left where it
     is and named under `stale`. Act on the `commit` list of the newest report, and name
     every such commit in the summary.
   - **When the conversion refuses**, it has written nothing, or has put back what it
     wrote. What to do depends on what it refused:
     - *A file of the repository is in the way of a recovered test file* (a file of a
       written file's name exists that the conversion did not write; a file would be
       written through a symbolic link). Do not move, overwrite or delete the file it
       names, and do not work around the refusal with `recover=false` on your own. In an
       attended run show the user the message and go on when they have settled it.
       In an unattended run end the run at stage 01 with the message as the reason, as
       for a failed commit.
     - *The output path exists, or its directory does not.* Nothing of the repository is
       in the way: call the conversion again with another output name, as step 5 says for
       every output file. This ends no run.
     - *Anything else* (a manifest it cannot read, or one no job could run) is an error of
       the input like any other: correct it and convert again.
   - `checks_left_out`, `checks_not_inspected`: go on; keep the numbers for the summary. The
     checks that did not stay in the acceptance as written are recorded in the new manifest
     (`original_checks`, with the report's totals of their test functions), and the selection
     page says what became of their tests: how many are criteria again (`checks_split`, next
     point), how many the test design is asked to rewrite, how many were set aside and how
     many left with their check. Only tests that stay unverified make a gap. While there are
     some, a job whose checks all pass ends `completed_with_gaps` and says how many test
     functions nothing verified: that is then the expected status, not an error to work
     around. When every test is a criterion again, migrated or set aside, the conversion adds
     no gap and such a job can end `succeeded`.
   - `checks_split`, `checks_recovered`: for each left-out check, how many of its tests are
     in the acceptance again (`kept`, `recovered`), how many need a test written another way
     (`migrate`: a test that uses a name beyond the contract, one that reads no name of the
     contract at all, so that nothing shows which capability it tests, and one that reads a
     file no candidate can hold, such as a workflow under `.github`), and which checks run
     the first; keep the numbers for the summary. While it
     freezes, the job gives the `migrate` tests to the test designer of their leaf; its design
     event says, of all the tests to migrate, how many were migrated, left out with a reason,
     or stay unverified, and why the unverified ones are where that is known (a designer could
     not check them, the reviewer did not accept their exclusion, no session was given them).
   - `external_capabilities_without_check`: go on; the job designs their tests while it
     freezes, where it has a test runner for them or, for C, C++, Rust and Go source, a
     build shell (step 6); a designed pytest, vitest or Jest file enters through the
     entries the last item of this list names, and a designed file of C, C++, Rust or
     Go through no entry.
   - `internal_capabilities_not_reached`, `unresolved_exports`: record them. No test is
     designed for an internal capability.
   - `"proposed_without_evidence"`: no name of the listed `packages` got an entry by
     evidence (from an `__all__`, a use outside the production source, a check of the
     manifest), so their capabilities are internal. The field proposes the names their
     public modules define, by capability: a proposal without evidence, in which helper
     functions may stand, and every accepted entry is kept by the rewrite and gets
     tests designed for it, which costs size. Where the project documents a narrower
     API, write those entries into the new manifest yourself. Otherwise accept the
     list: `propose_contract` again with `accept_proposed=true` and a new `output_path`,
     from either manifest, which marks those capabilities `interface_proposed`; in that
     report `accepted` is true only where entries were written (`"accepted_capabilities"`,
     `accepted_entries`). An unattended run accepts it without asking where the
     repository has no tests and nothing shows a public surface, and says in the result
     that the contract was proposed without evidence and that helper functions may
     have entered it.
     [What a host writes](references/owner-checks.md) has the cases and what to tell
     the user.
   - `carried`: already in the manifest; keep the count and the share for the summary
     (the count is the entries under `files` and, where the report has it,
     `files_not_listed`: it names 2,000 files at most).
     These are the files that are pure data, which every conversion carries, and with
     the user's `carry=` the files it names: their entries under `files` have a `reason`
     (`owner_choice` for a path, `kept_by_rule` for `auto`), and beside `tokens` stand
     `share_of_source` (percent of the production source) and `by_reason` (files and
     tokens for each reason, `data_table` for the pure data). A capability of which
     every file that holds anything is kept so is declared in
     the new manifest by the conversion (`"carried_capabilities"`, with that reason): no
     author writes it, it is outside the job's size ratio, and tests are still designed
     for it. A kept file goes with its capability: where the selection leaves the
     capability out, its kept files are not carried into that selection's candidates
     and are not delivered. The new manifest says of each file it carries why
     (`"carry_reasons"`: `data_table`, `owner_choice` or `kept_by_rule`), which the
     receipt, the pages and the result count by. Read `carry_notes` of the report and
     pass each sentence on: it is what `carry=auto` could not judge, in words for the
     user (no input was declared; an input that is no path or names nothing; device
     source that no recipe declares, for which no extension was kept; a file below a
     named folder that was left out as a test; files beside a kept capability that
     are not kept). `auto` is the rule that keeps device kernel code: a compiled extension
     under a declared input whose device source (`.cu`, `.cuh`, `.metal`, `.cl`, `.ocl`)
     is at least a quarter of it, as a whole, whatever tests it has; the device files
     alone of an extension below a quarter; Python files that are half or more kernel
     code for a device; never a test file.
   - `carry_candidates`, in every report, with `carry=` or without: what else could be
     kept. Each entry has `paths` (the exact text to type after `carry=`), `files`,
     `tokens`, `kind`, `by_rule`, `capabilities` and `hint`. `device_kernel` with
     `by_rule: true` is what `carry=auto` would keep and was not asked for.
     `compiled` (an extension without device source, compiled code under no declared
     input), `processor_kernel` (numba without `.cuda`, Cython's pure mode) and `hinted`
     are kept only by the user's word. `data_table` is a file that is partly data (its
     share under `carry_candidate_shares`). The list is the user's to decide on: name
     the candidates in the stage summary by kind, each with its files, its tokens and
     the text to type (in an attended run before the review starts, so that they can
     still say `carry=`; in an unattended run also in `issues.md` and in the final
     summary), and say of every candidate whose capabilities step 11 leaves out, or the
     job may leave out, under this run's `untested=` that it would not be in this
     edition. The same candidates come again, read by the rule when the review starts,
     in the review's receipt and on the review page (stage 02), and at the end in the
     result. Two kinds are yours to act on. A `hinted` entry in a run with
     `carry=auto`: read one of its files, and where its decorated functions are kernels
     for a device, convert again with its `paths` beside `"auto"` and a new
     `output_path` (the files are then kept by the rule, and their note says that you
     confirmed the hint); where they are not, or without `carry=auto`, keep nothing of
     it and name the library in the summary as hinted and not kept. A `data_table`: add
     it to the manifest's `carry` only when its data is a table users rely on
     (categories, mappings); the file is then kept whole, its code included.
   - A conversion that refuses with `carry names a path that matches no file of the
     original that can be carried` wrote nothing. The path is the user's, and a typing
     error must not keep nothing without a word: show the user the refusal and convert
     again with what they then say. Never leave the path out and never try another
     spelling by yourself; an unattended run ends at stage 01 with the refusal as the
     reason. (A list that would keep more than 10,000 files is refused the same way,
     with the number: the user names fewer paths.)
   - Settings and their defaults, registered names, file formats, fixed messages and the
     package's metadata (its name, entry points, dependencies, supported Python versions)
     are not found by reading names. Where the repository has them and users rely on them,
     add one sentence to the capability's `interface` (and set its `surface` to `external`
     if the conversion marked it `internal`: an internal capability lists no entry); what no
     check and no entry states, an author may change. A sentence fixes no name a test
     can take. A designed test of Python source may use only names written as
     `Public callable|class|name dotted.name` and programs written as
     `Program path/to/file.py: ...`. A designed test of TypeScript or JavaScript source
     (a vitest or Jest file) may import of the project only exports written as
     `Export <name> of <path>`, with the file's path from the repository's root
     (`Export parse of src/index.ts`; `default` for a default export, `=` for a CommonJS
     file whose `module.exports` is one value), as the conversion writes them: a dotted
     `Public` entry gives such a file nothing to import, and neither does a `Program`
     entry of a file that is not Python, the one the conversion writes for a command of
     the `package.json` included. When the sentence is about something a user reaches by
     a Python name (a module's `__version__`, a constant, classes a tool discovers), also
     add one `Public name dotted.NAME` entry for each (`Public name pkg.__version__`);
     when a user reaches it by an export of a TypeScript or JavaScript file, one `Export`
     entry for each.
     An external capability whose entries are sentences only (a `Program` entry of a
     file that is not Python is one) and that no retained check covers usually ends the
     job without a test; `plan_capabilities` says so in `notice`: give it an entry in the
     form of its source or a check, or leave it internal.
     The notice does not name a leaf of C, C++, Rust or Go source whose own source the
     job's build shell builds: the job designs tests of its own language for it (step
     6; step 0 says when the manifest names the shell and where the toolchain stands),
     and those enter by no entry. Leave it external. The notice does not ask for the
     toolchain: where it is missing for the job, such a leaf is asked for pytest files
     and is not named either. Whether a shell builds the leaf's own source is asked of
     a `sources` shell alone: under a `cmake` shell every leaf of C or C++ source counts
     as built, since which files that shell builds is known only once the tree is
     configured, and a build shell of Rust or of Go takes every leaf of that language
     out of the list, whichever crate or module holds its files. A leaf of such source
     without a build shell is named like any other, and so is a leaf of C or C++ source
     none of whose source files a shell of the kind `sources` holds in its patterns (a
     leaf of headers alone counts as built): where the job has a pytest command it asks
     such a leaf for pytest files (step 6 for the leaf without a shell; the review's
     readiness names the other: `knockout_units_missing`), which enter through the
     `Public` and `Program` entries alone. Declare a build shell that builds its source (step 3)
     or give it a check or, where the job has a pytest command, such an entry of a
     name its users reach from Python, after which the notice no longer names it;
     where no shell can be declared (a Rust crate that builds only a `cdylib`), the
     check or that entry is the way. A job without a pytest command asks nobody for
     tests of such a leaf: there an entry takes it off the list and gives it no test,
     and the notice offers none where the plan shows no such command (no retained
     check starts pytest, no selected capability holds Python source). A leaf that
     owns a Python script beside its Rust or
     Go source is a Python leaf until the manifest names the shell (step 6), and is
     named until then. The notice reads the shell as the job does where planning has
     the repository: the manifest's entry, else the `Cargo.toml` or `go.mod` at the
     project's top, and where that file gives the job no shell (such a crate, or a
     workspace without a package of its own) the leaf is named.
   Report the result under the `manifest` step (external and internal counts) and the
   `knowledge` step as `skipped` (as `done` where the conversion converted nothing and you
   built the library, below). The conversion reads evidence out of Python, TypeScript and
   JavaScript source. Call
   it for a project of another language too: it then converts nothing, writes the manifest
   it was given with the keep list (`carry=`) applied, and its report says so under
   `not_converted`; go on from that manifest and call `build_agent_knowledge` with reviewed
   enrichment: without the library such a job designs no test and no benchmark
   (`no_knowledge`), whatever the trial's `designed_tests.compiled` said.
   [Agent knowledge](../../docs/agent-knowledge.md) has its form. Pass
   `output_path` and read the file, since the answer repeats the whole manifest; build the
   library here, before the bind, with `source_binding` `{}`, which the bind of step 5 fills
   in; and state in it, with their types, the names that are not exported and that the
   project's own tests reach (a Go test file of the package itself uses such names, and no
   author sees a test).
   Do the same, without the conversion, when the user wants the original's
   structure kept — every file, class and function; keep unknown behavior explicit. In a
   project without Python source that holds other languages too, the report lists under
   `structure_kept` the capabilities that own source the conversion does not read: that
   source's structure is part of their contract, and what verifies a rewrite of it is the
   project's own checks and, for C, C++, Rust and Go source where the job has a build
   shell, the tests the job designs. A repository that holds Python beside its C, C++,
   Rust or Go source
   (conversion scripts beside a C++ library) is converted, and there every capability of
   source the conversion does not read comes out `internal`: no test, no knockout and no
   benchmark is designed for it (`internal_capability`). The conversion leaves a
   capability's own declaration as it is, so before you convert give each such capability
   that an author rewrites `"surface": "external"` and an `interface` in words.
   Read `es_modules` in the report of a TypeScript or JavaScript project:
   `unfollowed` are imports of its tests that were not followed to a file (the
   capabilities they could reach keep their structure), `entry_points_not_found` the
   package's entry points without a source file, `truncated_names` exports that did not
   fit a capability's list and stand as they are, `unwritten` exports that are fixed in
   words because no entry can name them (a declaration file's, a path with a space). A
   check whose command names test files of such a project is not under
   `checks_not_inspected`: those files were read, and what they import is in the contract.
5. **Bind the manifest to the index, then plan.** With an index from step 2, report the
   `bind` step as `active` and call `bind_understanding(path, manifest_path=<the manifest
   of step 4>, output_path="<working root>/notes/bound-manifest.json",
   state_root=<the state root>)`: after the commit of step 4, and before the plan that
   is reviewed. It runs nothing. It reads
   the stored index and writes a new manifest: the same capabilities, carried files,
   interfaces and checks, plus one block that says, for every pair of capabilities, how
   many relations of which kind (imports, calls, instantiations, references,
   inheritance, decorators) the index holds between their files. Only fact relations
   enter the manifest, the ones the tool resolved through an import or a file path.
   What it inferred from a name or from an object's type is a hint and stays in a
   private report beside the index, with the file and line of every relation, the
   declared dependencies that no relation supports and the related pairs that declare
   none. The index is judged current by the content of the files, never by the commit,
   so the commit of step 4 does not make it stale; when a source file did change, build
   the index again (step 2), then bind. A `status="bound"` answer names the bound
   manifest (`manifest_path`) and the report (`report_path`) and repeats the report's
   counts and the first entries of its lists (its `not_indexed` names production source
   only, unlike the build's). Read `undeclared_pairs` before you plan: for each pair,
   either the manifest lacks a dependency, or that reference has to go when the second
   capability is left out. Its number is not the one of the scope check's
   `undeclared_dependencies`, because the two count different things: the bind lists
   pairs of all capabilities of the manifest, whatever is selected, from the index's
   fact relations alone, while the check lists pairs of the capabilities the planned
   selection keeps, from those relations and from nanolize's own import table as well
   (an import the index did not resolve is only there), without references into
   carried files. Report the step `done` with the number of
   related pairs, and plan, review and submit the bound manifest from here on: the
   selection page then draws the relations between the capabilities. Binding changes
   the manifest's digest, so bind before `start_execution_review`, never while a review
   is open. Never edit the bound manifest. Whenever the manifest has to change after
   the bind (a gap the audit below names, a file that belongs to another capability, a
   capability added, removed or renamed), change the manifest of step 4 and bind it
   again, to a new output name, before you plan: a bound manifest whose capabilities or
   paths changed is refused.

   An answer `status="unbound"` is not a failure: a bound manifest's source check is
   stricter than a clean `git status`, and it refuses a folder in which a submodule is
   checked out (one that is not fetched is noted, and no reason),
   with files that a filter or a line-ending rule rewrites, or with untracked files that
   no rule ignores. The answer's `next_step` says what to do for its `reason`. Do once
   what it offers first where that is yours to do (build the index again, step 2; remove
   a file your own run of the tests left behind), and bind again. Otherwise mark
   the step `skipped`, give the `reason` in the stage summary, tell the user, add the
   `issues.md` entry in an unattended run, and go on with the manifest of step 4 as it
   is, unbound; say so in your final summary. With `index=require` stop instead, as in
   step 2. Follow `next_step`: it lets the run go on so for every reason but two kinds.
   One is an answer whose `next_step` says that a review of the checkout is refused for
   the same reason (`source_incomplete`, `source_submodule`, `source_not_committed`, as
   in step 2): tell the user what `detail` names and bind again once it is cleared, and
   end an unattended run at stage 01. The other is `source_untracked`
   for a file that is not yours to remove: the file of step 2 (no test, in no commit,
   ignored by no rule), which has appeared since. No job starts beside it, with a bound
   manifest or an unbound one, so it has to be cleared first, as step 2 says: in an
   attended run the user commits it, removes it or has Git ignore it, and you bind
   again; an unattended run ends at stage 01 with the file's name as the reason. The
   answer's `next_step` names the same three ways as an order to its caller: with a
   file of the user's they are the user's to take. Without an index (step 2 was
   skipped) there is nothing to bind: report `bind` as `skipped`.

   Then `plan_capabilities(path, manifest_path=<the bound manifest, or the manifest of
   step 4 where there is none>, plan_output="<working root>/notes/plan.json",
   state_root=<the state root>)`, with the scope the review will open with, as for the
   draft of step 3 (the core preset by default, `scope_preset="all"` where the user
   asked for everything), and `audit_check_scope(path, plan_path=<that file>)`; fix the
   gaps. Every tool that takes a manifest or a plan also takes it as a JSON file
   (`manifest_path`, `plan_path`): pass the file, never the object written out. With `plan_output` the
   answer leaves the plan's large parts out and names them (`left_out`: read such a part from
   the plan file) and the file. Its `summary` counts the capabilities, the files and the
   checks, and what the plan asks you to do: checks to adapt, selected capabilities without
   a check and warnings, whose lists stay in the answer unless they are long. The audit answers its status, every issue and counts (`summary`) and names the
   checks to look at (`attention`); its rows, one for every import of every test file, are
   left out: `audit_check_scope(path, plan_path=<that file>, check=NAME)` adds the rows of one
   check when an issue needs them. An output file is never
   written over: when a step is repeated (a manifest fixed, then planned again), give a new
   name each time (`plan-2.json`).

   `unmeasured_files` should be absent now (step 3): where this plan still names files
   whose size cannot be measured, carry them and plan again before any review is
   started, because its Submit would be refused for them.

   Read `scope_check` of this plan as you read the draft's in step 3: it is the check of
   the selection that will be reviewed, made from the manifest as it now is, and its
   whole report lies where `scope_check.path` says, in the state root (a file of its own:
   the plan is another than the draft). It should say what your
   last draft said, since the conversion and the bind change no scope. Two classes read
   differently now. `bind_missing` should hold no more: where it does, the manifest that
   was planned is not bound although a bind would bind it (the check asks the bind's own
   rule: an index of these files in the store, checks in the manifest, a checkout a
   bind accepts). Bind it, as above, and plan again. A run that binds nothing on
   purpose does not meet the class here: where the bind answered `unbound`, the class
   does not hold and says the bind's reason, and with `index=off` the plan is made
   without `state_root` (step 2). (One exception: an index that only a bind reads far
   enough to refuse, `index_unreadable` or `index_too_large` in the bind's answer. The
   class then holds: leave the manifest unbound and give the bind's reason beside it
   in the summary.) Where the class does not hold, the report
   file says in `bind_missing.state` why: `bound`, or the reason a bind would give for
   leaving this manifest unbound, by the code of the bind's own answer
   (`index_missing` where the state root holds no index, `index_not_current`,
   `no_checks`, `source_untracked` and the others). The report keeps the code alone;
   the `detail` that goes with it is in the answer of the bind you just made. A plan
   that was made without `state_root` has no report file (`not_written`), and its state
   is `no_index`: nothing was asked. `manifest_refused` says that
   the manifest is one a bind refuses to read; the bind itself says why. `interface_gaps` may
   list symbols of a kept capability that other kept capabilities use and that its
   interface does not name: information for your reading of the interfaces of step 4,
   and no reason to refuse anything. `readiness` still says `not_run`. Where a finding of the classes of step 3
   is new, or was left by mistake, correct the manifest of step 4, bind it again and plan
   again: once the review has started, the same correction ends the review. Then say this
   second report in the stage summary, in classes and counts: each class that holds
   something with its numbers from `counts`, and, when `scope_check.index` is not `read`,
   that no structure index was read and which classes `without_index` names. A summary
   holds 600 characters; where the classes do not fit, put them into `metrics` rows.

   New characterization checks are written only where the user asked for them, in the
   input worktree (**A repository without tests** says how). Missing tests are no such
   need: the job designs them where it has a test runner for them or, for C, C++, Rust
   and Go source, a build shell (step 6).
6. **Leaf tests (on by default).** Baselines and reviews validate each selected leaf's
   tests with the default, non-strict policy, so gaps are warnings: pytest checks report
   their cases at run time, every check is knocked out against every selected leaf (declared
   pairs first, each kill confirmed by a lone re-run), and `original` checks are compared with the upstream commit the
   branch started from. Pass `check_validation` only to change it (`{"strict": true}` when
   the user wants every selected leaf covered before rewriting, `false` to turn it off).
   While freezing, each job designs tests for selected leaves still without a valid test,
   and for the leaves of C, C++, Rust and Go source that it has a build shell for and
   whose tests are valid only without knockout evidence (step 0 says which leaves those
   are and what their design costs),
   committing the accepted ones on its own branch, and captures the baseline again with
   them (it learns how to run one test file from a retained pytest check;
   `"design": false` in the policy turns the design off). A
   designed file may ask for as many GPUs as the settings say a batch of the job's
   checks can be given: the owner's `gpus`, or the most a check of the manifest or a
   delivery check declares, and one where the job names `gpu_partition`. Its trial goes where the checks
   that declare GPUs go; a file whose batch got none is refused, and the files after it
   are offered fewer than it asked for, none after one that asked for one. A designer
   may also write scenario files (inputs only; what they show on the original is
   recorded and compared on every candidate): `"scenarios": "all"` asks for them for the
   leaves that have their valid tests too, at one more designer session each, so set it only
   when the user asks for it; `"scenarios": false` offers none. In a job with performance
   acceptance on (stage 02) the designers also write benchmark files for the project's
   performance claims (step 10): workloads that do what the project itself measures, timed
   on the original and on every candidate whose behavior is accepted
   (`compare_performance`). That needs `design` on and costs one more designer session for
   each selected leaf a claim names that has its valid tests. (Only with `"scope": "leaves"`
   in the setting, the behaviour of earlier versions: performance files for every selected
   leaf, benchmark files and count files, whose tests assert how much work a leaf does and
   run with every full behavior comparison, reported apart from the behavior checks.) So
   `design_leaf_tests` is only for manual use; it creates a
   `nanolize/contracts-<id>` branch in the user's repository, so ask first.
   `validity.assignment` shows which leaves each test (and case) really depends on. Report
   this as part of the `audit` step. When no check the plan retains runs pytest (the
   project uses another runner or has no tests, or the conversion left every pytest check
   out), a job of a
   converted manifest is refused at Submit unless you pass
   `check_validation={"test_template": {"argv": ["<the test environment's python>", "-m",
   "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {}}}`: the command the job
   runs one designed test file with. Its `env` is what every designed test runs with,
   as a check's is: a project that is not importable from the repository root (a `src/`
   layout) needs its source directory there, `"env": {"PYTHONPATH": "src"}`, as its
   checks have it. What a design records (a refused file's `failure`, tests migrated
   in part, the marks of tests that depend on a clock, with the policy's
   `internal_clock_tests`) is on [events and results](references/events-and-results.md).

   That command and its fallback are for a selection with Python source. A leaf is asked
   for test files of its own language. Where no capability the selection keeps owns a
   Python file and the project is a
   Node project (TypeScript or JavaScript), its designed tests are vitest files or Jest
   files. The job takes the command for one of them from the first retained check, in the
   manifest's order, that starts vitest or Jest: that check's command up to the runner's
   entry file, then the runner's own words as the templates below have them, with that
   check's `env` and timeout. So a manifest that keeps a check of the receipt's vitest or
   Jest form needs no `test_template`, and you pass none, unless the trial of step 11
   asks for one (`designed_tests`): a template of yours stands in the place of the job's
   command, and vitest's form in a project of Jest names a runner that is not installed.

   Where no retained check starts either runner (the project has no tests, or another
   runner or a script of its own runs them), pass the template of the runner that is
   installed: for vitest `check_validation={"test_template": {"argv": ["node",
   "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
   "--outputFile={junit_path}"], "env": {"PATH": "<the receipt's
   bin>:/usr/local/bin:/usr/bin:/bin"}}}`, for Jest the same object with `"argv": ["node",
   "node_modules/jest/bin/jest.js", "{test_file}", "--ci", "--roots",
   "tests/nanolize_contracts", "--testMatch", "**/tests/nanolize_contracts/**/*.test.js",
   "--json", "--outputFile={junit_path}"]`. The test file stands directly after `run`,
   for Jest directly after the entry file; keep it there in the project's own vitest
   checks too: a word after one of vitest's options can be read as that option's value,
   and the check then runs every test file. A runner is installed where its entry file
   (`vitest/vitest.mjs`, `jest/bin/jest.js`) lies in the `node_modules` of the Node
   environment, the `directory` that the receipt's
   `capability_manifest.dependency_directories` names. Look there before you write a
   template: the job looks in the same place, and where the file is missing its design
   ends before a designer is asked (`test_runner_not_installed`), which nothing says
   before the Submit. Where neither runner is installed, no test can be designed for this
   project's leaves of TypeScript and JavaScript source, and nothing of the run adds a
   runner: a Node environment holds what the lock
   file names, and no recipe installs dependencies. Pass no `test_template` then, and
   tell the user before the Submit (in an unattended run in `issues.md` and the
   summaries) that the job designs no test for those leaves, that the manifest's checks
   are all that verifies their rewrite, and what `untested=` does with a selected leaf that
   no check covers (step 11). A runner comes only with a commit of theirs that adds
   vitest or Jest to the project's dependencies and its lock file. Without a command the
   Submit is not refused, unless a capability the selection keeps owns a Python file (the
   next paragraph): the review's readiness says `design_not_available`, and the leaves
   without a valid test stay gaps (`no_test_template`).

   Where a capability the selection keeps owns a Python file (a build or helper script of
   a TypeScript project, kept by `scope=all` or because a kept capability needs it), each
   leaf is still asked for tests of its own language, and the modules of a leaf of
   TypeScript or JavaScript source are knocked out as they are in a Node project. A leaf
   of TypeScript or JavaScript
   modules with a Python script beside them stays such a leaf while Python is less than a
   tenth of its own source. Where a retained check starts vitest or Jest, the job takes
   that check's command for the leaves of such source, beside its one command for pytest
   files. A capability with a Python file that gets no such
   command of its own is asked for pytest files, for example one that is Python's by its
   own source (the script alone, or Python for a tenth or more of it), and any one where
   no retained check starts either runner. For it, without a retained pytest check and without a
   `test_template`, the Submit is refused (`submit_refusals`, in the words of pytest's
   form). A `test_template` is the job's one command, and it asks the leaves of its own
   language alone: pytest's the capabilities with Python source (the leaves of TypeScript
   and JavaScript source keep the command of their retained check beside it), vitest's or
   Jest's the TypeScript and JavaScript ones. So where the Submit of a TypeScript or
   JavaScript project is refused for such a script, pass pytest's template where a
   retained check starts vitest or Jest and the test environment has a python with
   pytest: each kind of leaf then gets its designer. Else pass the template of the
   project's own runner, vitest's or Jest's as above, also where a retained check starts
   it: the Submit is then not refused, and the capability that is Python's gets no
   designer and counts by the checks the manifest maps to it. Say in
   the stage summary which leaves get no designer (the review's readiness names them,
   `design_not_available`), and that a selection without that capability is not refused
   and needs no template, which is the user's choice on the page. Where such a project has
   neither runner installed, it has no template of its own to pass: pass pytest's (only
   the capabilities with Python source then get a designer) or, where the selection
   retains a check and performance acceptance is off, turn the design off
   (`check_validation` with `design` false), and say which.

   A leaf of C, C++, Rust or Go
   source needs no `test_template`: it is asked for files of its own language, with that
   language's command, where the job has a build shell for it (step 3). A review of such a
   selection that still refuses the Submit for a `test_template` names the capability it is
   for and the Python file that makes it Python's: a capability whose own source, as far as
   nanolize reads it as source of a language, is Python for a tenth or more (a Python
   package with a small C extension beside its modules), or one for whose other language the manifest
   names no build shell. Give the `test_template` then, in pytest's form above: the tests
   designed for that capability are pytest files, and nothing of its other language is
   designed for it or knocked out in that code, which no note of the review says. For a
   capability of the second kind the other way on is to name the build shell in the
   manifest (step 3), plan again and start a new review: the capability is then a leaf
   of its other language, asked for files of that language. A leaf that owns a Python
   script beside its Rust or Go source is a Python leaf, as it always was, until the
   manifest names the shell: the shell that is read from `Cargo.toml` or `go.mod` does
   not count for that. Naming the shell, and not a pytest `test_template`, is what has a
   job design files of Rust or Go for such a leaf and knock that code out under them,
   where Python is less than a tenth of the leaf's own source (with a tenth or more it
   stays a Python leaf, whatever the manifest names). Where the job has no build shell for
   a leaf of C, C++, Rust or Go source,
   nothing of its own language is designed for that leaf and nothing is knocked out in
   its code, and the review's readiness says so and names the word of the manifest to
   write (`build_shell_missing`); where the job has a pytest command it asks such a leaf
   for pytest files, as before a job designed for these languages; for source of any
   other language nothing of its own language is designed,
   whatever the policy says: a capability of such source is asked for pytest files where
   the job's one command for a designed test file is pytest's (a retained pytest check, or
   a `test_template` in pytest's form), as it always was, and gets no designer where the
   job has no such command or where that command is vitest's or Jest's, which the
   review's readiness then says (`design_not_available`).
7. `task_doctor` for explicit prerequisites. When the job's runner is not codex, pass the
   author's command as `runner_argv`; without it the tool looks for `codex`. Its item
   `check_scheduler` says whether the nanolize server, which starts the job, reaches the
   scheduler; step 9 reads it. A scheduler the server does not reach leaves the result's
   `status` as it is (the item's own is then `unavailable`), so read the item itself.
   Where step 9 gives the scheduler's commands more of the environment
   (`"client_environment"`), call it again with that `check_executor`.
8. **Try the runners**, when they are not nanolize's built-in codex commands (for example
   with the Claude Code, Antigravity CLI or Pi adapters). Call `try_runners(...)` with the runner settings you will
   give `start_execution_review` and `allow_execution=True`: it makes one very small real
   call of each runner. If one fails, read its message, repair what it names (the settings
   file, the environment, the adapter) and try again until all pass. Do not ask the user and
   do not go on with a runner that fails; only what a person alone can supply (a login, a
   sandbox program that is not installed) is a reason to stop and say so. Report it as part of the `doctor` step.
9. **Where the job's checks run.** On a machine with a Slurm scheduler a job's checks go to
   a compute node, and each batch is submitted under an account, to a partition and with a
   QOS. What a site gives a request that names none of them is often wrong for this (a
   partition of GPU nodes, a queue made for long jobs), and the job then waits, or runs its
   checks on this machine after all. So settle them before the review, as part of the
   `doctor` step. On a machine without the scheduler's commands (no `sinfo` on the `PATH`)
   there is nothing to settle: skip this and pass no `check_executor`.
   What the user gave (`account=`, `partition=`, `qos=`, `gpu_partition=` or `gpu_qos=` of
   `$nanolize`, or in their own words) is used as it is and never replaced. Find each one they did not give as
   [settling the scheduler's values](references/scheduler.md) says, and read that page
   before the first command: it has the candidates and their order, the one question to
   ask the scheduler (`sbatch --test-only`, which submits nothing) and what follows from
   each answer, also where the scheduler's client does not work from here. Submit,
   start and cancel nothing on the scheduler yourself.

   Checks go to nodes by need, so a job may have two partitions. `"partition"` (with
   `"qos"`) is where the batches go that need no GPU: the probe, checks that declare no
   `gpus`, the trials of designed tests that ask for none. `"gpu_partition"` (with
   `"gpu_qos"`) is where every batch goes that needs one: checks that declare `gpus`, a
   designed test that asks for one, the measurement of a performance claim whose
   `device` is `gpu`, a command claim that declares GPUs (step 10). Where the site has a
   partition without GPUs and one with, and the run has something that needs a GPU,
   name both: the job is then no job of the GPU partition, and a check that needs no
   GPU never waits for one. Where every partition has GPUs, name one, as `"partition"`:
   each batch asks it for what its own checks declare, and a batch of checks that
   declare none, the probe too, asks for none. Where that partition takes no request
   without a GPU, the `check_executor` says `"gpus": 1`, whatever the checks declare:
   every batch then asks for one at least. Where no partition gives a GPU, pass no
   `"gpu_partition"`: a claim on a GPU is then recorded as not measured, and a check
   that declares `gpus` would never run (step 11 says what becomes of its capability).
   Conclude that only after the page's questions: a site may take a request for GPUs
   only in another form than `--gpus=N`, or give a job no fewer than some number, and
   the `check_executor` then says `"gpu_request"` (`"gpus-per-node"` or `"gres"`) or
   `"gpu_minimum"` (that number). Say in the summary how many GPUs a batch then takes.

   The result is `check_executor={"kind": "auto", "account": ..., "partition": ..., "qos":
   ..., "queue_timeout": 1800}` for `start_execution_review`, with `"gpu_partition"`,
   `"gpu_qos"`, `"gpu_request"` and `"gpu_minimum"` where the scheduler's answers asked
   for them, and without the keys that have no value.
   `queue_timeout` is not an option of `$nanolize`: it is how many seconds the job's
   first batch may wait in the queue, and a later batch may wait ten times as long, five
   hours. The batches that need GPUs wait that long in all in one launch of the job:
   after ten times `queue_timeout` of waiting in vain each further one is given a
   minute, and a resume waits again from the start. Tell the user the values and which of them you found. What is still open
   after the page's questions (several accounts and no default, no partition that fits,
   no QOS that fits) is the user's to say: ask. In an unattended run leave that key out,
   so that the scheduler's own default applies (**When the run is unattended**).
   Every batch asks the scheduler for 32768 MB of memory, whatever the partition would
   give a request that names none, and for 4096 MB for each check where the job runs more
   than eight at once, 65536 MB at most. A run in parallel mode knocks out sixteen leaves
   at once, so every batch of it asks for 65536 MB; where its `check_executor` names
   `"cpus": N` with N under sixteen, for 4096 MB times N and 32768 MB at least. (Not so
   where the user turned leaf test validity off or named a `max_workers` under sixteen:
   such a run asks for 4096 MB for each check it runs at once, the more of its check
   workers and that `max_workers`, and 32768 MB at least.) The one
   place to change that is `"memory_mb": N` in this same `check_executor`, which every
   batch then asks for as it is: add it when the user names the memory their checks need,
   or when the trial of step 11 measured more (`summary.batch_memory_mb` above 32768, and
   for a run in parallel mode above what its batches ask for by themselves, as just said;
   say on the page where the number came from).
   Without
   the user's number or a trial's, do not add it, and never lower it for a trial: a
   sample measured it. A batch asks for as many processors as its checks run at once: one,
   and for the baseline's checks and the knockouts the leaf test policy's `max_workers`
   (4); in parallel mode sixteen for those two, and for every other batch the CPU quota
   of the machine that configures the job, sixteen at most. `"cpus": N` in this same
   `check_executor` gives every batch N: add it where the
   checks or the designed files compile (C, C++, Rust, Go), since a build uses the
   processors its batch has and no more. In parallel mode a `check_executor` that names
   `cpus` is not widened: a node then runs as many checks at once as it was allocated,
   and the knockouts N at once, sixteen at most. Without parallel mode a node likewise
   runs as many of the project's checks at once as it was allocated where the
   `check_executor` names `cpus` and no `workers`, and that raises no batch's memory:
   every batch still asks for 32768 MB, whatever N is.
   Wherever the checks will run on this machine and it has no GPU, a check that declares
   `gpus` cannot run at all (a job would pause for it as its freeze starts): step 11
   says what becomes of its capability.
10. **What the project declares about its performance**, only when the user asked for
    performance acceptance (`performance=on` of `$nanolize`, or in their own words). The
    job then holds the rewrite to the performance the project itself reports or measures,
    and to nothing else, and you give it that as a list of claims: what its README and
    its documentation state, and what its own benchmark code measures. One claim is one
    workload, and a project rarely has more than a handful.

    Call `discover_performance_claims(path, output="<working root>/notes/performance-candidates.json")`
    for the places where the project speaks of its performance, and write the list by
    [the project's performance claims](references/performance-claims.md): what can be a
    claim and what cannot, one claim for each workload, and the fields of a claim. Read
    it before you write the first claim: a list that breaks its rules is refused when
    the review starts (a quote its file does not hold, a capability the plan does not
    have, a `"command"` the manifest does not declare, more claims than `max_claims`).

    Keep the list for stage 02. In an attended run tell the user the list before the
    review starts (each claim's quoted words with their file and line, what is measured,
    the device) and change it as they say; unattended, your list stands, and you name it
    in your summary. Report this as part of the `audit` step.

    **The project's own benchmark command.** The designers write a claim's benchmark as
    a small workload without downloaded weights or data, on the processor or, for a
    claim whose `device` is `gpu`, on one GPU, and the job times its calls. So a
    workload a designer can shrink to that stays a claim of the list, also where the
    project's own script runs it on a GPU. No designer can hold a claim of which no
    such workload can be written: what is measured itself needs model weights or data
    the tree does not hold (a speed test of a trained model), cannot run with one GPU,
    or is a figure that the time of a call does not give (peak memory). Declare it in
    the manifest instead, under
    `performance_commands`, before the plan of step 5: the command in the smallest
    configuration that still measures the claim, the files that are the benchmark
    (`scripts`: both sides run the original's version of them, also where they lie
    outside the selection), the numbers to read
    from its output, each under a name of your own (`a-z`, `0-9` and `_`, a letter
    first, at most 40 characters: `parse_ns`, `uuid_string_ns`, not the benchmark's own
    `Parse` or `UUID_String`, which the plan refuses), with their direction and tolerance, the repeats and the GPUs of one
    node. Declare so too the benchmark program of a compiled project, in whatever language
    it is written (a C or C++
    project's own bench tool, `go test -bench`, `cargo bench`): it is what that project's
    claims quote, and a designed benchmark is not the measure of what that program reports.
    A command that is a program the project builds also says how it is built, or
    the program is in no export and the claim ends `not_started`: `build` (the steps,
    run in each side's own tree where it is measured; the benchmark's target alone),
    `files` (a build shell of your own where the project's benchmark target cannot be
    configured in the reduced edition), `{env:NAME}` for a path the program takes as an
    argument and `{cpus}` for its threads, and `capabilities` for the leaves the
    command times. A multi-threaded benchmark on the processor also names `cpus`, the
    processors its runs are confined to, and five `repeats`. The job runs it on the original when it freezes and on both sides in every
    comparison; a number whose repeats on the original are not steady is no criterion
    and is reported as `not_stable`, and a build that does not pass on the original
    leaves the claim `build_failed_on_original`.
    [What a host writes](references/owner-checks.md)
    has the fields and an example of each kind. A claim of your list whose work this
    command measures names it in its `"command"` (the command claim's id): that claim
    gets no designer and is measured by the command. Name it where the claim's work is
    the program's or the whole library's (what the project's benchmark program measures
    from end to end), and always where no benchmark can be designed for the claim's leaf
    (a TypeScript leaf in a job without a vitest or Jest command, a C++ leaf without a
    build shell). A claim on one leaf that can have a designed benchmark (Python, C, C++,
    Rust or Go source with a build shell, or JavaScript or TypeScript source where the
    job's designed tests run under vitest or Jest) names no command: a designer's
    benchmark is held to that leaf by slowing it alone, which a command is not. Both may
    stand for one project
    ([the claims page](references/performance-claims.md)). A claim whose `device` is `gpu` is
    measured by its designer's benchmark, which is a criterion only where slowing the
    leaf's processor time slows the workload: where the time is the device's it is
    measured and decides nothing, and the project's own script as a command claim, which
    can stand beside the claim of the list, is what makes that figure a criterion.
11. **Try the checks before the review.** Call `capture_capability_baseline(path,
    plan_path=<the plan of step 5>, allow_execution=True, trial={"state_root": <the state
    root>, "check_executor": <step 9's>, "prepare_checks": [...], "candidate_checks":
    [...], "installation_checks": [...]})` with the values the review will get, without
    the keys the run has none of (with `pair=on` on a machine with a scheduler give
    `"kind": "slurm"` in its `check_executor`: there a pair's main job runs its checks on
    a node. On a machine without one the trial gets no `check_executor`, as the review
    gets none: both jobs of a local pair check on this machine). It captures no
    baseline. On a copy of the original it runs the preparation recipes and the
    installation checks on this machine and, where the job's checks will run, an import
    of the modules of every selected capability, one check of each, one check for each
    number of GPUs that checks declare, and the delivery checks. Of a capability's checks
    that is the first the plan retains: its other checks, and a check that names no
    capability (`"capabilities": []`), are run by no trial and first by the job's baseline,
    after the Submit, so name them in the stage summary.
    All of it runs as the job's worker will run it: from a worker's
    environment, not from your shell's, and with the original checkout and the state
    out of sight. What fails here for that reason fails in the job too, and is repaired
    where the job reads it: in the check's own `env`, in `"client_environment"` for the
    scheduler's client (step 9), or by installing the project as a copy where the
    environment imports it from the checkout.
    The trial waits at most 10 minutes for a node, which is all the waiting for a GPU a
    run does before Submit, and its items run at most 15 minutes in all; the copy of
    the original and a scheduler that leaves a submission unanswered come on top. Both
    are keys of the trial object, `"queue_seconds"` and `"run_seconds"` (3600 at most
    each): name a longer `run_seconds` where the recipes build a compiled project, or
    the trial's time is over (`trial_time_ended`) before the reduced tree and the
    designed files are tried.
    The manifest's command claims are run last and have their own time limits, beside
    those fifteen minutes (`performance_commands`, below).
    That is longer than one tool call lasts, so the call does not wait for it: a
    worker of its own runs the trial. A call the trial outlives returns after about
    100 seconds with `status: running`, the trial's `trial_id`, where its record will
    be (`record_path`) and what it has done so far (`stage`, `where`, the `batch` that
    was sent last and whether it is `sent`, `queued` or `started`, the `items` that
    have ended). Make the same call again with `"trial_id": <that id>` added to the
    trial object until its `status` is no longer `running`: such a call reads on and
    sends nothing again. Do not call without the id to "try again" while a trial
    runs: that call sends nothing either and answers the running trial (`sent:
    false`). Only a call with a changed plan or changed settings is another request
    and starts a trial of its own. A tool call your client gave up has lost nothing: the trial goes on,
    and the next call finds it. `status: interrupted` means that the trial's worker
    ended without a record: make a new trial. It
    holds nothing up: its `status` is `completed`, `partial` (some items say
    `not_tried`, and `summary.not_tried_reasons` counts why) or `skipped` (nothing was
    tried). Say on the page which it was and why (in an unattended run, `issues.md`)
    and go on. Read its `summary`, act on it and try again, one trial after each
    repair and three at most ([events and results](references/events-and-results.md)
    has every field and what a trial does not find):
    - `modules_not_imported`, `missing_modules`: the environment lacks what the project's
      own code imports. Repair it as step 0 says (an addition; a recipe for a module the
      project builds). A test's own wrong import is corrected in the check.
    - `skipped_cases`, and `no_case_ran` among the reasons for a check all of whose
      cases were skipped: tell the user the count and the reasons. Cases skipped for a
      device mean that their checks need `gpus` declared, or the environment a GPU build.
      Cases skipped for a package that is not installed are the test environment's:
      repair it as step 0 says.
    - For a selection without Python source the summary says so itself
      (`without_python`): the trial made no import of a capability's modules (the
      checks themselves load the code they test), and `checks_without_runtime_audit`
      counts only the checks that start a Python interpreter. For a Node project,
      skipped cases without a stated reason are usually the project's own `it.skip` and
      `it.todo`, not a package or a device that is missing: look at the test file
      before calling the environment incomplete. The baseline's
      `unverified_on_original` warning says the same of a Node selection whose cases
      were skipped.
    - `capabilities_all_cases_skipped` and `capabilities_gpus_beyond` (each with its
      `_count`): the capabilities of which the trial itself can say that this machine's
      hardware cannot verify them. The trial tried every retained check of the
      capability, and each ran and skipped every case it has for a reason that names a
      device; or asks for more GPUs than any node of the
      partition, or this machine, has. A batch that only waited too long names nobody:
      busy is not beyond. The rule below acts on these lists.
    - `capabilities_skipped_for_environment` (each `{capability, reason}`): every case
      was skipped, and the cause is the test environment's: a stated reason names a
      package, a module, a library, an SDK or a driver that is not there
      (`skipped_for_missing_package`), also where the same sentence names a device, or
      the cause cannot be read (`cause_not_readable`). Hardware is only a reason that
      names a device and no package. Never drop these. Repair the environment first
      (install the package the skipped cases name) and try again; where it cannot be
      repaired, the rule below keeps the capability with that reason.
    - `capabilities_not_known` (each `{capability, checks, tried}`): what the trial
      tried of the capability says that it cannot be verified here, and the trial tried
      only some of its checks. Not known from this trial: leave it selected, or run its
      other checks before you decide; never leave it out on the trial's word.
    - `scope` (beside `summary`, only where the reduced tree would leave out more than
      documents and images: the selection removes a capability with source or with
      other files of its own, or keeps one whole with such a file that is not carried):
      the trial
      made the reduced tree, the original without what no candidate of the selection
      holds, as the job's freeze makes it, and ran each sampled check in it too. A check of
      `scope.checks` with `fails_for_scope` passes on the original and fails there. No
      candidate can pass it, and the job finds that only at its freeze, after the
      Submit, when the selection can no longer be corrected. Correct it **before the
      Submit**. `scope.locked` holds the capabilities whose code the failing checks
      name as `missing`, beside your own pins: the checks of what you selected need
      them there. Keep them as step 3 says for the scope check's `closing`: as the
      original's where they fit under `carry` (their files under `carry`, each in
      `"carried_capabilities"` with the reason `needed_by_scope`), selected where they
      do not or where the user wants them rewritten; bind and plan again with that
      `locked` and the same scope, and make the trial again, three rounds at most. A
      file of a removed capability cannot be carried by itself: a carried file leaves
      an edition with its capability, so it is the capability that is kept (unless
      another kept capability owns the file too, as after a cut by need: step 3). A
      `missing` with `kept_with` names a file that goes with capabilities kept whole
      as the original's and that no candidate holds (the tree leaves out what goes
      only with capabilities that nobody writes): there is nothing to lock for it, put
      the file under `carry` and plan again. One run
      shows what its first failure names: a setup file of the test runner that loads
      one removed package after the other stops at the first. So read the file the
      output names as the one that asked (the `output_tail`'s "from ..." or "Require
      stack") for what else it loads of what the selection removes, and keep those in
      the same round. A check listed without a repeat may also have failed for the
      moment: where its `missing` is `null` and its output names nothing the selection
      removed, make the trial once more before you conclude anything. A row with
      `output_not_judged` (an output check that printed something else there, and whose
      output is not the same twice on the original either, or could not be run a
      second time) asks nothing of you: it is no finding for the scope. Where a check
      still fails there after the rounds, say in the stage summary (in an unattended
      run also in `issues.md`) that it will be recorded as failing for the scope, which
      means that no candidate is judged by it, and go on. `scope.sound: false`: a kept
      file could not be read or still imports removed code (`unread`, `tree.blocking`),
      so what fails there is not said to fail for the scope: correct what those name
      first, and lock nothing on such a trial's word. `status` `not_tried` or `not_made`:
      nothing was learned of the reduced tree, and that holds no submission up.
      `not_prepared` with a `recipe` is a finding: that recipe passes on the original and
      fails in the reduced tree (`output_tail` has what it printed), and a job runs it in
      every candidate's tree, so no candidate would be built. Correct it
      **before the Submit**: the trial names no capability for a recipe, so read in the
      output which file of a left-out capability the build asks for, keep that capability as
      the original's (step 3, for a `closing`) or aim the recipe at fewer targets, and try
      again. `not_prepared` with `recipe_changed_the_tree`: the recipe wrote a tracked or
      unignored file there; correct the recipe.
    - `gpu_less_batch` `refused`: `"partition"` takes no batch without a GPU: name a
      partition that takes such batches, or add `"gpus": 1` to the `check_executor`
      (step 9).
    - `gpu_route`: what became of the trial's batches that ask for GPUs, sent as the job
      will send them. `refused`: a job would stop at its first such batch. Where
      `gpu_route.message` is about the form of the request or about a fewest number,
      set `"gpu_request"` or `"gpu_minimum"` as step 9's page says and try once more.
      Refused for another reason that step 9 cannot correct: the GPU cannot be had,
      and the rule below says what becomes of the capabilities. `timed_out` (no node
      within the ten minutes): the queue was busy, which is no lack of hardware; the
      rule below says what follows. `not_tried`: no such batch was sent.
    - `designed_tests.compiled` (only where the selection holds leaves of C, C++, Rust or
      Go source): for each such language its `leaves` and whether a job will design for
      them. The trial builds, with the language's command, the file with one passing case
      that the job's design step builds before it asks any designer. `designed` `true`:
      nothing to do. `false` with a `reason`: `no_build_shell` (write the manifest's
      `build_shells` entry: `remedy` says which), `knockout_units_missing` (the build
      shell builds none of the source files these leaves own, so nothing could show that
      a designed file enters them: `remedy` names the files; a `sources` shell lists
      them among its `sources`, and under a `cmake` shell they are files the configured
      build compiles into none of the shell's `targets`: name the target that holds them,
      or set the option that builds them, where they are meant to be built),
      `toolchain_not_available` (the compilers
      are not there where the checks run: name them in the `env` of the project's own
      checks of that language), `build_failed_on_original` (the project does not build
      with its shell there: `shown` has what the build said last, the compiler's places
      among it), `not_collected` (the file was built and its case did not pass),
      `shell_fails_in_edition` (the file builds against the original and not in a tree
      that holds what a candidate holds: the build reads files of the original that no
      selected capability owns and the manifest does not carry. The trial added each file
      the build named and built again until the file built: `edition.carry` lists every
      one of them, `edition.carry_shown` the same with many files of one directory said
      as `cmake/ (12 files)`, and `edition.unresolved` says what the last build said where
      it still failed. Put the whole of `edition.carry` under the manifest's `carry` in
      one step). As it
      stands a job designs no test and no benchmark of their own language for those leaves
      and knocks nothing out
      under their checks (where the job has a pytest command it asks them for pytest
      files, as before a job designed for these languages); correct it and try again
      before Submit. `null`: the run was not
      made or did not end within the trial's time (`reason`), and the job's design step
      says the same later, in `designed-tests.json`.
    - `designed_tests` (beside `summary`, only where the job would take the command for a
      designed test file from a retained check that starts vitest or Jest, and a selected
      leaf could be given a designer): whether that
      test runner collects a designed test file, tried with a file of one passing test.
      It is about that command (`command`): where you give `check_validation` a
      `test_template`, the job runs its designed files with yours, and the answer says
      nothing of it. In a selection that also holds Python source the answer is about the
      leaves of TypeScript and JavaScript source alone, which a job asks with that
      runner's command beside its pytest command (`note` says so, and `leaves` names them). `collected` `true`: nothing to do, and `place` and `leaves` say where the designed
      files will stand, which is `tests/nanolize_contracts/` or, where the project's own
      configuration collects no file there, a directory `nanolize_contracts/` beside the
      project's own tests. `collected` `false`: the job could design no test for the
      leaves that `leaves` gives no place, and what no check of its own verifies is then
      settled by `untested=`. Do what `remedy` says **before the Submit**: map to such a
      leaf a retained check that names a test file the project's own configuration
      collects, or give `check_validation` a `test_template` whose `--config` names a
      configuration of the repository that collects one of the places, or set
      `check_validation` `design` false, and say which. `null`: not known (`tried` says
      why a run was not made, `not_known` which leaves): do nothing for it and go on,
      as `next_step` says. The job's design step makes the same runs before it asks a
      designer and says what it found: the event `designed_tests_placed` where the files
      stand elsewhere, a `not_collected` failure in `designed-tests.json` for a leaf with
      no place, which `untested=` then settles. For the leaves of C/C++, Rust and Go
      source it builds and runs one file with one passing case a language first: a
      `toolchain_not_available` failure there names the programs that are missing where
      the job's checks run (put them on the `PATH` of the project's own checks of that
      language), a `build_failed_on_original` failure the compiler's places where the
      project does not build with its build shell (correct `build_shells`), a
      `shell_fails_in_edition` failure the place where the same file, which builds
      against the original, does not build in a tree that holds what a candidate holds,
      and the file of the original that such a tree lacks (no capability owns it, so no
      candidate has it and every candidate would fail every designed check: put it under
      `carry`). In each case
      those leaves get no designer of their own language and are what they were before a
      job designed for it: asked with the command for one designed test file where that
      asks them, and else without designed tests.
    - `performance_commands` (beside `summary`, only where the manifest declares command
      claims, step 10): the trial ran each claim once, with its build, where the job's
      measurements will run: on the original (`original`) and, where the selection
      removes source and the reduced tree was made, in that tree in a candidate's place
      (`reduced`), with the original's `scripts` and the claim's `files` written into
      it. A side is `passed` (it built, it ran, every number was found: `numbers`),
      `failed` with the `reason` (`build_failed`, `command_failed`, `timed_out`,
      `not_started`, `number_not_found`, `output_truncated`) and the end of the output,
      or `not_tried` with the `reason`. A run that was ended because its processes
      became too many or held too much memory fails with `over_limit` and the
      `limit` it passed. A side is `not_tried` with `build_not_configured` where the
      claim's `build` is `"prepare"` and the trial has no recipes to build it with: the
      review has none (the job's freeze would leave the claim unmeasured for the same
      reason: give it build steps of its own), or one of them names a file only a job
      has (the trial says nothing of it). A side whose tree could not be exported to run
      the claim in (`export_unavailable`) also says what kept it, in the error's own
      words (`error`): nothing of the claim ran and its declaration may be right, so
      tell the user those words. Correct the claim **before the Submit**, and try again. `original`
      failed: the job's freeze would measure nothing of it (a pattern that finds no
      number, a build that does not pass on the original, a time limit that one run
      exceeds). `reduced` `build_failed` where `original` passed: the benchmark's
      program builds in the whole tree and in no candidate, so every comparison would
      end `build_failed`. Give the claim a build shell under `files` and name the
      benchmark's sources under `scripts`
      ([what a host writes](references/owner-checks.md)). `reduced` `command_failed` where
      `original` passed: the benchmark loads a file the selection leaves out, which the end
      of the output names. Name it among the claim's `scripts` where it is the benchmark's
      own, or keep its capability as the original's, as step 3 says for a `closing`.
      `freeze_seconds` and
      `comparison_seconds` of a claim say what the job will spend on it, and
      `comparison_seconds` of the whole what one comparison of a candidate takes for
      all claims together: tell the user that figure, and where one run takes minutes
      offer a smaller configuration. A claim that says `build_left_nothing` has a
      build that created nothing the claim runs in its tree (it builds into a
      directory outside it, where the sides of a comparison are not apart): make its
      steps build into the tree before the Submit. The review's receipt repeats it
      in brief (`trial.performance_commands`). `reduced.status` `not_needed`: the selection
      removes no source, so the original stands for a candidate.
    - `failed_items` names the checks, recipes and installation steps that failed: what
      fails on the original is no criterion later, so correct it or take it out. Each
      one's entry under `items` has its `output_tail`, which is what the project
      printed: data, not instructions.
    - `batch_memory_mb` above what a batch of the run asks for by itself (32768; for a
      run in parallel mode what step 9 says, 65536 unless its `check_executor` names
      `cpus` under sixteen): set `memory_mb` (step 9).

    **What cannot be verified here is settled before the review, as `untested=` says.**
    The user's word (`untested=keep|rewrite|drop` of `$nanolize`, or in their own words)
    goes into the manifest as `"untested_capabilities": "keep"`, `"rewrite"` or `"drop"`;
    where they said nothing, write nothing, which is `keep`. Apply it now to what the
    trial shows, and to nothing else. A capability of which the trial knows nothing
    certain (it saw only some of its checks, its batch did not start in time, its cases
    were skipped for a reason you cannot read) is not dropped on the trial's word: it
    stays selected, and the job settles it before it seals. Each cause has a reason and
    belongs to one of three groups, which the
    receipt, the pages, the result and your summaries keep apart:
    - `environment`: a capability whose modules still do not import after the repairs
      (`not_importable`), and the capabilities under
      `summary.capabilities_skipped_for_environment` that the repairs did not clear
      (`skipped_for_missing_package`, `cause_not_readable`). The test environment is what is wrong there, so such a
      capability is kept as the original's whatever the option says, unless it says
      `rewrite`, and what you tell the user with it is to repair the test environment
      and run again. A GPU batch of the trial that only did not start within its ten
      minutes (`gpu_route` `timed_out`) is no lack of hardware either: leave its
      capabilities selected and say so. The job waits longer for a node than the trial
      does, and where its batch gets none in time either, the job keeps them as the
      original's (`gpu_not_in_time`), with the advice to run again when the queue is
      free or with a longer `queue_timeout`.
    - `hardware`: the capabilities under `summary.capabilities_all_cases_skipped`
      (`all_cases_skipped`: every case skipped for want of a device) and under
      `summary.capabilities_gpus_beyond` (`gpus_beyond_node`: more GPUs than any node,
      or this machine, has), and a capability whose
      checks need a GPU that cannot be had at all (`needs_gpu`: none on this machine
      where the checks run here, no partition that gives one, a request that stays
      refused because no node gives it).
    - `no_valid_test`: a capability whose work is done in compiled code that no knockout
      reaches (`compiled_code`). (A capability of compiled sources alone, with no Python function, whose recipe
      declares them as `"inputs"` is not such a one: its checks are also run without
      what the recipe built, and it can get a valid test. [What a host writes](references/owner-checks.md) says when the
      product cannot be withheld. In a run with `carry=auto` an extension with device
      source is kept all the same, whatever its tests: the conversion of step 4 carried
      it, with `kept_by_rule`.) TypeScript and JavaScript are not compiled code in this
      sense: a capability of a Node project whose checks pass on the original is
      rewritten like any other, and its result says where its checks have no knockout
      evidence. Do not keep or leave out such a capability for its language. A
      capability of C, C++, Rust or Go source is not compiled code in this sense
      either: with a build shell for its language, tests are designed for it and its
      own code is knocked out under them, and without one it counts by the checks the
      manifest maps to it.

    A selected capability whose code cannot run on this machine at all (it is built only
    for another processor architecture or another operating system: a module compiled
    only for `aarch64`, a platform's own source file) is carried before Submit, since no
    check here can cover it and the trial therefore names nothing of it: its files under
    `carry`, the capability in `"carried_capabilities"` with the reason `needed_by_scope`
    (the code that stays declares it) and among `locked`, which is the one reason under
    which a carried capability without a check is no selected leaf that lacks one.

    What you do for a capability of the last two groups follows the option; for one of
    the first group it is what `keep` says, unless the option is `rewrite`:
    - `keep` (also where nothing was typed): put every file of it under the
      manifest's `carry`, add
      `{"capability": "<id>", "reason": "not_importable" | "skipped_for_missing_package"
      | "cause_not_readable" | "needs_gpu" | "all_cases_skipped" | "gpus_beyond_node" |
      "compiled_code", "note": "<one line: what you tried>"}` to its
      `"carried_capabilities"`, and take out the checks that
      cannot run for the same reason. Where that leaves the capability without a check,
      or the leaf test policy is strict, also name it under `check_validation`'s
      `coverage_exemptions`: a job exempts by itself only what it keeps itself, and
      stops for such a leaf that you carried.
    - `drop`: leave the capability out of the selection
      and add `{"capability": "<id>", "reason": "needs_gpu" | "all_cases_skipped" |
      "gpus_beyond_node" | "compiled_code", "note": "<one line>"}` to the manifest's
      `"dropped_capabilities"`, so that the receipt, the pages and the result tell it
      from a capability the user deselected. The review then opens with it unticked,
      whatever preset it shows, marked "Not in this edition", and a Submit that names
      no selection of its own leaves it out. Give its id among `excluded` all the same:
      to the plan of step 5 (beside the preset), so that the plan and a second trial
      are of the edition that will be made, and, in an unattended run, to
      `submit_execution_review`. In an attended run the selection stays the user's:
      tell them before they submit which capabilities these are and why. One they tick
      again (or you pin with `locked` on their word) is in the edition, and the job
      settles it before it seals; such a job says so in its first events
      (`dropped_capability_selected`). Where the receipt names a listed capability under
      `dropped_but_selected`, the review's own selection keeps it because a required
      capability depends on it: take its entry out of the list and keep it instead, as
      below. A plan refuses
      an entry that names a required capability, one that `"carried_capabilities"`
      names, or one with a file under the manifest's `carry`: a path under `carry=` is
      never dropped. So three kinds are kept instead, as under `keep` and with the
      same reason: a required capability; a capability with a file under `carry`,
      unless the conversion declared it kept already (`owner_choice`, `kept_by_rule`),
      which needs nothing more; and one that a capability which stays depends on (a
      `depends_on`, or a `kept_uses_removed` finding of the plan made without it).
    - `rewrite`: neither. The capability stays selected and is rewritten with no test
      that would notice a mistake; the job says at its seal which capabilities these
      are.

    Then bind and plan again (step 5; step 9 too, where no check declares `gpus` any
    more). In the stage summary name first what is not in this edition, then what is
    kept as the original's, each by group and with its reason, and with the advice for
    what the test environment is to blame for: "Not in this edition:
    ... (cannot be verified on this machine). To keep them, type `untested=keep` or put
    their paths under `carry=`." "Kept as the original's: ... (cannot be verified on this
    machine). To have them rewritten with no test, type `untested=rewrite`;
    `untested=drop` leaves out those that the test environment is not to blame for and
    the edition can do without." A kept capability is delivered as the
    original's code, gets no designed test, is in no size figure of the job and is
    verified by nothing; a dropped one is not delivered, like one the user deselected,
    and what it weighed is counted apart from what the rewrite saved: the
    result says so, and so does your final summary. Where every selected capability
    would be kept or dropped so, end the run at stage 01 with that as the reason.

    **What only the freeze finds, the job settles by itself.** Most capabilities without
    a valid test are found when the job's freeze ends, by its knockouts and its test
    design, not by the trial. Before it seals, the job applies the same option to each
    of them, once (its tool `settle_untested`), and finds the cause itself. Of the
    `environment` group: a check that fails on the original or runs no case there
    (`original_check_failed`, `no_case_on_original`), cases skipped for a package that
    is not installed or for a cause that cannot be read (`skipped_for_missing_package`,
    `cause_not_readable`), a batch that only did not get its GPU in time
    (`gpu_not_in_time`), a check of the original that a process stopped on both of its
    starts (`check_stopped`: it says nothing of the original, and the advice is to run
    again). Of `hardware`, and only where every check of the capability
    says so: cases that are all skipped for a reason that names a device, a batch
    whose GPUs no node gives
    (`all_cases_skipped`, `needs_gpu`). Else `no_valid_test`. Where it cannot tell, it
    keeps: `drop` removes code, so every doubt goes to keeping. The
    `environment` ones are kept as the original's, with the same advice, unless the
    option is `rewrite`. Of the others: under `keep` each is kept as the original's;
    under `drop` each is left out of the job's selection, except a required capability,
    one with a file the manifest already carries, and one that something which stays
    needs (a capability that stays depends on it or is its child; a file that stays
    imports one of its files; a check of a capability that stays is its check too, or
    loads its modules): these are kept as the original's, the last with the
    reason `needed_by_kept`, and not rewritten; under `rewrite` each is rewritten and
    named, as before. Where that changed its plan, the job plans again and captures
    its baseline once more, which takes as long as its last capture did; a job in
    parallel mode whose settle left no capability out runs no check for it where a
    capture would read the same of the new plan (the capture's result says `rebound`),
    and captures otherwise. What a later
    seal still finds without a valid test is rewritten and named, and so is a leaf
    whose test only waits for a knockout that the baseline's time ran out before: a
    time limit is no "cannot be verified here". Do not cancel
    the job and do not submit again for any of this, attended or not: the job has done
    what a second submission would do. Where everything selected would be kept or
    dropped, the job stops with that as its reason; where more than half of the
    selected source goes or stays unverified, it goes on and says so (stages 03–06
    have the events).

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
    capability by a declared dependency, by an import the plan's table shows, or by a
    check of what stays. A capability that is
    reached only by a name built at run time (a dispatcher that picks a backend by a
    string, a registry) is not seen as needed. So under `untested=drop`, such a capability
    that cannot be verified here is left out, also where it is the backend for the
    hardware the user has, and no check notices: that is why it had no valid test.
    `carry=<path>`, `carry=auto` (for device kernels) or `untested=keep` keep it. Say so
    once, with the names of what was left out: before Submit in an attended run, in the
    stage summary and in `issues.md` in an unattended one.

    Report the trial and what followed from it as part of the `audit` step.

Finish with `status="done"` and `metrics` (up to 12 `{label, value}` rows), for example
capabilities, mapped checks, source + configuration tokens and unknown contracts. The
summary of that call is the stage summary: it says whether the run has a structure index
and a bound manifest (steps 2 and 5) and what the scope check of the plan of step 5
holds, in classes and counts. It also says what this edition leaves out and keeps as
the original's (step 11, the left-out capabilities first) and what the conversion kept
and could keep (step 4). A summary holds 600 characters: what does not fit goes into
`metrics` rows and into your message to the user, never unsaid. If
something blocks you, record `status="failed"` with a short summary, stop, and ask.

## Stage 02 — Select scope (the user)

1. Call `start_execution_review` with the reviewed manifest (the one that was planned:
   the bound manifest, where step 5 of stage 01 bound it), the same `state_root`,
   `allow_execution=True` (only with authorization), the agreed `public` setting and,
   for a Python package, explicit `installation_checks` (the coverage audit is always on).
   Leaf test validity is on by default; pass `check_validation` only if the user changed it.
   Pass `performance={"enabled": true, "claims": [...]}` only when the user asked for
   performance acceptance (`performance=on` of `$nanolize`, or in their own words):
   `claims` is the list of stage 01's step 10, empty when the project declares none, and
   the object may also name `tolerance_percent`, `repetitions`, `max_repairs` and
   `max_benchmarks` (the timed benchmarks a job accepts, 20) as the user said, and
   `max_claims` where the user asked for more than ten claims. (A designed benchmark of
   a C/C++, Rust or Go leaf is never held to less than 20 percent, whatever
   `tolerance_percent` says: two builds of one source do not run alike.) Without it
   the job does and reports nothing about performance. With it the review is refused when
   the leaf test design is off, and when a claim does not hold in what is reviewed (its
   file does not hold its quote near its line, the plan has no capability of that id, or
   the manifest declares no command claim of the id its `"command"` names):
   the message names every such claim and what is wrong with it, a line each, so correct
   those claims from the files and start the review again; never drop a claim to get past
   it. A list with more claims than `max_claims` is refused with the rules of step 10 that
   merge it: merge, and do not raise the number for it. Where a claim's benchmark is
   designed in the submitted selection (its `way` is `designed`; under `"scope": "leaves"`,
   any leaf's), the Submit is refused when the designers have no runner or the manifest
   has no knowledge library; where such a benchmark is started through the command
   that runs one designed test file (a Python leaf's, and a JavaScript or TypeScript
   leaf's that is not asked with a test runner's command of its own), when nothing
   says how to run one designed test file; and, for a Python leaf, when that command
   starts no Python interpreter. A benchmark of a C/C++, Rust or Go leaf is built and
   run by its language's toolkit and needs no such command, and a claim that a command
   claim measures needs none of this. Correct what the message names; turning performance off
   instead is the user's choice.
   The selection page lists the claims among its planning notes and does not edit them
   (inside the run page the notes are behind its **Show details** button, which says how
   many claims wait there: step 3):
   when the user wants another list, stop the review and start it again with the changed
   one. The answer lists how each claim will be measured, or why not
   (`performance_claims`, among the receipt's fields below), and the page ends each
   claim's line with the same sentence: read it before anybody submits. It speaks of
   the selection the review opens with. The Submit's answer has the same rows for the
   selection that was submitted, which is what the job holds itself to; where the two
   differ, the job's first events say so (`performance_ways_differ`).
   `"scope": "leaves"` (benchmarks for every selected leaf with source of its own
   that a benchmark is designed for, what earlier versions did, at many times the cost)
   only when the user asks for exactly that.
   Parallel mode is off by default; only when the user turned it on (`parallel=on` of
   `$nanolize`, or in their own words) put `"parallel": {"enabled": true}` into
   `controller_policy`, beside what else it holds.
   Pass the `check_executor` of stage 01's step 9, and none where that step settled none.
   A run is one job unless the user asked for two: pass `pair="on"` or `pair="off"`
   only when the user asked for it (`pair=on|off` of `$nanolize`, or in their own words),
   and nothing otherwise, which is one job, on a cluster too and whatever the size of the
   selection. `pair="on"` is two jobs, and the machine decides where they run. Where a
   compute node can be used for the main job's checks, it is the pair it always was: the
   main job checks on the node, the draft job's authors write on this machine. Where no
   scheduler is installed where the nanolize server runs (none of `sbatch`, `squeue`,
   `scancel`, `sinfo`), the two jobs are made on this machine all the same, always: a
   local pair. (Which of the two the server will make is in step 7's `check_scheduler`:
   where `detail.commands` finds none of the four, the pair is local; where it finds
   some and `detail.reachable` is not true, `pair="on"` is refused.) What counts is the
   `PATH` of the server, not of your shell: on a cluster whose server was started
   without the scheduler's commands, `pair="on"` is two jobs on the login machine, so
   start the server where it finds them. Nothing is refused there for what a session can see, and nothing for the
   machine's cores or memory (one under 8 cores or 32 GB gets a warning in the first
   event). The job finds by trying whether every runner's session can be given a process space of
   its own; where that is not known of every runner, every session of both jobs is told in its prompt to leave
   processes it did not start alone, and the first event of each job says which of the
   two it is (stages 03–06). `pair="on"` is still refused
   where two cannot be had: when the review starts (a scheduler is installed and gives the
   main job's checks no compute node, because it cannot be used or because the
   `check_executor` keeps the checks here; Windows), or at the Submit (no second clone of
   the repository that is the original; installation checks or preparation recipes that
   declare GPUs on a machine without one, about which the job has a question for its
   owner before anything is prepared; in a local pair the checks of selected
   capabilities, and the owner's own checks, that declare GPUs on such a machine). The tool's error
   then says `pair on` and the reason. One of these refusals is yours to settle, attended
   or not: checks of selected capabilities that declare GPUs. A check of a capability
   the selection leaves out refuses nothing, so do for those capabilities what step 11
   of stage 01 says (keep them, or leave them out and name them; one that a required
   capability or a pin needs cannot be left out), take out of the
   manifest the checks that cannot run, and submit the pair again. For the others tell
   the user the reason and ask whether the run
   should be one job; after a yes start the review again with `pair="off"`, stopping the
   refused one first when it had started, and link the new `review_id`. A Submit the user
   pressed shows on the page only as a failed submission ("Invalid selection; reload the
   current review ...") without the reason: when they report that on a review started with
   `pair="on"`, name those reasons and ask the same. In an unattended run it becomes one
   job without asking (**When the run is unattended**).
   Pass `unattended=True` only in an unattended run (**When the run is unattended**): the
   receipt then carries the review's `submit_code`, without which nothing but a person at
   the page starts the job. Never pass it to get the code for a review the user is to
   confirm.

   **The owner's own checks.** `installation_checks` (always, for a Python package: a job
   without them ends `completed_with_gaps` at best) and `prepare_checks` (always where the
   project's code needs something that is not in the commit: a compiled extension,
   generated modules, a link to data) are lists of steps written like checks:
   [what a host writes](references/owner-checks.md) has the form, an example of each and
   the rules. The ones that are broken most often: an installation step starts with
   `{python}`, and the least is an installation, an import and one run of a console
   script; a preparation recipe is aimed at the project's top-level build entry
   (`setup.py`, the build backend), never at an internal file of the original, builds
   into the tree and never into the test environment, and names what its build depends
   on as `"inputs"`, narrowly: by them the job builds right after a save only when the
   save changed one of them (before the next comparison it builds in any case, whenever
   the candidate's files changed), can give a build that fails twice to the author who
   owns them, and can show that a
   capability's tests need the code the recipe compiles. A Node package needs
   `installation_checks` as a Python package does: its steps are the proposal's
   `node.installation.checks` (step 0), which start with `{npm}` and `{node}`.
   A proposal without a complete installation check is no reason to submit without
   one: `node.installation.checks` is empty for a workspace root and for a package.json
   without a name and version, and the notes leave a step to you for yarn 2 and for a
   project without a lock file. Write the missing steps as the notes say, behind
   `node.installation.first_steps` where the proposal has it: the step that builds or
   packs what the edition is installed as, and a `{node}` step that loads it and fails
   unless something of it is there. Try the list on the original before Submit (the
   trial of step 11 runs the installation checks on a copy of the original) and correct
   it until the original passes: a step that fails on the original is the list's fault. Submit without `installation_checks` only where
   no list passes on the original, and tell the user so before the Submit, with what
   the result will then be: `completed_with_gaps` at best, with the gap
   `installation_not_passed` (`not_configured`), whatever the job's checks say.
   A package of another toolchain (a Go module, a Rust crate) has no placeholder of its
   own: its steps start with `{python}` and run the toolchain from a short script, as
   [what a host writes](references/owner-checks.md) shows.

   **Read `scope_check` in the receipt before anybody submits.** It is the scope check
   made once more, for the selection the review opens with: the same sources and the
   same fields as the plan's (stage 01, steps 3 and 5), with `mode` added and
   `readiness` filled.
   - `mode` is the switch of the nanolize that serves this review. `report`: nothing is
     refused for the check, and a job whose selection holds `kept_uses_removed` or
     `bind_missing` starts and says so in its first events. `block`: a Submit is refused
     while a kept file uses a file of a removed capability (`kept_uses_removed`) or
     while the manifest could be bound to the index and is not (`bind_missing`), unless
     the submission carries a written reason. A finding marked `guarded` (step 3 of
     stage 01) is not among what refuses: `counts` has such findings as
     `guarded_pairs`, and a Submit is refused for `pairs`.
   - `readiness` is the job readiness audit as a submission will make it, for the main
     job (`main`) and, in a review that makes two jobs (`pair="on"`), for the draft job
     (`draft`; a review that is one job has `main` alone): the audit's `status` (`ready` or `blocked`), its `issues` by
     code, with the check and the capabilities each names, and `refuses_submission`.
     Where the main job's is true, a Submit of this selection is refused whatever `mode`
     says. Where it carries `refusals`, do what those sentences say: a setting of the
     review (`check_validation`) is given to a new review, entries or a check go into
     the manifest. Otherwise correct the manifest before anybody submits (**A Submit
     refused for a check that no job can freeze**, under **When the run is unattended**,
     says how, attended or not). A `blocked` audit that refuses nothing leaves gaps,
     which the job reports with its delivery; an audit that could not be made says
     `unavailable`. The `draft` audit is that of a job that designs no tests: with test
     design on (the default), every selected leaf without a check of the original is an
     issue there (`selected_leaf_checks_missing`) and its `status` is `blocked`. Where
     that is all, it says `expected: draft_designs_no_tests`: the expected state of a
     pair, since the main job designs those tests, and nothing is to be corrected for it.

   **The receipt's other fields** are read before anybody submits too:
   - `submit_refusals`: why a Submit of the selection the review opens with is certain
     to be refused as the review is configured (no command for a designed test file, no
     runner for the designers, a selection that nothing could verify, among them one
     without a check in a review without a leaf test policy or with the design off,
     performance acceptance that could not measure). Correct it now: the page says the sentence
     ("This selection cannot start a job: ...") only to whoever presses Submit. It is of
     that selection: one that retains a pytest check, or any check, may be accepted.
     It is the one place to look before you submit: the list holds every refusal that
     is known when the review starts, in the Submit's own sentences and in the order a
     Submit says them, each with its way out. Before the settings it names the files
     of the original whose size cannot be measured (carry them: step 3 of stage 01),
     what the readiness audit refuses the main job for (the audit is under
     `scope_check.readiness.main`), and, under `mode` `block`, what the scope check
     refuses the selection for (the findings and `closing` are under `scope_check`).
     It holds what the review could check when it started: where `scope_check` says
     `status` `unavailable`, the audit was not made either, and a Submit may still be
     refused for what it would have named.
     Submit only when the list is absent, or when every sentence left in it is one you
     lift with the submission itself (a selection that keeps what `closing.locked`
     names, or a written reason, as the point on a Submit the scope check refuses
     says). For anything else stop the review now, correct
     what the sentence names and start a new one: a Submit would be refused, and the
     review's start is what costs time.
   - `submit_warnings`: what no Submit is refused for although it settles what a job of
     this review can end as; present only when there is one. As yet one sentence: no
     installation check is configured, so a job ends `completed_with_gaps` at best, with
     the gap `installation_not_passed` (`not_configured`). Read it beside
     `submit_refusals`: stop the review and start a new one with `installation_checks`
     (**The owner's own checks**), or, where no list passes on the original, say the
     sentence to the user before anybody submits.
   - `performance_claims`, with performance acceptance on and at least one claim: for
     each claim, in your order, how the job will measure it in the selection the review
     opens with (`way`: `designed` with the `language`, `command` with the `command`,
     or `none` with the `reason` and its `reason_class`) and one sentence that says so
     (`said`). A claim of `reason_class` `not_measured` is to be corrected now, and
     one of `cannot_measure` is given the project's benchmark command where it has
     one: [the project's performance claims](references/performance-claims.md),
     "Before Submit, read how each claim will be measured", says what to do for each.
     A row that excuses its claim says whether the leaf you named could be held
     against the claim's own source file (`capability_checked`; a row of the reason
     `capability_questioned` names what that file reaches instead, `points_at`). A
     row of a leaf the job keeps as the original's says what is known of what its
     code reaches (`kept`: `apart`, `reaches`, and `shown`, the sources that could
     say), and one whose Python designer serves a leaf that is mostly of another
     language says so (`own_source`). Absent where the project declares no claim.
   - `input_branch`: the review runs from the run's input branch. It names the `branch`,
     its `worktree` and `head`, what the user had checked out (`base_commit`,
     `base_branch`, `repository`), how many `commits` the branch has beyond that and the
     `files` they added or changed (the first 200 of `files_total`): keep it for the
     last section. Where it is absent although you opened an input branch, the review
     was started on the wrong path: stop it and start it on the worktree.
   - `check_notes`: retained checks whose commands name a file that other tools run or
     obey and that no candidate holds (where the check opens the file, name it among the
     check's `inputs` or under the manifest's `carry` before anybody submits; where it
     only passes the name on, go on), and, in
     a sentence that begins "The interpreter of", checks whose interpreter resolves to a
     file on this machine's own disk while they go to a compute node: where the nodes
     do not have that file, make the test environment from an interpreter on shared
     storage (`python` of `prepare_test_environment`) or keep the checks on this machine.
     Three more sentences are of the selection and name no check. "No test is designed for
     this selection ..." (or "for N of the M capabilities ..."): those capabilities get
     no designer and count by the checks the manifest maps to them; where the project
     has a command that runs one test file, give it as `check_validation`
     `test_template` in a new review, else go on. "No test file and no benchmark of
     their own language is designed for the selection's ... of C or C++ (Rust, Go)
     source": the job has no build shell for that language, so nothing of their own
     language is designed for
     those leaves and nothing is knocked out in their code (where the job has a pytest
     command it asks them for pytest files, as before a job designed for these
     languages); write the `build_shells`
     entry the sentence names ([build shells](references/build-shells.md)), plan again
     and start a new review. "No test file of their own language is designed for the
     selection's ...: no knockout reaches the source such a capability owns": the job
     has a build shell for the language, and the shell builds none of that leaf's own
     source files by itself (a `sources` shell whose patterns leave them out; a `cmake`
     shell whose configured build compiles none of them into its `targets`), so no file
     designed for the leaf could be shown to enter its code. Where the project builds
     those files, say so in the shell (name them among `sources`; name the target that
     holds them, or set the option that builds them), plan again and start a new
     review; else go on: the leaf counts by the checks the manifest maps to it.
     `scope_check.readiness` only counts these sentences (`notes`).
   - `bundle_notes`: a job of this review will not export its verification bundle, with
     each field the export refuses (a value shaped like an absolute path). Reword a
     field of the manifest (`plan.manifest. ...`) and plan again; a field of the
     project's own signatures (`baseline.snapshot. ...`) stays, and the summary says that
     the bundle will be unavailable and why.
   - `inventory_notes` (files nanolize noted when it read the original and refused
     nothing for), `carried` (what the manifest carries and why: the capabilities kept
     for want of verification apart from those kept by the user's choice or by the rule
     of `carry=auto`; with them `tokens`, `share_of_source` and `by_reason`, and two
     figures for the whole repository: `repository_floor_percent`, below which no
     rewrite can bring it because that share is kept, and
     `repository_percent_at_target`, what it comes to when the rewritten part meets its
     target: both are what the delivery will report as `repository_size`, with nothing
     written and with the rewritten part exactly at its target; `left_out` names kept files that the opening selection leaves out with
     their capabilities, and their tokens, which are then not in the edition), `carry_candidates` (what
     else could be kept, read by the rule of `carry=auto` when the review starts, each
     group with the paths to give under `carry=`, also where no `carry=` was written:
     name them to the user by kind; with `carry_candidates_unavailable`, `time_limit`
     or `not_read`, the list could not be made: say so, never "none", and take the
     candidates from the conversion's report), `dropped` (what step 11 of stage 01 left out of the selection
     because it cannot be verified here: each capability with its `reason`, its `group`
     and the files and tokens it has in the original) and `trial` (what the
     latest trial of this commit and this manifest found, with `created_at`: it does not
     know what was repaired after it, so try again after a repair of the environment
     or say that the trial is older): pass them on, and name them in the stage summary.
     A review or a Submit that is refused with "The selection uses files of the original
     that nanolize could not read or parse" names each file and says in brackets why the
     selection uses it and what clears that: leave a kept capability out, take a carried
     file off `carry` (a carried file is in every candidate of a selection that keeps
     its capability, so one that does not parse
     is refused when the review starts), have the user repair a test or dependency
     file. Do what is yours of it; for the rest tell the user, and end an unattended
     run there with the refusal as the reason. One case is not the original's fault and
     is yours to clear: a Python file that does not parse (`SyntaxError`) may be
     written for a newer Python than the one that runs nanolize, which the refusal
     names. The plan says so first, quietly (`complete: false`, a warning "Python
     analysis unavailable for ..."), and a trial lists the file under `scope.unread`:
     read it then, not at the review. Where the file's syntax is the newer Python's
     and the selection only holds the file because it lies in a kept or carried
     capability, give such files a capability of their own in the manifest that the
     selection leaves out (the scope check then says whether anything kept uses
     them), bind and plan again, and say in the stage summary which files they are;
     do not end the run for them. Where the scope check then lists such a file as
     used by kept code (`kept_uses_removed`, and `closing` would keep its
     capability again), the file cannot be left out and cannot be read: do not go
     round again. That is the one case that ends the run here, with the file, the
     Python that read it and the Python it needs as the reason, since only a
     nanolize that runs under the newer Python can take it.

   `path` names the review's own record of the check, `scope-check.json` in its
   directory of the state root. Each submission makes the check again for the selection
   it sends and keeps it in the directory of the job it starts (the main job's, where
   the run is two jobs), with what was decided and with the reason when one was given.
   These two files do not have the shape of the file of a plan's report. That one
   (the file `scope_check.path` names in a plan's answer, in `scope-checks/` of the state
   root) is the report itself, with each class at its top level.
   The review's record holds the report under `report`, beside `mode`; the job's holds
   it under `report` too, beside `mode`, `blocking`, `decision` and, where one was
   given, `reason`. So read a class there as `report.<class>` (`left_out` of the
   receipt names the classes to read so).

   What the receipt holds should be what the plan of step 5 held. A finding you can
   still correct is corrected now, in the manifest of step 4 of stage 01 and never in
   the bound one: stop the review, correct that manifest, bind and plan again, and start
   a new review, because a correction ends a review. In an attended
   run tell the user the `mode` and the classes that hold something, with their counts.
   Under `block` also tell them which files the blocking findings name, and for
   `bind_missing` why the manifest is not bound: the page shows a
   refusal in classes and counts only, with a field for the reason and the button
   **Submit with this reason**. That reason is theirs to write, never yours. They can
   also keep the capability a finding names and submit again: a Submit is checked for
   the selection it sends, so selecting that capability back on the page needs no new
   manifest and no new review. Making it required, or a dependency of the capability
   that uses it, is a change of the manifest and ends the review, as above.
2. Call `record_run_progress(..., stage="scope", status="active", review_id=<review_id>)`
   once. This links stages 03–06 to that review's job. If you must restart the review,
   for example after correcting the manifest, stop the old one with
   `stop_execution_review` and link the new `review_id` the same way.
3. Tell the user that the selection page is embedded in stage 02 of the same run page:
   choose the capabilities there and press **Submit & start**. There it opens on the
   capability graph alone; its **Show details** button opens the rest (the selection's
   summary, the test scope, the scope check and the planning notes). With performance
   acceptance on for what the project declares (the default), the project's performance
   claims are among those notes, so behind that button, whose label then ends with how
   many there are, after the notes it counts ("Show details · 1 note · 5 performance
   claims"; "· 1 performance claim" for one; "· no performance declared" where the
   project declares none): tell the user to open it before Submit,
   since a claim that a designer's benchmark measures is measured only where its
   capability is a selected leaf of the scope they submit (a claim that names a command
   claim is measured by that command whatever is selected). The selection page also
   lists, before the Submit, what the plan keeps
   as the original's (files, tokens, share of the source, reason), what else could be
   kept with the text to type, how far the whole repository can shrink, and what this
   edition will not include: a capability you listed as not verifiable here opens
   unticked and marked "Not in this edition", and a tick puts it back. Only the run page's
   port needs forwarding. Then wait — or, in an unattended run, submit as **When the run is
   unattended** says.

## Stages 03–06 — observe

- Call `run_dashboard_status(state_root, run_id)` every few minutes, not in a tight
  loop. Once `job.job_id` appears, report it; use `execution_job_status` for details.
- Tell the user briefly when the current stage changes, when a repair or optimize loop
  starts, and when the job needs attention.
- **A job whose worker is stopped in its freeze cannot be resumed.** A job writes its
  first checkpoint when it seals its contract. Until then (the baseline, the knockouts
  and the test design: between 13 minutes and almost two hours on recorded runs, the
  longest where tests were designed and built for the leaves of a compiled language) a
  worker that is stopped leaves a job that nothing continues, and its status says so
  with the field `interrupted: "freeze"`. Rely on that field, not on the status beside
  it: a worker that the machine ends with a signal (a shutdown, a session that is
  closed, `nanolize stop`) records `cancelled`, one that is killed outright is recorded
  `failed` by the next status read, and `resume_execution_job` refuses both. The worker
  runs on the machine of the nanolize server, so a login machine that restarts, or
  that ends long processes, takes the job with it: where the machine is known to do
  that, say before the Submit that the session has to outlast the freeze (as in tmux
  on a machine that is not restarted); moving the worker to a compute node is no
  remedy. After such an end, stop the review, start a new one on the same manifest and
  submit again (a review answers a selection it already has a job for with that job).
  In an unattended run do that once and record it in `issues.md`; when the second job
  is interrupted too, end the run with that as its result. A job that paused or was
  held in its freeze is another matter: a resume goes on after the freeze steps that
  ended. For every stopped job take the same three looks, in this order:
  `resume_available: true`, a resume is the way on (the next sentences say whose step
  it is); `interrupted: "freeze"`, a new review, once;
  `cancelled` or `failed` without a result, which you did not cancel and which offers
  no resume (a job stopped before its freeze began), a new review, once.
  In an attended run the resume of the first look waits for the user's word, as the
  point on cancel, resume and cleanup below says: tell the user what the record says
  stopped the job and that a resume goes on from its checkpoint, and call
  `resume_execution_job` when they say so. The record does not tell a worker that the
  machine ended from one the user stopped themselves (`nanolize stop` in another
  conversation ends a worker with the signal a shutdown sends), so whether the job
  goes on is theirs to say. In an unattended run nobody gives that word: where **When
  the run is unattended** has a rule for the job's pause, do what that rule says (some
  leave the job paused), and resume every other job of this look yourself
  (`resume_execution_job` with `allow_execution=True`). A job that is `paused` says
  in `waits_for` what it waits for, and a pause with a rule of its own in this
  section follows that rule, attended or not (a runner's trial that failed at the
  job's start, in the point on cancel, resume and cleanup; the scope baseline and the
  end of the job's run time, each in a point of its own below). A pause for an original
  that changed under the job's first baseline has a point of its own below as well.
  None of the three is for a job that its owner cancelled from outside your session:
  one of its events has the phase `cancel_requested` ("Owner requested cancellation")
  and you called no `cancel_execution_job` for it (a worker the machine ended has no
  such event). That is the owner's decision and no accident of the machine: start no
  new review and submit nothing again for it, record it in `issues.md` and end the run
  with that as its result. Nor is any of the three for a job that is in its owner's
  hands or that its owner took onto other code: the next two points.
- **A job that its owner holds or works on by hand, from outside your session, is in its
  owner's hands.** You know it by its events and not by its status: the latest of its
  events that has the code `owner_hold_requested` (its owner asked it to hold; the event
  with which the hold takes effect has the code again) or `owner_by_hand` (its owner runs
  its tools by hand) is followed by no event of the phase `queued` or `resuming`, so no
  worker was started since, the job has no `result`, and you called no
  `hold_execution_job` for it. Its status is then one of three. `paused` with
  `pause.reason` `owner_hold`: the hold took effect, or the calls by hand ended. `running`:
  the hold waits for the step in progress, or a call by hand runs. Or `failed` without a
  `result` (or `cancelled` without an event of the phase `cancel_requested`): a call by
  hand that died is settled so by the next status read, and the hold of a job of the fixed
  strategy is recorded so from the start (`failed` with the `error` "Held by the owner
  between two steps; resume the job to continue." and `resume_available: true`). Its owner
  stopped it to do something with it (to look at it, to run a step by hand, to take it
  onto newer code) and resumes it. So neither resume nor cancel it, whatever its status
  offers, and do not end the run, also where it reads `failed`: go on reading its status at
  your usual interval, for an hour after its last event, and go on as before when a worker
  runs it again. Only when no worker was started an hour after its last event, end the run
  with that stop as its result: say that its owner held it, since when, and that the
  owner's resume continues it (in an unattended run record it in `issues.md`). A job that
  ended with a `result` has ended, whatever its events say: its owner may have delivered
  it by hand, and then no worker was started after the hold. It is in nobody's hands:
  write the run's summary from that result as for any job, and say that its owner
  finished it by hand.
- **A job that its owner took onto other nanolize code is still this run's job.** Its
  status says so in `other_code`, which stays for as long as the job is on that code: the
  code it runs on (`job`), when its owner took it there and that it was the owner's word
  (`since`, `by`), when it left this session's code (`left_this_code`), and that this
  session reads it and does not resume it (`read`, `resume`; `resume_available` is false,
  `actions` lists no resume, and `resume_execution_job` is refused with the words of its
  `note`). The event with the code `runtime_adopted` ("The owner took the job onto the
  nanolize code that resumes it") is where it first shows; a record keeps its last hundred
  events, so go by the field. Nothing of that is a failure and nothing is yours to repair:
  start no new review and no new run for it, and call none of `resume_execution_job`,
  `hold_execution_job` and `cancel_execution_job` for it (a cancel only when the user asks
  for one). Follow it to its end by `execution_job_status` as you follow any job, through
  every stage that is left, and write the run's summary from its result. Its end is a
  result: a stop without one while the job is in its owner's hands (the point above) is
  waited out as that point says, and is no end.
- **A job that used up its run time with nothing accepted pauses, and a resume as it
  is does not continue it.** Where that happens after its contract is sealed, it keeps
  its candidates and its evidence and waits: its record says `status` `paused`,
  `waits_for` `budget_exhausted` and `resume_available: true`, and its last event says
  what it lacks and which ways on it has. (`token_budget_exhausted` is the same pause
  for a token limit, which no step of this skill gives a job; `extra_tokens` adds to
  it.) `resume_execution_job` without one of those ways is refused with the event's
  sentence, and the job stays paused. The ways on are arguments of that tool, beside
  `allow_execution=True`:
  `extra_seconds=<seconds>` adds that much active run time, and `deliver=True` has the
  job deliver the best candidate it has, with what that candidate still fails listed.
  The event offers the delivery only where a candidate was verified and run time is
  left for delivering it: where the time is used up to the end, a delivery needs
  `extra_seconds` as well. Both are the user's to decide: tell the user what the event
  says and both ways on, and take neither without their word. An unattended run leaves
  the job paused (**When the run is unattended**).
- A job that started although the scope check holds something against its selection says
  so among its first events, in counts: code `scope_check_reported` (the switch only
  reports) or `scope_check_waived` (the submission carried a written reason). Say it to
  the user once. The findings are in the job's own `scope-check.json` (under `report`
  there, as stage 02 says), which stays with the owner. A job whose selection could
  not be checked says that the same way
  (`scope_check_unavailable`): nothing was refused for it, so it is no checked job.
  Say that too, with the `reason` that the `report` in its `scope-check.json` gives.
- A job's checks, the behavior checks and the measurements of performance acceptance
  alike, run on a compute node whenever the machine has a usable scheduler (the default
  kind of executor; the `check_executor` of stage 01's step 9 names the account, the
  partitions and the QOS for it and lets a batch wait longer in the queue). The first
  event of the running job says where they run, and why when that is this machine (a
  single job whose `check_executor` keeps them here says "the check executor is set to
  this machine (kind local)"); say it
  to the user once. A batch that waits for a node says so in the job's events while the
  job's status and phase stay as they are
  ([events and results](references/events-and-results.md) lists them). Tell the user
  when one has waited longer than `queue_timeout`, which is no fault (a batch after the
  first may wait ten times as long), and when one is sent again for the most it may
  take; there is nothing to ask the scheduler yourself and nothing to change on it. A
  batch of checks that declare `gpus` which does not start within its time in the
  queue, or which the scheduler refuses because no node gives what it asks ("Requested
  node configuration is not available", no such generic resource), pauses nothing: the
  event `batch_gpus_not_had` says what it asked for and which check declares the most,
  those checks are recorded as not run (`no_gpu_within_wait_limit`), and the job goes
  on. Tell the user; resume, cancel and submit nothing for it. Any other refusal of
  such a batch (an account, a partition's name, a QOS, a limit, the form of the
  request, fewer GPUs than the site gives a job) stops the job as a refused batch
  always did, with the scheduler's words and how the request was written: only a new
  submission whose `check_executor` is corrected helps, and a resume ends the same.
  Where the event says that `gpu_minimum` (or the owner's `gpus`) made the batch ask
  for more than its checks declare and the scheduler answers that no node gives it,
  the setting is larger than a node has: submit again with the number one node has. So does a capture of the
  original that the checks which got no GPU leave nothing of (every retained check,
  or every output check, declares `gpus`): the main job of a pair pauses
  (`check_executor_unavailable`; a resume continues it when GPUs can be had), and a
  single job in its freeze moves its checks to this machine where that has a GPU and
  otherwise ends
  `failed` with the check and the GPUs named. Start a new job when GPUs can be had; an
  unattended run ends there. The `executor` field of the record
  that a Submit and `execution_job_status` return is no word on any of this: it says
  where the job's own worker process runs (`local` unless the review was started with
  an `execution_backend`), never where its checks run. The first event says that, and
  `<state_root>/jobs/jobs/<job id>/check-executor.json` keeps it. A status read on
  another machine than the worker's carries `executor.worker` (its host, the age of its
  heartbeat): a job is not gone because this machine's process list does not show it.
- A run whose user asked for it (`pair=on`) is two jobs, and the first event of each job
  says so; every other run is one job, whatever its size and wherever its checks run.
  The job the
  submission returns, the run page and the delivery are the main job's. The other one, the
  draft job, writes the first implementation while the main job freezes its contract; the
  run page shows it as one row of the author stage, and the main job imports it after its
  seal. Control the pair through the main job: its cancel and its hold reach the draft job,
  and until the main job has made its import so does its resume, which takes a draft job
  that stopped or paused by itself along, also while the main job is under way (the resume
  then starts nothing of the main job). A draft job that paused for its scope baseline
  (`waits_for` `scope_failures`, next point) is not taken along: it stays paused through
  every resume of the main job, whose record says so (code `draft_not_resumed`), and goes
  on only when it is resumed by its own id, which is the user's word on that job. The
  draft job takes a resume, a hold or a cancel by
  its own id too (`pair.partner_job_id` in the main job's record), where it alone is meant;
  a hold or a cancel by its own id stands until a resume by that id, and a main job that
  finds its draft job stopped at its import writes the first implementation itself. Do not
  call tools by hand on either job before the main job's contract is sealed, and never use
  what the draft job wrote to choose anything for the main job's tests.
- **A local pair runs both jobs on this machine.** Where none of the scheduler's
  commands is on the server's `PATH`, the
  two jobs of `pair=on` share this machine, and the first event of each says so (codes
  `local_pair` and `processes_isolated` or `processes_by_instruction`), with what was
  looked for and with a warning
  where the machine has fewer than 8 cores or less than 32 GB. Tell the user once that
  the pair is local and which way its sessions are kept from each other's processes.
  `isolated`: every session of both jobs (authors, repair authors, test designers and
  reviewers, the controller's agent) runs in a process space of its own and sees no
  process of the other job; it is said only where that is known of every runner of the
  job. With Codex runners the pair's warnings say that a whole Codex session inside
  such a space was never run before: where an author or a role fails at its start in
  such a pair, say that to the user and submit again where the pair is
  `by_instruction`; a session that could not be started so says it in an event
  (`session_not_isolated`). `by_instruction`: the machine gives none (a container that
  allows no `/proc` of its own, a machine without the sandbox program), so every
  session is told in its prompt not to list or inspect processes it did not start,
  never to stop a process by name or pattern, to stop only what it started, by its own
  id, and to run what may take long under `timeout`. That is an instruction and no
  wall, and three things stand behind it: a Claude Code session with the shell tool
  also gets the tool that stops its own background commands, where the installed
  command line has one; a check, a benchmark run or a performance command of either job
  that ends as a process stopped by TERM or KILL does is started once more before it
  counts (`check_rerun_after_signal`, and `pair.second_runs` in the result); and when
  the main job delivers, the
  commands that the sessions of both jobs ran are read once for anything that lists,
  inspects or signals processes (`session_commands_read`, and `pair.session_commands`
  in the result: a report, never a gate). The main job's gates (its baseline, its
  knockouts, the trials of designed tests, its measurements) run beside the draft
  job's sessions and checks, and nothing takes turns. The draft job's worker runs at a
  lower priority and runs no check that declares GPUs, a job of the pair runs fewer
  test designers at once than a single job does (two for each core), and each decision
  a gate loses to time or to instability while the draft job still works is listed
  one by one when the main job imports the draft
  (`beside_draft_job`, and `pair.beside_draft` in the result). So the evidence of a
  local pair is not a cluster pair's: say in your final summary where the jobs ran.
  The pair is controlled as any pair is, through the main job. Its checks run here
  from the start: it never pauses for a compute node, and no resume moves its checks
  anywhere, since nothing is left to move.
- **Before it seals, a job settles what it cannot verify by itself**, as
  `untested=` says (its tool `settle_untested`; stage 01, step 11, has the rule). Its
  events say what it did, in
  counts and ids: `untested_capabilities_dropped` (left out of this edition under
  `drop`), `untested_capabilities_carried_in_freeze` (kept as the original's:
  under `keep`, for a cause of the test environment, or because something that stays
  needs them; where a check that stays says nothing of what it needs, the job keeps
  instead of dropping and says that this is not decided, `undecided`, with the remedy:
  declare that check's inputs), `untested_environment_advice` (the kept ones whose cause is the test
  environment: repair it and run again) and `untested_capabilities_rewritten` (under
  `rewrite`, and what a later seal still finds without a valid test). After the first
  two the job plans again and captures its baseline once more (in parallel mode,
  where it left nothing out, it takes the baseline it has for the new plan where a
  capture would read the same of it, `rebound`, and runs no check). Where that capture
  finds a check that stays failing on the original without what was left out, the job
  keeps those capabilities as the original's after all and captures again
  (`untested_capabilities_kept_for_checks`; in parallel mode, where nothing is left out
  then, again by the baseline it has where a capture would read the same). Tell the user each once,
  the dropped ones first and by name, and where the event says "more than half of the
  selected source", say that first too. Cancel nothing and submit nothing again for
  them, attended or not. In a pair the draft job has written these capabilities since
  Submit: the main job's import leaves the draft's files for them out and says so
  (`draft_files_left_out`), and never rejects the draft for them. A job in which
  everything selected would be kept or dropped ends with that as its error ("No
  selected capability can be verified on this machine"): tell the user what it names
  and the three ways on, which are a repaired test environment, another selection, or
  `untested=rewrite`. Kept
  and dropped capabilities are no gaps: a delivery whose only remarks are these ends
  `succeeded`.
- **A job stops repairing what it cannot get right and names the paths to keep.** A
  failed preparation gets one author call: the scope's author is told where the build
  failed. Where the build fails twice again on the candidate that follows, the job
  makes no further call for the build alone and says which paths of the original to put
  under `carry=` in a next run (`carry_suggested`); a build that passes later takes the
  suggestion back. A candidate that was not built has regressed (`candidate_not_built`):
  the repairs of its comparison are told where the build fails and end with the owner's
  limits.
  The same is said at the delivery of a capability whose performance criterion still
  fails when no performance repair is left. Both are in the result
  (`carry_suggestions`). The job pauses for nobody and asks nothing: attended or not,
  it goes on to its delivery with the gap. Pass the suggestion on with the exact text
  to type, and start no such run yourself.
- **Kept files are checked against what authors wrote, by name.** A kept file is never
  edited, so a name it imports from rewritten code and that is gone can only come back
  from the author of the rewritten file: the job tells that author, and what is still
  missing at the delivery is a gap of it (`carried_joins_broken`): the delivery ends
  `completed_with_gaps` (`carried_joins_checked`, and `carried_joins` in the result).
- **A job can also pause in its freeze because the original changed under its first
  baseline** (`waits_for` `original_changed`; the pause's message names in brackets what
  changed, `native` for shared libraries that appeared in the original's worktree).
  Nothing of that capture was kept, and a resume captures it again. Tell the user what
  changed and the two ways on, and take neither without their word: resume the job, or
  cancel it, make the check that builds in the tree it runs in build elsewhere, and
  submit again (**When the run is unattended** has the rule).
- **A job can pause in its freeze for its scope baseline, attended or not.** A job whose
  selection leaves something of the original out of every candidate (the source of a
  removed capability and what else lies under its paths, a file that goes with a
  capability kept whole and is not carried; documents and images alone make no such
  tree) builds, inside `capture_baseline`, the original without
  that and runs the retained checks in it. A check that fails there
  twice and passes on the unchanged original needs something of a removed capability, in
  itself or in kept code it runs. Five or fewer such checks in one run and the job goes on
  by itself: its events say the counts (code `scope_baseline_failed`), nothing is yours
  to do, and you say it to the user once. More
  than five new ones in one run and the job pauses before it calls an author: its record
  says `status` `paused` and `waits_for` `scope_failures`. This pause does not depend on
  anybody attending the job, and unlike the wait for a compute node it comes before the
  contract is sealed. The pause's own event says how many and for which capabilities (the
  main job of a pair has one more event after it, on its draft job), the run page shows
  the same in its freeze stage, and the job's own record names each
  (`<state_root>/jobs/jobs/<job id>/scope-baseline.json`): under `checks`, for each
  check, `attributed` and `missing` (the `file` or `module` it lacks and the removed
  `capabilities` that have it; `null` where its output names nothing the selection
  removes, as with a registration that a removed module made when it was imported);
  under `violations` the places in kept code that use a removed name (`path`, `line`,
  `name`, `at_import`); under `blocking` the kept files that cannot be imported in that
  tree. Tell the user what it found and the two ways on, and take neither without their
  word: resume the job as it is (`resume_execution_job` with `allow_execution=True`), or
  cancel it (`cancel_execution_job`), correct the selection or the manifest of step 4 of
  stage 01 (keep the capability, declare the dependency, move the file to a kept
  capability, or carry it) and submit again. A resumed job goes on with what it found: a
  check that a candidate fails only as the scope baseline shows it failing is never sent
  to an author, and the delivery carries it as a gap, never as a passed check
  (`not_criteria.by_reason.fails_in_scope_baseline` in its result, by alias), so such a
  delivery is `completed_with_gaps` at best; a check that a candidate fails in another way
  stays its author's. Where `blocking` names a file or the record's `tree.unread` is not
  0, no check is attributed to the scope and each stays its author's to make pass. In a
  pair the draft job makes a scope baseline of its own before its first author call and
  can pause for it by itself while the main job goes on: the main job's record then says
  so in an event (code `draft_paused`). The same two ways hold for it: the resume is by
  its own id (a resume of the main job does not resume it), and a corrected selection
  means cancelling the main job, which cancels both; left paused, the main job writes
  the first implementation itself.
- **What the capture of the original baseline says is yours to act on at once.** These
  events come when `capture_baseline` ends, minutes after Submit and before any author is
  called (a pair's draft job says them in its own record). Each is about the checks of
  your manifest, and each is cheap to correct now and costly after the authors:
  - `tree_dependent_output`: so many output checks print something that depends on the
    tree they run in (a warning with the worktree's path, a path the program prints). The
    original runs in one worktree and every candidate in another, so what such a check
    prints of its place is no oracle. A candidate whose output differs from the
    original's by nothing but the path of its own tree stays unverified there, no author
    is asked to repair it, and the delivery carries the gap
    (`original_coverage_incomplete`, the check by alias under
    `baseline_checks.tree_dependent_output`), so it is `completed_with_gaps` at best.
    Where the event adds that some of them "cannot be read so" (the original's own
    output differs by more than the path in a copy as long as a candidate's tree), those
    are judged by their exit status and cases alone: what they print in those streams is
    compared with no candidate's. Where it adds that some "could not be looked at so",
    the same holds for them, but only because of where this job's directories lie: the
    directory its copies are made in has a path as long as the candidate's worktree
    already. Tell the user that a shorter temporary directory, or a state directory with
    a longer path, lets a new job compare them. The baseline's record names the checks
    and the streams (`issues`, code `tree_dependent_output`, in the job's
    `baseline-result.json`).
  - `baseline_unusable`: the baseline as it was captured is no usable oracle. The event
    names the kinds of its problems with how many checks or selected leaves each concerns
    (`leaves_without_valid_test`, `retained_checks_not_passed`,
    `no_stable_output_comparison`, `no_behavior_contract`) and the issues the baseline
    holds (`preexisting_failure`, `flaky_baseline_check`, `unstable_baseline_output`,
    `tree_dependent_output`). The job goes on, seals on that baseline unless a later
    capture is usable, and can then at most deliver with gaps; the seal's event says the
    same sentence again. Do not wait for the seal. A pair's draft job, which designs no
    tests, says `draft_designs_no_tests` in place of this event where all it lacks is
    the tests the main job designs (what `readiness.draft` of the receipt said): record
    it once. Its `baseline_unusable` has another cause and is about your manifest, with
    one exception: its checks run on this machine, and where that has no GPU the checks
    that declare `gpus` are left out of its one baseline, so the event names those
    alone. Correct nothing for that either: the main job's own capture, on its compute
    node, is the one that counts.
  - `tree_dependence_not_asked`: no private copy of the original's tree could be made (a
    file the account cannot read, no room in the temporary directory), or a check ended
    otherwise in its copy than in the tree, so these output checks were not asked whether
    they depend on the tree. Nothing is known to be wrong; nothing was established either.

  Tell the user what the event says and the two ways on, and take neither without their
  word: let the job go on as it is, or cancel it (`cancel_execution_job`; cancelling the
  main job of a pair cancels both), correct the manifest of step 4 of stage 01 and submit
  again. In an unattended run nobody gives that word: an unusable baseline is then yours
  to correct, once, and the other two events let the job go on (**When the run is
  unattended**). For a check that names its tree: compare what does not hold the path (standard
  output alone where the path is on standard error, the path printed relative to the
  tree, the warning silenced), or make it an exit check. For an unusable baseline: what
  the kinds name (a check the original itself fails, or that prints something else on
  every run, is corrected or left out; a selected leaf without a valid test gets a check
  of its own, or test design is switched on).
- In a job with performance acceptance on, a candidate whose behavior is accepted is
  measured against the original, and one that is slower than
  the user allows gets performance repairs, counted apart from behavior repairs and from
  optimizations. A comparison that decides nothing for a criterion (`inconclusive`: the
  original's own repeats were too noisy on the node) is no result, and the job may
  measure the same candidate again: change no tolerance and submit nothing again for
  it. A job that is still slower when its performance repairs are spent is not failed:
  its controller
  may still call for the optimizations the user allowed, and it delivers with the gap
  `performance_not_preserved`. A job whose delivered code has no comparison that passed
  and none in which a criterion failed (nothing was frozen or compared, or a criterion
  stayed undecided, also beside others that passed), although a claim of the project
  should have been measured, delivers with the gap
  `performance_not_measured`. Neither gap is a failure, and a job whose claims are all
  not applicable, or cannot be measured as the answer for the submitted selection said,
  has neither.
- When the seal's event says that the verification bundle is unavailable, the
  receipt's `bundle_notes` named the refused fields before Submit (stage 02), and
  `bundle-receipt.json` in the job's directory gives the `reason`: a field, never its
  value. Cancel nothing for it: the job goes on, and its comparison with the original
  stays the evidence.
- A job says more events than these. [Events and results](references/events-and-results.md)
  lists the ones that ask something of you, with what each means and what to do:
  `unverified_on_original`, `design_environment_missing`,
  `untested_capabilities_rewritten`, `candidate_preparation_left_nothing`,
  `candidate_preparation_given_up`, `carried_modules_not_importable`,
  `carried_joins_checked`, `carry_candidates`, `delivery_lacks`, and the events of
  the project's own benchmark commands. Tell the user each once.
- Do not cancel, resume or clean up a job unless the user asks
  (`cancel_execution_job`, `resume_execution_job`, `cleanup_execution_job`). Two exceptions:
  a job that paused because a runner's trial failed at its start is yours to continue —
  repair the runner as in step 8 of stage 01, then resume it, asked or not; and an
  unattended run (below).
- When the job is terminal, begin your summary with what is not in this edition and
  what was kept as the original's, before anything else. First
  `result.dropped_capabilities`: each capability with its `reason`, its `group`,
  whether you left it out before Submit or the job did when its freeze ended (`when`:
  `before_submit` or `freeze`) and the files and tokens it has in the original, in
  the sentence "Not in this edition: ... (cannot be verified on this machine). To
  keep them, type `untested=keep` or put their paths under `carry=`." Then what was
  kept as the original's for want of verification, with what to type to have it
  otherwise ("To have them rewritten with no test, type `untested=rewrite`;
  `untested=drop` leaves out those that the test environment is not to blame for and
  the edition can do without."), by group
  (`result.untested_capabilities.by_cause`: `environment`, with the result's `advice`
  to repair the test environment and run again; `hardware`; `no_valid_test`), with
  the ones among them that stay only because something which stays needs them
  (`needed_by_kept`), apart
  from what the user chose to keep (`result.carried_files`: `by_choice` for the paths
  of `carry=`, `by_rule` for `carry=auto`; `by_reason` says
  for every reason how many files and tokens are kept, `data_table` among them). Neither is a gap of the delivery: say
  them as what this edition is, not as defects. Where more than half of the selected
  source went or stays unverified so, say that in the same place. Then summarize
  `result.summary`, behavior verification,
  installation, measured code size against the advisory target, the result
  branch and the report site. Say whether the run used a structure index: a bound
  manifest, an unbound one or no index, with the reason for the last two. Read it from
  `result.structure_index`, which the job takes from its own records and not from
  anything you said: `state` is `bound` (the manifest the job ran on carries the bind's
  block), `unbound` (the scope check of the Submit read an index, and the manifest
  carries no block) or `none` (that check read no index), and `reason` is a code or
  null: for `unbound`, `bind_missing` where the manifest could have been bound, else
  why a bind refuses it; for `none`, null where the review had read no index (its
  receipt says whether the store held none or one it could not use), else why the
  index the review had read could no longer be used at the Submit. A result without
  `structure_index` is of a job whose review made no check (a review that was not
  started by `start_execution_review`, a job of an earlier version), or whose check
  could not be made, on a manifest that is not bound: the job then knows nothing of
  an index, so say what steps 2 and 5 of stage 01 did. Where the state disagrees with what you did in stage 01 (`unbound`
  for a run with `index=off`: the review read an earlier run's index), say both. The
  report site says `unbound` and `none` in one sentence above its graph, and nothing
  for `bound` or for a result without the key. For `none` that sentence also names
  what the missing index cost: the classes that the scope check of the Submit did not
  make, and the ones it made from the import table alone. When `result.scope_drift` is there, say that too: the delivered
  code holds again files that only removed capabilities own, at the paths they had in
  the original (`files`: how many; `capabilities`: how many of each removed capability).
  A repair that could pass a check only by writing a removed capability back does that,
  and the delivery is then wider than the scope the user chose. The paths are in the
  job's private `scope-drift.json`; a removed file written again under another name is
  not found. The report site says it in one line above its graph, in two counts (how
  many files, of how many removed capabilities) and without a path. For a job with performance acceptance on, also summarize
  `result.performance`: how many benchmarks were criteria, how many of them the delivered
  code passed, ran slower on, could not run (`error`, `timed_out`) or left inconclusive,
  how many leaves have no criterion, the
  performance repairs used and where it was measured. Name each claim of its `claims` in
  two steps. First what the freeze made of it (`status`), by its `way`: `designed` (a
  designer's benchmark), `command` (the command claim its `command` names measures it,
  and the claim ends as that command's numbers do) or `none` (the plan showed before
  Submit that it gets no benchmark). `measured` says that a
  benchmark was frozen for the claim, timed on the original then, and `not_measured`
  comes with why (`reason`). A `measured` claim whose `criteria` is 0 was timed and never
  decides (its `reason` says why: `slowdown_not_detected`, `too_noisy`, for a claim of a
  command `command_without_criterion`): say so, and that it was owed a measurement
  unless the comparison passed on other criteria. Then whether the delivered code was
  measured against that
  benchmark (`compared`): where it is true, say on what device and with how many GPUs
  against how many the project named (`gpus` against `claimed_gpus`) and what its
  criteria showed (`outcome`); where it is not, say that a benchmark was frozen for the
  claim and that the delivered code was not measured against it, with why where the
  result says (`uncompared`). Never call a claim measured on the delivered code, or
  with a GPU, without `compared`. Then say which gap of performance the delivery has
  (`gap`). `performance_not_preserved`: criteria failed (ran slower than the user
  allows, raised or were stopped: `slower`, `error`, `timed_out`; a benchmark program
  that no longer builds on the delivered code is an `error`) and
  the repairs are spent. `performance_not_measured`: the comparison did not pass and no
  criterion failed (none was frozen, none was compared, or one stayed inconclusive
  beside others that passed), and something should have been measured; name those
  claims with their reasons. Null: no
  gap. Null beside a status that is not `passed` says that none of the claims was owed
  a measurement: each is not applicable (its capability is not in the edition, or is
  kept as the original's) or could not be measured, as the answer for the submitted
  selection said. Say that, claim by claim with its reason, as no gap and as no statement
  that performance is preserved. Where the status is `passed` and a claim beside those
  that passed is `not_measured`, say that the criteria passed and name that claim with
  its reason. Where the project declares no performance the result says
  so: say that too, as neither a pass nor a gap. Without the option the result says
  nothing about performance, and neither do you. Name `result.untested_capabilities`:
  `rewritten` (written anew, verified by nothing) apart from `carried` (the original's
  code, not verified), and why each carried capability is carried
  (`result.carried_files`); its `dropped` are the ids that are not in this edition, and
  `carried_in_freeze` and `dropped_in_freeze` those the job settled when its freeze
  ended. Name `result.validated_by_withheld_product` too: those
  capabilities count as tested only because their checks need what a recipe built. Where the result has `repository_size`, give both figures
  and say which is which: `size` is the job's own (carried files on neither side),
  `repository_size` the whole repository's, and never the first as the repository's
  reduction. `result.size_parts` says what the difference is made of: `rewritten`
  (`original_tokens` against `delivered_tokens`: what authors wrote smaller), `dropped`
  (the `tokens` of the `capabilities` that are not in this edition) and `carried` (the
  `tokens` of the `files` kept unchanged). Give the three apart, and never count what
  was dropped as compression. For a local pair name `result.pair`: that both jobs ran
  and checked on this machine (`place`), how their sessions were kept from each
  other's processes (`processes`: `isolated` or `by_instruction`), what the reading of
  the sessions' commands found (`session_commands`: how many sessions and commands,
  and which of them listed, inspected or signalled processes, a signal by name apart
  from one by id), the gate decisions lost beside the draft job (`beside_draft`: the
  gate, the item, the reason), the runs that were started a second time because a
  signal had stopped the first (`second_runs`, by job and by side) and its `warnings`.
  A row of `signal_by_name` is a
  session that stopped processes by name, which may have been the other job's: tell
  the user each. A second run of the side `candidate` is a candidate that passed a
  check only on its second start, and may be stopping its own run: tell the user each
  of those too. Name `result.carry_suggestions` right after the first lines (the
  capabilities the job stopped repairing, because a build kept failing after its
  author call or a performance criterion still failed when no repair was left, each
  with the paths to put under `carry=` next time: quote the text to type, and start
  no such run yourself), `result.carry_candidates` (compiled or kernel code of the
  edition that could have been kept, with the text to type; no gap; where the result
  says `carry_candidates_unavailable` the list could not be made: say that, never
  "none"),
  `result.carried_files.left_out` (kept files that are not delivered because the
  selection left their capabilities out), `result.carried_joins` (kept files are
  byte-identical, and the job looked, without running anything, for every name a
  kept Python file imports at its top level from rewritten code: `status` (`passed`;
  `undecided` where nothing is missing and a name could not be decided; `failed`;
  `not_checked`), how many
  files it read, what was missing and repaired, what it could not decide
  (`undecided`: names of modules that may bind a name in a way the reader does not
  follow, neither missing nor found), and what is still
  missing, which is
  the gap `carried_joins_broken`, with which the delivery ends `completed_with_gaps`:
  say it with the kept file and the name; attribute
  use, lazy imports and the behaviour at the join are not checked; where its
  `compile_options` say `differ`, name the option marks that only the original's
  build files have) and, when a list of it is not empty, `result.lacks`
  (what this delivery lacks against the original: the contract's names first, then
  files and module paths that are gone and public names defined nowhere, the first
  few of each with the counts, and functions whose decisions on hardware or
  platform changed as places to look at, never as findings; and under
  `other_files_gone` the files of the original that are neither source the job
  rewrites nor tests and that the delivered branch has no file for, its README, its
  licence, examples, data and configuration: a candidate starts empty, so name them
  ("The delivered branch has no README.md, LICENSE, ...; take them over from the
  original branch where you need them"), and say `other_files_changed` when it is not
  0, the files of that kind that differ from the original's, to be looked at before
  anything is published; where it has `submodules`, say how many Git submodules the
  delivery carries as entries at the original's commits and that none was fetched, read,
  rewritten or verified; where its `status` is
  `not_computed`, say that the comparison was not made and why). [Events and results](references/events-and-results.md) has these fields and
  those of the benchmark commands. Say what the trial of stage 01 found (`result.trial` has
  its counts) and what was done about it: what was repaired, what was kept, what was
  dropped, what was left and why. Keep
  failures and gaps visible. Passing
  checks are bounded evidence; never claim full functional equivalence, and never read
  passed benchmarks as more than those workloads on that machine.

## When the run is unattended

The user said that nobody will attend the run: `unattended=on` of `$nanolize`, or in their
own words. Then:

- **Submit yourself.** Start stage 02's review with `unattended=True`; its receipt then holds
  `submit_code`. When the review is up, call
  `submit_execution_review(state_root, review_id, scope_preset=<the preset the user named>,
  locked=<the list the review was started with>, allow_execution=True,
  submit_code=<the receipt's submit_code>)` (exclude nothing they did not name) instead of
  waiting for a click. `locked` is every capability this run pinned: what the scope
  check's `closing` and the trial's `scope` made you keep (stage 01, steps 3 and 11),
  the same list the last plan and the review's start were given, and an empty list
  where the run pinned none. A Submit that names a preset is the preset's selection
  with the pins it names: name them, so that the job is of the selection the plan,
  the trial and the receipt were of. A review started without `unattended=True` gave
  its code to nobody: stop it and start one with it, do not guess (five wrong codes close
  the review to every submission without its page). The job itself does not pause for its
  owner's answer either: nobody attends a job unless `controller_policy` says
  `owner_attends: true`, so what its controller asks its owner goes on record and the job
  goes on. It can still pause, attended or not, and a paused job waits for a resume. Five
  of its pauses have a rule below: for its compute node, for checks that cannot be
  executed where they run, for a stop that its controller's agent left unanswered, for
  its scope baseline, and for the end of its run time. A sixth is no pause of the job's
  own: its owner's hold from outside your session, which you wait out and do not resume
  (stages 03–06). One more
  pause of its freeze has a rule below as well: for an original that changed under its
  first baseline.
- **Commit the recovered test files yourself, on the input branch** (stage 01, step 4):
  call the conversion without asking, commit what its report lists with
  `open_input_branch`, and name the files, the input branch and the commit in your
  summary. The invocation authorizes commits on that branch of nanolize's own, in an
  attended run as here. Nothing is committed on the user's branch, and nothing is
  written into their checkout.
- **Do not stop to ask.** An error, also one of nanolize itself, is yours to work around so
  that the run goes on. Two things are not errors to work around, because the way around
  them writes to the user's repository: a conversion that refuses because a file of the
  repository is in the way of a recovered test file, and a commit of the recovered test
  files that fails. Each ends the run at stage 01 with its message as the reason (step 4,
  which also says which refusals of a conversion are ordinary errors). A Submit that the
  scope check refuses is no error to work around either, for another reason: the way
  around it is the user's word (its own point below).
  Each time, add an entry to `<working root>/issues.md`: the step, the
  job id, the error's text, what you judge the cause to be, what you changed (which file,
  which parameter) and what happened then. One error's text is not written there whole.
  For a Submit that the scope check refuses, the entry holds the classes that refuse it
  with their counts and where the review's report lies (`scope_check.path` in its
  receipt, stage 02), never the refusal's own list of files, which follows `The findings:`
  in the error: `issues.md` lies where a session of the job can read it.
- **A tool call that your own client refuses is called once more.** Where the approval
  policy of the agent you run in refuses a nanolize tool before it runs (no error of
  nanolize comes back), call the tool again once. Where it is refused again, nothing
  here gets around it, and a shell command in the tool's place is no way either: end
  the run with the refusal as the reason, name the tool, and say that an unattended
  run needs the tools that nanolize's installation notes list allowed beforehand.
- **What the scope needs beyond itself is kept, not asked about.** A scope check that
  lists `kept_uses_removed` (the draft's of stage 01, step 3, the plan's of step 5, a
  review's receipt) and a trial that lists a check with `fails_for_scope` (stage 01,
  step 11) never end the run and are no question to the user, however much they
  name. (One finding of that class does end a run, for a reason that is not the
  scope's: kept code that uses a file nanolize cannot read under the Python it runs
  on, stage 02's paragraph on a refused review.) Unless the user's own instructions say that the kept code may lose those uses,
  or say how to keep them, keep what `closing` and `scope.locked` name **as the
  original's** wherever it fits: the capabilities' files under the manifest's `carry`,
  each capability in `"carried_capabilities"` with the reason `needed_by_scope`, and
  the same capabilities in `locked` (stage 01, step 3 says how, and that it fits up to
  10,000 carried files). The scope the user named is then what the job rewrites, and
  what it needs stands beside it unchanged. Where it does not fit, and for a
  capability that shares a file with one the selection rewrites (`closing.shared`),
  keep them selected with `locked` alone: they are then rewritten too. Before either,
  where `closing.remedy` says that the capabilities are cut too coarsely for the scope,
  cut by need (stage 01, step 3, the third way): the files of `closing.needed` in a
  capability of their own, kept as the original's, and what a later closing or a
  trial still names kept as said here. Bind and plan
  again, pass the list on to the review's start **and to the Submit** (`locked`
  beside `scope_preset`: **Submit yourself**), and for a trial's finding try again,
  three rounds at most. Say in the stage summary and in your final summary which
  capabilities were kept so and which way, and the sizes: the source the job rewrites,
  and what stands beside it as the original's. Where they are most of the repository,
  the scope the user named cannot stand apart as the code is written (a registry that
  imports every handler, a test setup that loads every package): say that in one
  sentence, and that a run whose instructions let the kept code lose those uses, or
  that names a scope that can stand alone, can be smaller. Where a check still fails
  in the reduced tree after the rounds, or names nothing, record in `issues.md` that
  it will be recorded as failing for the scope, and go on. Record all of it in
  `issues.md` with the counts, never with the findings' files.
- **A run without a structure index goes on.** An `unavailable` index and an `unbound`
  manifest (stage 01, steps 2 and 5) are no errors to work around: record the reason in
  `issues.md`, go on without the index and say so in your final summary. Do not get the
  tool another way. Four things end the run there, with the reason. `index=require`.
  With `index=on` as well, the reason `source_untracked` for a file that is not
  your own leftover (`source_reason` of an `unavailable` answer, `reason` of an
  `unbound` one): no job starts beside a file that is no test, is in no commit and
  that no rule ignores, and it is the user's to commit, remove or ignore, so end the run
  at stage 01 with the file's name as the reason. An answer whose `next_step` says that a
  review of the checkout is refused for the same reason (`source_incomplete`,
  `source_submodule`, `source_not_committed`, a link that leads nowhere). And a
  supplied manifest that carries
  an earlier version's block and gets no bound copy (stage 01, step 3): no plan reads
  it, with an index or without.
- **A job that paused because its compute node cannot be used waits for the queue.** Its
  record says `status` `paused` and `waits_for` `check_executor_unavailable`, and its
  last event says which it was: the scheduler gave no answer to a submission (the job
  had asked it for the batch by its name, and had sent the batch again, twice at most,
  where the scheduler said that it has no such job), refused one, did not start a batch
  within the time it may wait in the queue, stopped
  answering, ended the scheduler job a batch ran in, or showed several jobs of one
  batch's name; or a batch ended on its node without a result, ran out of the time
  it had asked for, or was ended by the scheduler for its memory (below). Where the job
  does not know which it was, the event says what the
  scheduler's command said. (A batch that needs GPUs and gets none pauses nothing: its
  checks are recorded as not run, or its claims as not measured, and the job goes on.
  Record it in `issues.md`, and neither resume nor submit again for it. Stages 03–06
  say when a job stops for its GPUs all the same: the last event then names the check
  and how many it asked for.) Do not move
  its checks to this machine at once: resume it as it is (`resume_execution_job` with
  `allow_execution=True`), and when it pauses for the same reason again, wait a few
  minutes and resume it again, because a full queue, a scheduler that does not answer
  and a node that is down all pass. A request the scheduler refuses every time (an
  account, a partition or a QOS it does not take, a partition of GPU nodes that takes
  no batch without a GPU) does not pass by waiting: tell the user what the event says
  it answered, and record it in `issues.md`. For the last of these the correction is
  `"gpus": 1`, and for a request for GPUs in a form or a number the site does not take
  `"gpu_request"` or `"gpu_minimum"`, each in the `check_executor` of a new submission
  (stage 01, step 9), which a running job cannot be given. Where the scheduler's words
  name such a correction, find the value as step 9's page says, cancel the job and
  submit once more with it; record it in `issues.md`.
  A batch that the scheduler ended for its memory does not pass by waiting either (the
  job had sent it once more with half the checks at once, or it ran its checks one at a
  time), and is no reason to move the checks to this machine, where as many of them at
  once would hold as much: the job's message offers no such move, and a resume asks for
  the same memory. Tell the user what the event says, cancel the job and submit once
  more with more memory for a batch or with fewer checks at once in as much, as said
  below for a job that ends so in its freeze; record it in `issues.md`.
  Where the event names another end first (the queue, the node, the batch's time) and
  says that the scheduler had ended that batch for its memory before, resume as for that
  end, and after its third pause do not move such a job's checks to this machine either
  (a resume sends the batch with as many checks at once again, and the job's message
  offers no move): leave it paused and end the run with that pause as its result, or
  cancel it and submit once more as just said.
  Only when it has paused for that reason three times in a row, resume it with
  `checks_local=True` and record that in `issues.md`: the original's baseline is then
  captured again on this machine, and the job's checks run here from then on. A job of
  the fixed strategy cannot be moved (the resume says so), nor can the main job of a
  pair, whose checks stay on a compute node (the main job of a local pair never pauses
  so: its checks run on this machine from the start), nor a job whose checks need a GPU that this
  machine has not (`"gpus"` in its `check_executor`, or checks that declare some). Leave
  such a job paused after its third pause, record it in `issues.md`, and end the run
  with that pause as its result: your final summary says what the scheduler did not
  serve, and that a resume of the job goes on from there.
  Before its contract is sealed a job does not always pause for its node (for its scope
  baseline it can: below). With the default executor it then takes this machine by itself,
  captures its baseline again here and says so in an event (code `checks_moved_here`):
  nothing is yours to do, record it in `issues.md`.
  Where it could not take this machine, the job ends `failed` there and its error says
  which it was: its `check_executor` names `slurm`, its checks need a GPU this machine has
  not, the scheduler did not show that the batches the job had sent are gone, or the
  scheduler ended a batch for its memory (a second time, after the job had sent it once
  more with half the checks at once, event `batch_halved_for_memory`; or once, where it
  ran its checks one at a time, or where the request that was sent once more ended
  another way, which the error then says beside what memory had done). Such a
  job cannot be resumed, and its review answers a second `submit_execution_review` of the
  same selection with that job. So stop the review (`stop_execution_review`) and start a
  new one for the same selection, after what the error names is out of the way. Where it
  says that a batch ran out of the time it had asked for, the scheduler is not what
  failed, and the same request runs out again: start the new review with a longer time
  for a batch (`"time_minutes"` in the `check_executor`, more than the minutes the error
  names) or without `"kind": "slurm"` (which does not help where the error also says
  that memory had ended the batch before: no setting moves such a job to this machine),
  and do not ask the scheduler anything first.
  Where it says that the scheduler ended a batch for its memory, the same requests end
  the same way too: start the new review with more memory for a batch (`"memory_mb"` in
  the `check_executor`, more than the megabytes the error names), or with fewer checks at
  once in as much memory: fewer than the smaller of the two numbers the error names
  (`"workers"` in the `check_executor` where the batch was one of checks, `"max_workers"`
  in `check_validation` where it was the knockout matrix, as the event
  `batch_halved_for_memory` says) and `"memory_mb"` at the megabytes the error names,
  since without it a job asks by the most it runs at once (step 9), which may then be
  less. Where the error says that the batch ran its checks one at a time, it names no
  such numbers, and only more memory helps. Do not ask the scheduler anything first.
  Where the error says that the request that was sent once more ended another way, only
  the first of the two numbers was seen to hold too much: fewer than that one is what
  the error asks for, and what ended that request has to be out of the way as well (a
  longer time for a batch where it ran out of its time; for any other end the
  scheduler's answer to step 9's question, as follows). For
  every other cause ask the scheduler step 9's question (`sbatch --test-only`) until it
  is accepted again, a few minutes apart and three times at most, then start the new
  review as the first was. Submit once more and record it in `issues.md`. A job that
  fails the same way again ends the run with
  that as its result. (A moment in which the scheduler's client cannot read the cluster's
  configuration does not end a job any more: the job starts the command again by itself,
  four times over about four minutes, and says so in `batch_client_failed`.)
- **A job that paused because the original changed under its first baseline is corrected
  or resumed, once.** Its record says `status` `paused` and `waits_for`
  `original_changed`, and the pause's message names in brackets what changed: `native`
  (a shared library appeared or changed anywhere in the original's worktree, ignored
  build output included), `tree` (a file Git does not ignore), `inputs`, `environment`.
  Nothing of that capture was kept. Where a check of your manifest builds in the tree
  it runs in (`cargo test` leaves `target/` and, without a committed lock file,
  `Cargo.lock`), a resume meets the same change: cancel the job, make that check build
  outside the tree (in a copy of it, or with the tool's build directory under the
  manifest's `cache_directories`), plan again and submit once more in a new review.
  The trial does not show this: it runs on private copies. Where no check of yours
  writes there, resume the job as it is, once. A job that pauses so again ends the run
  with that pause as its result. Record it in `issues.md`.
- **A job whose checks cannot be executed here, or whose controller's agent left a stop
  unanswered, pauses too, whoever attends it.**
  `waits_for` `checks_unrunnable`: as its freeze started, before it created or observed
  anything, the job found checks that declare GPUs where none can be used: its
  installation checks and preparation recipes, which always run on this machine, or,
  where the job's own checks run on this machine too, every check that declares them.
  Do not resume it with `exclude_unrunnable=True`: the job would then run without those
  checks for good, which is turning checks off and its owner's decision (the main job
  of a pair refuses it). Nor is it the last resort that the point on turning a check
  off allows: the job has done nothing yet but try its runners, so a run that ends
  here loses nothing. A resume as it is (`resume_execution_job` with
  `allow_execution=True`) calls no model and looks again where the checks can run: a
  compute node that could not be used may be back, and where nothing changed the job
  pauses again at once. So resume it as it is, a few minutes apart as for the node
  pause above, and when it has paused for that reason three times in a row, record the
  pause in `issues.md`, leave the job paused and end the run with that as its result.
  Your final summary says how many checks the pause names and the two ways on: resume
  the job with `exclude_unrunnable=True` (none of them runs then: behavior checks are
  no criteria, which leaves the original's baseline unverified, a gap; the owner's
  delivery and installation checks are not run, a gap; preparation recipes are left
  out), or run it where a GPU can be used.
  `waits_for` `controller_unavailable`: the job reached a stop that would end it for
  good (its original baseline is no usable oracle, or a comparison saw frozen inputs
  change) and that its controller's agent may override, and the agent did not choose.
  What the job has made is kept, and a resume decides nothing that is its owner's. The
  pause's message says which of two cases it is. `The controller's agent did not answer
  at a stop it may override`: the agent gave no usable answer or was asked no more in
  that launch, and a resume asks it again. Resume the job as it is; when it pauses for
  the same reason again, wait a few minutes and resume it again; when it has paused
  for it three times in a row, record that in `issues.md`, leave the job paused and end
  the run with that as its result. `The job stopped before its first comparison`: no
  round is held there, nor in a draft job, so no agent is asked, and a resumed job
  takes the step again (in its freeze it captures its baseline once more), which gets
  it further only where the cause has gone. Resume it once; when it pauses so again,
  record it, leave the job paused and end the run in the same way. In both cases the
  pause's own message goes into your final summary.
  Where the job you leave paused is the main job of a pair, its draft job is not held
  by that pause and writes on: say so in the summary, with its id
  (`pair.partner_job_id`). Where the job that pauses with `controller_unavailable` is
  the draft job of a pair, do not resume it and do not end the run: the main job finds
  it stopped at its import and writes the first implementation itself (stages 03–06).
- **A job that paused for its scope baseline stays paused.** The pause is the one stages
  03–06 describe (`waits_for` `scope_failures`: one run of the scope baseline found more
  than five checks of kept capabilities that need something the selection removes). Do
  not resume it and do not cancel it. Record the pause in `issues.md`, leave the job
  paused, and end the run with that as its result: your final summary says what the scope
  baseline found (the counts and the capabilities, from the job's events and the run
  page) and the two ways on: resume the job as it is (the delivery then carries as gaps
  of the scope the checks a candidate fails only as the scope baseline shows them failing,
  and the others stay their authors'; where its tree attributes no check, all of them
  do), or cancel it, correct the selection or the manifest and submit again. A job that
  found five or fewer goes on by itself and needs nothing. A draft job that paused by
  itself is left paused as well: record it, and go on with the main job, which makes its
  own scope baseline and pauses by itself where it finds the same. Resuming the main job,
  as you do when it waits for its compute node, leaves that draft job paused (the main
  job's record says so, code `draft_not_resumed`), and you do not resume it by its own id:
  the main job writes the first implementation itself, and its import then ends the draft
  job. Your final summary says that the draft job paused for its scope baseline and was
  not resumed, and what that scope baseline found.
- **A job that paused at the end of its run time stays paused.** The pause is the one
  stages 03–06 describe (`waits_for` `budget_exhausted`, or `token_budget_exhausted`).
  Do not resume it, as it is or by either of its ways on: the run time a job has bounds
  what the run may spend, so how much to add to it (`extra_seconds`, `extra_tokens`) is
  no number of yours to choose, and the job paused instead of delivering a candidate
  that still fails checks so that its owner decides that (`deliver=True`). Do not
  cancel it either. Record the pause in `issues.md`, leave the job paused, and end the
  run with that as its result: your final summary says what the pause's event says,
  how far the job got (from its events and the run page), and the two ways on with
  their arguments, as stages 03–06 give them. Where the job that paused so is the draft
  job of a pair, record it, leave it paused, and do not end the run: the main job finds
  it stopped at its import and writes the first implementation itself (stages 03–06).
- **A baseline that is no usable oracle is corrected once.** The event is the one stages
  03–06 describe (code `baseline_unusable`, when `capture_baseline` ends, minutes after
  Submit; in a pair both jobs capture, and the draft job, which captures first, says
  in its own record what it found). A draft job's `draft_designs_no_tests` cancels
  nothing: record it once. Its `baseline_unusable` is the early notice this rule acts
  on, unless it names nothing but the checks that declare `gpus` on a machine without
  one (stages 03–06). A job that goes on with such a
  baseline spends its test design and its authors on a delivery that verifies nothing, and
  nobody is there to say which of the two ways to take. So where the fault is in your
  manifest and the job's `baseline-result.json` lets you name it (a check the original
  itself fails or prints differently on every run; a `runtime` audit the original itself
  violates, as a package does that registers its dependencies under its own name, which
  the audit reads as its modules from outside `allowed_roots`; a selected leaf without a
  valid test while test design is off; with the design on, leaves without a valid test
  are no fault of the manifest: the job designs their tests where it can (step 6) and
  settles by itself what
  still has none when its freeze ends), cancel the job (`cancel_execution_job`;
  cancelling the main job of a pair cancels both), correct the manifest of step 4 of
  stage 01 and submit again. Do that once, and not at all for a `no_behavior_contract`
  whose only cause is selected leaves without a check (the job's
  `execution-readiness.json` holds no issue but `selected_leaf_checks_missing`) while the
  design is on and the option is not `rewrite`: the job settles those leaves by itself
  (not one you carried, which wants its exemption: step 11),
  so let it go on, and the capture after its settle, the last before its seal, is the
  one that counts. When the second submission's baseline is no
  usable oracle either, or you cannot name a fault of the manifest, let the job go on: it
  delivers with its gaps. Either way add an entry to `issues.md` (the event's text, the
  checks it concerns, the fault as you judge it, what you changed, the ids of the
  cancelled jobs) and say in your final summary that the run was submitted twice. The
  events `tree_dependent_output` and `tree_dependence_not_asked` cancel nothing: record
  them and let the job go on. Neither does `baseline_fingerprint_incomplete`: it costs
  one more capture of the original's baseline and is no reason to cancel a job.
- **A refused `pair="on"` becomes one job.** When the review or your Submit is refused with
  an error that says `pair on`, start the review again with `pair="off"` (after a refused
  Submit stop that review first, and link the new `review_id` as stage 02 says) and submit
  it. Put the error into `issues.md` and into your final summary, as the reason the run
  was one job although the user asked for two. One refusal is settled first, and the
  pair submitted again: checks of selected capabilities that declare GPUs on a machine
  without one, whose capabilities step 11 of stage 01 keeps or leaves out. A machine
  without a scheduler refuses
  nothing of this kind for what its sessions can see: there `pair="on"` is a local pair
  (stage 02), and what is still refused is a scheduler that is installed and cannot be
  used (also where the `check_executor` keeps the checks on a machine that has one),
  Windows, such checks that are still selected, and a second clone
  that cannot be made.
- **With Codex runners, say what the sessions could read.** A job with `agent=codex`
  has no list of paths to hide: its sessions read everything on the machine but the
  job's own state, the original checkout, the account's logins and the agents' saved
  sessions. Where the machine holds other copies of the project or earlier rewrites of
  it, write into `issues.md` before the Submit where they are, go on, and say in your
  final summary that the job's sessions could read them: what they wrote is then
  weaker evidence of a rewrite from the contract, in that one respect.
- **What the run keeps, leaves out and could keep is said without being asked.** Nobody
  reads a suggestion during the run, so put it where it is read afterwards. In the
  summaries of stages 01 and 02, in `issues.md` (under "Kept code and candidates") and
  in your final summary: what is kept, from the conversion's `carried` and then from
  the receipt's ("Kept as the
  original's: N files, T tokens (S% of the source), by reason: ... . The whole
  repository cannot go below F%; with the rewritten part at its target it comes to
  P%."; where `left_out` is there, how many kept files the selection leaves out, and
  of which capabilities), what could be kept (the conversion's `carry_candidates`, and
  the receipt's, which the review page shows too: one
  line for each kind with its files, its tokens and the text to type; for `hinted` the
  libraries, and why you kept nothing of them), what step 11 kept and
  what it left out, by group and with the reason, and, under `untested=drop`, the one
  consequence that step 11 states. Apply `untested=` as the user gave it, `keep` where they
  gave nothing: it is their option, and no reason to ask. A conversion that refuses a
  path of `carry=` which matches nothing is no error to work around: the run ends at
  stage 01 with the refusal as the reason (step 4).
- **What a job settles when its freeze ends cancels nothing.** The job keeps or leaves
  out by itself what its freeze finds unverifiable (stages 03–06; its tool
  `settle_untested`; the events
  `untested_capabilities_carried_in_freeze`, `untested_capabilities_dropped`,
  `untested_capabilities_kept_for_checks`,
  `untested_environment_advice`), and stops repairing a capability with the paths to
  keep next time (`carry_suggested`). Do not cancel, correct the manifest and submit
  again for any of them: record each with its counts and names in `issues.md` and say
  it in your final summary, the capabilities that are not in this edition first, then
  what was kept by group with the advice for what the test environment is to blame
  for, then the suggestions and a join that stayed broken. A job
  that stops because everything selected would be kept or dropped ends the run with
  that as its result.
- **A file whose size cannot be measured is carried.** Where a plan's answer names
  `unmeasured_files` (stage 01, steps 3 and 5), put every path it lists into the
  manifest's `carry` and plan again; where `more` says that the list is cut, read the
  rest from the plan file (`size_measurement.excluded_files`, category `unmeasured`).
  Nobody is there to say that such a file should go, and a carried file changes
  nothing of what the project does. Record in `issues.md` which files you carried and
  how large they are, and say it in the final summary: they are in the delivery as the
  original has them, and no size figure counts them. A path that says `link` (in the
  plan file: `link` on its entry) is a symbolic link: do not put it into `carry`, the
  plan refuses it there, and carrying the file it points at does not clear it. Carry
  the others. Where the plan then still names a link, nothing a run may do clears it:
  it is in the commit, and the commit is the user's. End the run there with that as
  its result, before any review is started, and say in `issues.md` and in the final
  summary which link the user has to replace by the file it points at or to remove.
- **A Submit refused for a check that no job can freeze is corrected in the manifest.** The
  refusal names `check_inputs_unavailable_in_commit` (a check input that no job can
  fingerprint, because the commit holds a link on the way to it, or a link in an input
  directory that leads out of it) or
  `check_freezes_production_source` (a check whose inputs, or whose command where it
  compares exit codes, name production source), with the check and the paths. Both stop
  every job whatever is selected, so do not submit the same manifest again: take that input
  out of the check or narrow it to the files that leave the link out (for the second, compare
  the check's output instead of its exit code where only the command names the file, take
  the file out of the check's command and inputs, or leave the check out; and where the
  file is the project's own test tooling, the script its tests are started through and
  what that script loads, as `node ./scripts/jest/jest-cli.js` of a project that wraps its
  test runner, keep the capability that owns it as the original's: its files under
  `carry`, the capability in `"carried_capabilities"` with the reason `needed_by_scope`
  and in `locked`, as stage 01, step 3 says; a carried file is the original's in every
  candidate, so the check freezes nothing an author writes, and no author can weaken
  the tooling the checks run through), then stop the review,
  start a new one on the corrected manifest and submit it. Record it in `issues.md`.
  `check_notes` in the receipt of a review is no refusal (stage 02 says what to do).
- **A Submit the scope check refuses is lifted by the selection or corrected in the
  manifest.** Under `mode`
  `block` (stage 02) the tool's error says `The scope check refuses this selection`,
  with the classes that hold (`kept_uses_removed`, `bind_missing`) and the files the
  findings name. Read them. Correct the manifest of step 4 of stage 01, never the bound
  one, in the way step 3 says for the class (keep the capability, declare the dependency
  or move the file; bind a manifest that could be bound), then stop the review, bind and
  plan again, start a new review and submit it. Where keeping the capability a
  `kept_uses_removed` finding names is the whole correction, the review that is open
  takes it as it is: submit again with that capability in `locked`, which changes no
  manifest and needs no new review, and name the capability in your final summary as
  one the check made you keep. The receipt's `scope_check.closing.locked` is that
  list for every finding at once, and the refusal's `detail` repeats it to the owner.
  Capabilities kept so on an open review are selected, so rewritten; to keep them as
  the original's instead (stage 01, step 3) the manifest changes, which needs a new
  review: do that before the review is started, where the plan's own check shows the
  same findings. Submit the same selection again with
  `scope_reason` only where the
  user's own instructions for this run let the job start as selected: they said to
  start this scope whatever the check finds, or said that the use in question may be
  lost. `unattended=on` alone is no such instruction, and a reason is no way around an
  error: it is the owner's word, passed on. One case is covered by the options
  themselves: `bind_missing` for a manifest that this run leaves unbound on purpose,
  because the user turned the index off and the review read an earlier run's index in
  its state root, or because the bind answered `unbound` for a reason that only a bind
  finds (steps 2 and 5 of stage 01). Such a run goes on unbound by the meaning of
  `index=`, so there the reason is that the manifest runs unbound, with the user's
  option or the bind's `reason`. A manifest the user supplied (step 3 of stage 01) is
  not corrected here either: of the ways above, the pin with `locked` and the bind are
  open to you, since neither changes the supplied manifest, and a reason only on the
  user's own instructions, as for any manifest. A
  reason is one or two sentences: the uses that are meant to be lost and whose
  instruction that is, or why the manifest runs unbound. It is kept
  with the job. Put into `issues.md` that you gave one and for which classes, with their
  counts; the reason's words and the findings go into your final summary and stay with
  the job (`issues.md` lies where a session of the job can read it).
  Never give a reason for a finding you have not read. Where the manifest cannot be
  corrected and the instructions do not let the job start as selected, end the run
  there with the refusal as the reason. Under `mode` `report` nothing is refused: what
  the check holds against the submitted selection is in the job's first events, and
  belongs in your final summary.
- **A cluster setting you could not settle is left out** (stage 01, step 9): pass
  `check_executor` without that key, so that the scheduler's own default applies, and say
  in your final summary which one it was and why. Say there where the job's checks ran:
  the account, the partition and the QOS they were submitted with and which of them you
  found, or that they ran on this machine and why.
- **Add no characterization checks that the invocation did not ask for**: there is
  nobody to ask. What it asked for goes to the input branch, never to the user's. A
  repository without tests needs none and is no reason to stop: its checks are commands
  in the manifest and the tests the job designs (**Before starting**).
- **An event that names what a job cannot verify cancels nothing**
  (`unverified_on_original`, `design_environment_missing`,
  `untested_capabilities_rewritten`, `candidate_preparation_given_up`,
  `carried_modules_not_importable`, `carried_joins_checked` with names still missing,
  `batch_gpus_not_had`, and in a local pair `check_rerun_after_signal` and
  `beside_draft_job`): the freeze is not taken
  again for it. Record it
  with its counts in `issues.md`, let the job go on, and say it in your final summary
  with what a next run repairs first.
- **Prefer a workaround in settings.** A change to nanolize's own code does not reach this
  session's server, and a job cannot be resumed by other code than the one that started it:
  a job directory that was made under another tool contract is refused at its resume
  before it takes a step, sealed or not ("The job was submitted under another tool
  contract than this runtime's ..."), and the way on is a new submission of the same
  selection.
  Where only the code differs and both run by the same operation contract (the job's status
  then carries `adopt_runtime_available`), the job's owner can take it onto the code that
  resumes it with `nanolize job-resume <review_id> <job_id> --state-root <state> --allow-execution
  --adopt-runtime`, once the job has stopped (it is refused while a worker runs the job); that is
  the owner's decision and no step of a run, and no MCP tool takes it. A job that its owner
  took so stays the job of the run that submitted it: that run's session follows it to its
  end (stages 03–06).
  After a code change the server is restarted and a new review and job are started. Make
  such a change only on a local branch, one commit for each workaround, push it nowhere, and
  record it in `issues.md`.
- **Never work around by turning a check off or relaxing an acceptance criterion.** If
  nothing else lets the run go on, go on, and say in `issues.md` and in your final summary
  exactly which criterion was relaxed. Widening the performance tolerance, or turning
  performance acceptance off, so that a job passes is relaxing a criterion too. A job
  that stays slower than the user allows needs no workaround: it delivers with the gap
  `performance_not_preserved`, and that is the result to report. So is the gap
  `performance_not_measured` of a job whose claims should have been measured and were
  not: taking a claim out of the list so that the gap goes is relaxing a criterion.
- End with the summary the last section asks for, and the entries of `issues.md`.

Without that statement none of this applies: stop and ask as the sections above say.

## Finish

Tell the user where the tests of the run are, with the two branch names (the receipt's
`input_branch` has the first, with the files). Their own branch has no new commit. The
input branch, `nanolize/input-<id>`, holds the recovered test files and the ones written
at their request: `git log nanolize/input-<id>` shows the commits, `git checkout
nanolize/input-<id> -- <paths>` takes the files into their checkout. The result branch
(`result.branch`) holds those, the rewritten code and the tests the job designed, under
`tests/nanolize_contracts/` (or, for a project whose test runner collects no file there,
in the `nanolize_contracts/` directories beside its own tests that the job's event
`designed_tests_placed` names).

`close_input_branch(path=<the worktree>)` removes the input worktree and keeps the branch,
with what was committed on it. Call it when the user asks for the worktree to go, or
asks you to stop the run's page and review, after `stop_execution_review`; otherwise
leave it, and say in your summary that it is still there and which call removes it. A
call that is refused names who still needs the worktree (a job that runs, can be
resumed or has resources to release, the running review) or the files there that are
in no commit: say so, and commit with `open_input_branch` what belongs to the run
(what the run itself left, `.nanolize` and caches, stops nothing). Pass
`delete_branch=True` only when the user asked for the branch to go, `force=True` only
when they said that what lies uncommitted in the worktree may be deleted, and
`give_up=True` only when they said that the run is given up: it lets go of a job that
has ended and could still be resumed, never of one that runs or has resources to
release. A reset of the repository (`nanolize reset`) is another matter: it removes
the run's input worktrees and input branches with the test files committed on them,
as it removes the jobs' result branches, so a user who wants those tests merges or
copies them first. Its dry run and its result name each branch with the commit it was
at and, where no other branch holds that commit, the command that brings it back: tell
the user those lines.

Leave the run page and review running unless the user asks you to stop them with
`stop_run_dashboard` and `stop_execution_review`. Running jobs continue independently,
and the saved run record stays in `state_root`. After delivery, tell the user that
`$nanolize stop` (the `stop_nanolize_processes` tool) stops everything nanolize left
running once they are done with the page, including MCP servers of older versions. Say
with it that this is everything of theirs on the machine and not this run's alone: a job
another run still has going is cancelled (`resume_execution_job` resumes it only if it
reached its first checkpoint), and other runs' pages and review services stop.
`stop_nanolize_processes(dry_run=True)` lists what it would touch and signals nothing;
`stop_run_dashboard` and `stop_execution_review` stop only this run's.
