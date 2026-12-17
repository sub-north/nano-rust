# Select a functional graph, then rewrite it

nanolize has one graph-based execution workflow. The user chooses **which capabilities
to keep** and **how small the resulting implementation should be**. Every new run
then implements the selected functional contract in a fresh authoring workspace.
No feature selection means retaining every declared capability.

| Control | What it changes | What stays fixed |
| --- | --- | --- |
| Capability selection | Explicit exclusions choose a smaller feature edition; pins preserve needed modules. Dependency constraints apply. | The original source revision and original verification evidence. |
| Token target | The desired final SOURCE + CONFIGURATION tokens as a percentage of the entire original measured inventory, using the same frozen tokenizer. | The selected capabilities. The advisory target never automatically removes another feature. |

For example, keeping every capability with a 50% target and keeping only an
inference workflow with a 30% target use the same authoring and verification
pipeline. The denominator remains the entire original repository in both cases.
The target is measured after implementation, not predicted by adding selected
original files. A graph omission is a coverage gap, not permission to omit behavior.

## Try the small pipeline

```bash
python examples/run_graph_rewrite_demo.py
# Or keep every artifact in a chosen new directory:
python examples/run_graph_rewrite_demo.py --output /path/to/new-rewrite-demo
```

This synthetic demonstration uses a fixed writer in the actual execution
pipeline. It verifies the authoring inputs, frozen behavior checks,
module origins and a real wheel installed offline in a fresh environment. No
model, indexing tool, GPU or training is needed, and no branch is pushed. The
terminal prints the result branch, measured token and source counts and evidence paths.
This demonstrates harness behavior, not automated rewrite quality on real projects.
Sizes are counted with the pinned `tiktoken==0.12.0` and its `cl100k_base`
encoding, whose vocabulary ships inside the nanolize package
(`nanolize/tokenizer/`, checked by its SHA-256 before use): counting downloads
nothing and needs no cache. The tokenizer version, rank digest, decoding
policy and independent per-file sum are frozen. There is no fallback to
character counts or another tokenizer.

## Requirements for initial authoring and every repair

The contract carries a structured `rewrite_policy`, also returned in repair
feedback and knowledge queries. Optimize the sum of source and configuration
tokens. Moving repeated logic into JSON, YAML, catalogs or another resource does
not remove its token cost; LOC remains a separate descriptive measurement.
New or changed candidate text is counted even if named as documentation, a test
or a binary asset. Only unchanged original exclusions remain exempt; renaming
runtime data to `README.json`, Markdown or an image extension is not a saving.
An unsupported new or changed binary leaves the measurement incomplete.

- Deduplicate logic and configuration, share common steps, and vectorize when
  behavior and representative performance are preserved.
- Remove unnecessary documentation and comments aggressively. Keep the minimum
  needed to prevent likely misunderstandings, functional text, and legally
  required licenses and notices. Two texts of the original are carried over
  unchanged. The first is the examples of a docstring that a retained check
  runs as a doctest. The index of the original files a call is lent names such
  objects (`docstring_examples`), and so does a failed check: the author copies
  their examples unchanged from the lent file. The second is a docstring that
  the program itself reads when it runs (a command line that prints one as its
  help or parses its options out of one), with the string constants it joins
  to one. The index names them too (`docstrings_read_at_run_time`): the author
  copies the whole docstring and the constant's whole value, character for
  character. Every other docstring is the author's to write or to leave out.
- Preserve selected behavior, existing callers, input formats, defaults and
  automatic behavior. Do not replace an automatic path with a new manual step.
- Preserve validation, errors, outputs, warnings, logging and original type
  annotations. Missing semantic facts remain explicit knowledge gaps.
- Avoid substantial performance regressions on representative workloads. A
  graph or a passing unit suite does not prove this, and by default no job
  measures it: the owner supplies comparable original/candidate performance
  checks and their acceptance criteria, or turns performance acceptance on
  (`--performance`, off by default), under which the job designs, validates
  and measures such checks itself (see "Performance benchmarks" below).
- Remove duplicate legacy implementations only after the verifier validates
  required old files and calls against the replacement. Legacy fixtures and
  original tests remain verifier-owned.
- Never invent custom configuration rules, an opcode interpreter or a DSL to
  reduce token counts. Use ordinary readable code, shared data and established
  configuration mechanisms.

These are authoring obligations, not automatic proof that every condition has
been tested. The knowledge index separates supporting evidence from unknowns;
verification reports retain missing type, compatibility and performance coverage.

## Separate understanding, implementation and verification

1. **Understand the original.** Pin a revision, build the structure index, write
   the capability manifest and bind it, review source mappings and public
   contracts, and prepare explicit original checks.
   The understanding/verifier role may read the original implementation and
   tests. The structure index supplies optional structural data; building it
   parses the source without running the project, and binding a manifest to it
   supplies no execution permission. Keep a human-facing
   capability graph and a separate private `knowledge` library. Enrich the latter
   with reviewed interfaces, behavior constraints and evidence; record unresolved
   behavior explicitly instead of inventing a complete specification.
2. **Select and freeze the contract.** Start with the usable core and its dependencies selected; use the All features preset for an explicit full-scope request. The
   user may exclude optional modules while preserving a valid dependency scope.
   Map every original production source file before execution. Prepare usable
   checks for selected source-bearing leaves and at least one retained output
   comparison. Mixed original checks need separate retained-scope adaptations,
   with explicit test-node mappings, prepared and frozen on the original before
   rewriting. Knowledge contracts that span retained and removed capabilities
   also require explicit scope review; they cannot silently disappear. Every
   usable retained check must pass on that original revision.
3. **Start a fresh implementing agent.** The runner receives a new Git repository
   without original tests, history or remotes. Its
   `.nanolize-rewrite/contract.json` and its private semantic knowledge
   package describe the selected capabilities and their obligations, without
   original source or test bodies. For each author call the job lends, read-only
   under `.nanolize-rewrite/reference/`, the original's source and resource files
   of the capabilities that call works on, of those they depend on and of the ones
   above them in the capability tree, a resource file only where it lies beside
   source that an author writes (one that lies beside capabilities the job keeps
   whole as the original's alone is lent to no call; never a test module a check
   runs by name, never a path of the sealed protected list; at most 400 files and
   32 MB), and takes them back when the call ends. The contract's limitations say
   the same to the author (`shared.limitation.fresh_repository`). The author
   consults them and writes its own
   code: it copies no source file, function body, comment or docstring from them, but for
   the two texts its policy names (the docstring examples a check runs as tests,
   and the docstrings and string constants the program itself reads when it
   runs). Of the resource files the index lists, one that the project does no
   more with than read, print or install it as it is, where its code, a file the job
   keeps or a check does that, it delivers at its path as
   the original has it. The index lists every lent file that is not counted as
   source; one that is compiled, imported or run as part of the implementation,
   or that builds the project, is no data, and the author writes it itself.
   It neither imports nor runs
   them. It reads nothing outside its workspace. Do not resume a conversation that
   has already read the original's tests; an empty directory cannot erase prior context.
4. **Verify independently.** The verifier integrates authored files into the
   result worktree while preserving all original tests and frozen inputs.
   A file is a test by its path (`tests/`, `test_*.py`, `conftest.py`, ...)
   or, where its name does not say so, because the project's own pytest
   configuration collects it and it defines a test case: a Python file that
   matches a `python_files` pattern of the configuration file pytest reads at
   the root (a pattern that takes every Python file names none), or that is
   listed among its `testpaths`, and that holds a `test...` function or such
   a method of a class pytest collects (a benchmark suite such as
   `microbenchmarks.py` under `python_files = test_*.py microbenchmarks.py`).
   Such a file is frozen with the tests, never rewritten, and no part of the
   measured size, of the original or of a candidate; an author may not write
   a new one. Nothing else that a file holds makes it a test: a module of the
   product may import a test runner and define names that start with `test`.
   A check that freezes a file that is a test by neither rule freezes
   production source, and the contract is not sealed: name the file as tests
   are named, list it in the project's pytest configuration, or leave it out
   of the check's inputs. A check that compares exit codes freezes every
   file of the repository that its command names, as if it were among its
   inputs (`sh -n tools/run.sh` freezes the script, `python -m pkg` the
   module's `pkg/__main__.py` and `pkg/__init__.py`); a check that compares
   output freezes its inputs only, so comparing the output is the simplest
   way out for a file that only the command names. The readiness audit
   applies the same rule before a job exists, to what every check of the
   manifest reads (the baseline freezes the inputs of retired and mixed
   checks too): such a check is the issue `check_freezes_production_source`,
   with the check and its files, and no job is submitted with it. One case
   needs none of that: a test module that a
   check runs by name. A file that is production source by its name is
   frozen as the original's when a check's pytest command names the file
   itself (not a directory that holds it, not the value of an option), it
   defines a test case pytest collects, and no production file imports it
   (import statements, and the entry points of the project's packaging). It
   stays in the production inventory and in the measured size, of the
   original and of every candidate, which holds it unchanged; what an author
   writes there is left out. The seal's result, the job's rewrite evidence
   and the author's `verifier-files.json` list such files under
   `frozen_test_modules`. This lets a test module that nothing imports stay
   in candidates as the original wrote it, with any other code it holds:
   that is what the three conditions bound. Frozen files are
   ordinary files, with two exceptions, both links that lead straight to
   what they name (a link that passes another link is refused, since only
   the link itself would be frozen and the delivered one would lead
   nowhere). A license notice that is a link to an ordinary file of the
   repository (`docs/license.md -> ../LICENSE`) stays that link, and its
   target is frozen with it; a notice linked to source or to a file outside
   the repository is refused. A link in a directory of tests that leads to
   another directory of tests of the repository
   (`tests/certs/valid/ca -> ../expired/ca`) is part of the snapshot as one
   entry, its link text: it is frozen, kept by integration and delivered as
   that link, and the files it leads to are frozen where they are. A
   directory is one of tests by a part of its path (`tests`, `fixtures`,
   ...), not by a name that starts like a test (`pkg/test_support` is
   production), and the snapshot has to hold it whole: a link to a directory
   that Git ignores, or of which a file is excluded, is left out. A
   directory link out of the repository, into production or from production
   is left out too; each such link is a warning and makes the snapshot
   incomplete. A check that names a directory among its `inputs` has a link
   inside it fingerprinted by its text when the link stays inside that
   directory (what it leads to is fingerprinted where it is); a link that
   leads out of the directory cannot be fingerprinted, and the error names
   the check, the input and the link. Where an upstream commit proves a
   check's original role, a link among the check's files is compared by its
   text: one pointed elsewhere since then is a changed file.
   Ignore rules, pytest settings, the configuration of tools that launch the
   checks and original files under unmeasured directories (build, dist, env,
   target, vendor) stay verifier-owned: generated copies are left out and
   reported, generated pytest sections are replaced by the original ones, and
   generated files that the ignore rules match are still delivered. The
   test-runner and tox settings the verifier keeps or restores name files of
   the original (a tox table restored into `pyproject.toml` says
   `-r profiler/requirements.txt` and runs `profiler/profiler_script.py`).
   The lists of requirements and constraints that an installer is given
   there stay verifier-owned with the settings: a file after `-r`, `-c`,
   `--requirement` or `--constraint` in a tox `deps` value or in a command
   that runs pip (`pip`, `python -m pip`, `uv pip`), and the lists such a
   list names in turn, is frozen like launcher configuration, named in the
   notice and present in every candidate. Nothing else is kept for being
   named: not a file another tool is given after the same options
   (`alembic -c alembic.ini`, `cp -r public/index.html`), not a
   `requirements.txt` a command merely mentions, and never a build file
   (`pyproject.toml`, `setup.py`). Any other file those settings name (a
   script, a data file, a tool's configuration) is the author's to write,
   and whether it does follows the selection. Where a candidate holds no file at such a
   path, the integration record names the path under its configuration file
   (`unresolved_configuration_references`, absent when there is none), the
   job says so in an event, a repair outside a job in its report, and the
   author's next feedback lists the paths under the same name, so that a
   repair writes those that belong to its capabilities; a path of a
   capability outside the selection stays listed. Nothing of tox is parsed
   for this: a word of the settings counts when it is the path of a file of
   the original, read from the directory of its configuration file. Words
   are split as a shell splits them, so a path with a space or an `&` in it
   is one word where a command gives it as one: an argument of a command
   given as a list (`["pip", "install", "-r", "requirements/dev tools.txt"]`),
   or a quoted part of a command given as one string. Nothing inside such an
   argument or inside quotes ends a word or a command. The
   author's workspace names the paths the verifier fills itself
   (`.nanolize-rewrite/verifier-files.json`: license notices, files the checks
   read, test directories, never a test's own name). A file an author writes
   where the verifier provides its own (a `LICENSE`, a README a check reads) is
   left out and reported as well, and so is any file put into a directory
   that a check names whole among its `inputs` (it would change that check's
   frozen fingerprint; the notice lists such a directory, and a directory of
   tests, as one entry ending in `/`). The next feedback lists what was left
   out under `ignored_files`, as long as the files are still among the
   drafts; a test, or a file the manifest carries, is still a rejected
   attempt. The notice is a frozen input like the contract: an author that
   changes it has changed its frozen inputs. A file that other tools run or
   obey when they find it in a repository is never part of a candidate (the
   next feedback names it under `ignored_files.tool_files`, and a repair
   outside a job in its report's `ignored_tool_files`): an
   agent's instructions and settings in any directory (`CLAUDE.md`,
   `AGENTS.md`, `.claude/`, `.codex/`, `.cursor/` and the like), and a
   service's or an editor's files at the top of the repository (`.github/`,
   `.gitlab-ci.yml`, `.vscode/`, `.pre-commit-config.yaml` and the like;
   `rewrite.acted_on` is the rule). What an author writes there is left out,
   nothing is refused for it, the integration record names it
   (`ignored_tool_files`) and the job says so in an event. The original's own
   files of this kind are not carried over either: an instruction file would
   steer the next agent that works in the tree, a judge of the job among
   them, and a workflow would run under the owner's account at the first
   push. A project whose product is such a file names it under `carry`. The
   same rule decides what planning asks for. Such a file of the original is
   no production source: no capability maps it (a manifest path that names
   one is refused), and `discover_capabilities` lists these files apart
   under `tool_files` (a plan does not: a saved plan has to equal what is
   recomputed from its frozen inputs, and plans saved before lack the list). One that would be source by its suffix
   (a script under `.devcontainer`) is on neither side of the size
   comparison (the measurement's category `tool_file`). The measurement of
   the others is what it was: a tool's configuration file (a workflow under
   `.github`, `.pre-commit-config.yaml`) counts as configuration of the
   original although no candidate holds it, and its documentation is
   documentation. A
   candidate holds one only as the original's: where a check freezes it
   (the file is among the check's `inputs`, or the check compares exit codes
   and its command names the file; a file that is no production source may
   be frozen) or the manifest carries it. A retained check that reads such a
   file, or a directory of them, that neither holds fails on every
   candidate. The readiness audit reads the words of the check's command
   and cannot tell a read from a name that is only passed on
   (`--ignore=.github`, `find . -path ./.github -prune`), so what it finds
   is a note and refuses nothing (`check_names_tool_file` under the
   audit's `notes`, with the check and the files): the receipt of a review
   names them to its owner (`check_notes`), the review page says how many
   checks of the default selection there are, and the job's
   `execution-readiness.json` keeps the note. Output in
   unmeasured directories or modules that would shadow what the checks import
   are rejected attempts, with feedback naming every path. It
   compares selected behavior with the original baseline. Retired checks remain
   recorded as out of scope, not passed; mixed checks remain distinct from their
   retained adaptations. Public interfaces and selected behavior remain required
   even when internal files are merged or reorganized.
5. **Repair without changing scope.** The author receives bounded diagnostic
   statuses without test bodies or expected-output dumps, and reads the
   original source files its call is lent. The repair of a failed check is also
   told what the failed assertions of its failing cases compared and, of a
   check that Jest or vitest ran, the message of an error that a file of its
   tree raised and a module that was not found, and, of such a check or of
   a step that builds the project, a file of that tree that the project's
   transform refused (the contract's limitations say so where a check of
   the plan asks for either runner's own report or the selected source is
   all of the Node ecosystem); see
   [What a repair is told](#what-a-repair-is-told).
   Completed failing comparisons automatically trigger another repair by default.
   Rerun all retained checks, including previously passing ones, after each change.
   Unrun or inconclusive checks are unverified for repair decisions and do not
   trigger code repair; original verifier and job failure statuses stay unchanged.
   Attempts reuse the same selected scope, baseline, checks and total budget.
   Do not lower assertions, retire additional capabilities or recapture an
   altered baseline to obtain a pass or reach the requested percentage.
6. **Report the actual outcome.** Report selected and removed capabilities,
   behavior results, installation results and measured source/configuration tokens separately.
   Missing coverage and skipped or incompatible checks remain unverified. A
   passing check set establishes only the observations that were actually run.

The workflow itself is **separation of supplied inputs, not an OS-enforced read
sandbox**: what keeps a session from reading beyond what it was given is its
runner. A Codex session that nanolize starts in a sandbox mode cannot read the
job state or the original checkout (see "What a Codex session may read"), and
the Claude Code adapters confine their sessions themselves. Any other runner
the owner names retains its host permissions and must obey the input boundary.
Checks run confined where the machine has a usable bubblewrap and with their
host permissions elsewhere (next section). Stronger isolation requires an
environment that cannot access the original checkout or verifier state. Do not
claim shared filesystem execution prevents every possible external read.

### Where a check runs, and when its report is not taken

A check runs the code under test, and for a candidate that is code its author
wrote. Three things stand between that code and a pass it did not earn.

**The sandbox.** Where the machine has a usable bubblewrap (`bwrap`), every
check runs inside it (`nanolize/check_sandbox.py`), for the original's baseline
as for a candidate:

- the machine read-only, with its devices and, where the machine allows it, a
  process namespace of its own;
- no network but a loopback interface of its own, unless the check says
  `"network": true`;
- a temporary directory and a home directory of its own (`TMPDIR=/tmp`,
  `HOME=/tmp/home`, unless the check's `env` names them), which go when the
  check has ended, and an empty directory in place of the machine's and the
  account's other temporary directories (`/var/tmp`, the account's `TMPDIR`):
  programs keep sockets there;
- nothing of the job's state root and of the original checkout, which the job
  names to the processes that run its checks (`NANOLIZE_PRIVATE_PATHS_JSON`,
  and `NANOLIZE_PRIVATE_PATHS` beside it; a job tool called by hand names them
  too), and nothing of what every sandbox
  keeps back: the account's logins and keys, its agents' saved sessions, and
  where its own and the machine's services listen (the scheduler, terminal
  multiplexers, container engines, the message bus);
- the tree it runs in, writable.

Two things under a hidden path stay readable because a check cannot run
without them. One is the Git repository of the original checkout: the tree a
check runs in may be a worktree of it, and a build copy borrows its objects.
A check does not get that repository's object store, which holds every file
of the original as committed. It gets one made for its tree
(`nanolize/git_view.py`): every commit and tag, so that a version read from
Git is what it is outside; the directories of the commit its tree is at; and
of that commit's files those the tree holds byte for byte. A file the tree
does not hold is not in it, whatever commit the tree says it is at, and of
the repository's settings only how it is stored (not the addresses of its
remotes). The verifier makes that store from the original's own repository
and never runs Git in the tree or on a Git directory the tree names: the
code under test writes the tree, and a repository's settings name programs
that Git starts. A check that asks Git for an older file's text
(`git log -p`) fails in the sandbox. The other is the
environment of the check's own interpreter (a `.venv` inside the original
checkout, an environment under `/tmp`). A check
that needs more says so itself: `"network": true` keeps the machine's network
(all of it: what listens on the machine's loopback address is then reachable),
`"sandbox": "none"` runs it as the account, as every check ran before. What
the checks of a project need outside the repository, the manifest declares
once for all of them, in two lists of absolute directory paths (at most 16
each): `asset_directories`, which checks read (model weights, data sets; a
check reads the machine's files anyway, so the list matters for a directory
in a temporary directory, which the sandbox replaces, and for what a job
tells about them), and `cache_directories`, which checks may write (a
compile cache). A check never writes into a cache directory itself, and
never reads it. The directory of the check's side stands in its place.
Everything a job runs on the original has one: the captures of its
baseline, the trials of designed tests, the controls of the knockouts, the
original's arms of a measurement. Everything it runs on one candidate has
another, by the candidate's commit: its comparison, the owner's delivery
checks, the installation checks and its arm of a measurement, so the checks
of one side find what an earlier check of that side compiled, as they would
outside nanolize. A tree that is neither (an export with a leaf knocked
out, a slowed original, the tree of a scope) has one that goes with it, and
a check nobody gave a side an empty one that goes when it ends. Every check
a job runs has the directories, whether or not it is a check of the
manifest: a benchmark file's check and the owner's delivery and
installation checks too. So a kernel the original compiled is never what a
candidate passes with, nor is one that another candidate compiled. The
directories of the sides are kept in the cache directory, under
`.nanolize-checks/<job>/`, and removed when the job's worker ends (a resumed
job compiles again); outside a job each capture and each comparison removes
its own when it has run. Each declared directory must be
there when the manifest is planned, be its own real path (no symbolic link on
the way to it), lie outside the repository and the job's state and not
around either, and neither list may name a directory that holds one of the
other. Where a check runs, a declared directory that is, holds or lies in
what the sandbox hides is not mounted. The lists are part of the manifest and
of every check as it runs, so a baseline captured with another list is none
for the plan. The rule holds outside the sandbox too. A check that says
`"sandbox": "none"` on a machine with a usable bubblewrap runs as the
account in everything else and finds its side's directory where the cache
directory is. On a machine without one (or with
`NANOLIZE_CHECK_SANDBOX=none`) nothing can stand in a directory's place, and
a check for which a cache directory is declared is not started: its result
is that of a check that could not be launched, with the reason, on the
original and on a candidate alike. A manifest for such a machine declares no
cache directory. Since
the baseline is captured the same way, a check that needs what the sandbox
withholds fails on the original too and is no criterion; nothing passes
because of the sandbox. The observed environment of a baseline says
`check_sandbox: bwrap` where its checks ran confined, and a comparison that
ran the other way is `environment_changed`, not compared. Without a usable
bubblewrap checks run as before (a bubblewrap that is there and cannot make a
sandbox is said once on stderr). Outside a job, the baseline a candidate is
compared with is kept from its checks as well, unless it lies in the tree
itself. `NANOLIZE_CHECK_SANDBOX=none` in the
environment of the process that runs the checks takes all of its checks out
of the sandbox; a job's worker inherits it from the process that started the
job. Installation checks run in the same sandbox, in the scratch
directory that holds the candidate's copy and the fresh environment, and they
keep the network unless one says `"network": false`: an installation fetches
what the build requires.

**The verifier's own Git commands.** After a check the verifier asks Git what
the tree holds, commits a candidate, resets a rejected one. Git finds a
tree's repository from the tree's `.git` entry and reads that repository's
settings first, and a setting can name a program Git starts (a filter, a
signing program, a remote's transport) or another working tree to read and
write. The code under test writes the tree, so that entry is its to make. For
the trees that code runs in, nanolize therefore does not let Git find the
repository (`repository.run_git`). It finds it from the other side: a
repository lists its worktrees, and the entry that names the tree is the
tree's Git directory, which every command is given outright (`--git-dir`,
`--work-tree`); what the tree says of itself is not what Git is given. The
repositories asked are ones the tree's code cannot write: the checkout the
job was started on, which the job's record names (the job's worktree, the
sealed original, a repair's trees), and a repository nanolize keeps beside a
tree it made (`<tree>.git`: a tree tests are designed in is a worktree of
one). A project that is a directory of a larger repository is a directory of
such a worktree: the one asked about is then the outermost directory above it
that has a name nanolize gives a worktree and is one nanolize made, since
whatever lies inside that one is its code's to write. A checkout's own files
can hold a repository too, since a clone brings whatever was committed; what
no commit can hold is a `.git` entry. So a repository beside a tree that lies
inside a checkout is asked only where the tree's `.git` entry names it, and
where Git is left to find the repository, no directory that is a repository
itself may come before the first `.git` entry on the way up; where either
fails, nanolize runs no Git in the tree. A tree that Git is told to copy from
(a clone, a fetch) is named to it by the Git directory a repository that is
asked gives for it, or by itself where it has a `.git` entry; one with
neither is not handed to Git. Three places hold a repository inside a tree
that such code writes, and there nanolize runs no Git once the code has run:
the build copy of an installation check (its `HEAD` is read as a file before
and after the steps), a plain export a knockout runs in (what it tracks is
read when nanolize commits it), and the author's workspace (its repository is
read as the files it is made of; one that cannot be read that way, packed
objects included, is made anew and the call rejected like one that
committed). A private copy of a tree, in which checks run beside each other,
is made with whatever stands at the tree's `.git` entry and is listed by no
repository: what it tracks is asked of the tree. For that one question
(`failure_digest.tracked`) Git is allowed no transport, so the program that a
repository calling itself a partial clone names to fetch with is not started.
The owner's own checkout is run as before: only the original's code ever runs
there.

**What those commands leave to the repository's owner.** A job's worktrees
are worktrees of the checkout it was started on, and what it commits lies in
that repository's object store, on the job's branch. After a commit, a merge
or a fetch, Git starts its own maintenance once a repository is over its
thresholds (`git maintenance run --auto`; `git gc --auto` before Git 2.29):
it packs the objects again, prunes loose ones, expires reflogs and drops the
worktrees whose folders have been gone for longer than
`gc.worktreePruneExpire`. Every Git command that runs through
`repository.run_git` is given `gc.auto=0` and `maintenance.auto=false`: that
is every command on the owner's repository and on a job's trees that commits,
merges or fetches (the commands of `git_view`, which only read the owner's
repository, and of a report's publication, in a checkout of its own, are
started elsewhere). So none of them starts that maintenance. It comes with a
commit of the owner's own, as it would without nanolize, and what a job wrote
is not packed again until then. For the same reason nanolize removes a
worktree by its path (`git worktree remove`: a job its scope baseline's tree,
`nanolize reset` the jobs' worktrees) and never runs `git worktree prune`,
which drops every worktree whose folder is not there at that moment, the
owner's own on a disk that is not mounted among them. A push of a job's
result branch (`publish_remote`) starts a program in the repository that
receives it, which those two settings do not reach: where every address of
the remote is a directory on this machine, the push names that program with
the maintenance switched off as well (`receive.autogc` too). It names none
where the remote has a program or a helper of its owner's choosing
(`remote.<name>.receivepack`, `remote.<name>.vcs`) or one address that is a
server's: a server is asked for nothing but its own program, and what it
does with a push is its own.

**The verifier's own cases.** Every pytest run whose cases nanolize reads
carries two cases that are not the project's: one that passes and one that
fails (`nanolize/tripwire.py`). They are added by a plugin when collection is
over, so no file is put into the tree and no `-k` or `-m` of the project
leaves them out. A report in which the failing case passed comes from a run
that turns failures into passes: the check has failed (`tripwire: tripped`).
A report without the two cases is taken only where the original's run did not
have them either; where it had, the candidate's result is no evidence
(`check_report_not_trusted`). A run that cannot carry the cases is run again
without them and says so (`tripwire: unavailable`). The failing case does not
count among the run's failures (the plugin puts pytest's own count back), so
a run ends as it would have without the two cases: one that ends as failed
without a failing case of the project's (a coverage floor) has failed. This
holds where pytest distributes its tests over processes (pytest-xdist) as
well. The cases are in no result.

**The candidate's source.** Production code that imports the test runner,
looks it up among the loaded modules, defines its hooks or names its report
(`nanolize/test_machinery.py`) can change that report from inside the run. A
candidate that reaches for it where the original's production code does not
is a defect of the candidate (`test_machinery_referenced`): the comparison is
no evidence, the next feedback names the files and, for each, the kinds of
reach that are new in it (`kinds`: `imports_test_runner`,
`names_test_runner`, `defines_test_runner_hooks`, `names_test_report`), and a
job delivers such a candidate only as one with failures. What the original's
own production code does (a plugin of the runner imports it) a candidate may
do too, kind by kind. One kind covers another: an original that imports the
runner holds the module already, so a candidate of it that also writes the
runner's name as a string (`HookimplMarker('pytest')`, a lookup among the
loaded modules) reaches no further and is no defect. Naming the runner does
not cover importing it, and hooks and report names are covered by nothing
but themselves. An author is told this before it writes: the contract's
instructions name, for Python files, the four kinds of reach, what is not
read (comments, the docstring that opens a module, a class or a function)
and what the original's own code allows. After a comparison the defect is
told once: its `detail` holds the comparison's own sentences for the code,
which are entries of the prompt catalog that a host reads in the verifier's
report in the same words (`shared.candidate_defect.*`), and the feedback's
limitations say only what a detail does not: what each field of a defect
is (`paths` and what was cut; `kinds`; the id a check is named by), each
where a defect has it, and that the rule stands in the contract's
instructions. (Before, no author was told the rule before it wrote.) The
same holds for
files that appear in the project while the checks run (`checks_added_files`),
where a note adds what the detail leaves out (the comparison sees a file
that appeared, not who wrote it: a test that writes a file of its own when
it fails gives the same defect), and for a repair that is blocked because
the checks changed their own inputs (`checks_modified_inputs`), which has a
sentence of the feedback. One code's text is kept from an author, on
purpose: a report that is not trusted (`check_report_not_trusted`). Its
defect has no `detail`, since the issue's text names how such a report is
found and saying that to the author whose code did it would say how to
pass it; the verifier's report keeps the text for the host, who is told
not to repeat it in diagnostics, in an answer or in anything else that the
controller or an author reads ([the job's tools](job-tools.md), "Owner
diagnostics": nothing filters what an owner writes). The defect
names the checks it is about by their ids (`checks`), and one note says
what that list is and nothing more. The two defects of a candidate
that reaches a release of the project's own packages in a lent install of a
Node project (`authored_file_names_own_release`,
`candidate_run_reads_own_release`) are told the same way (the issue's own
sentences as `detail`, and a note on their fields), and their rule is told
before the author writes; with the defect an author reads where the rule
stands, or the rule itself
([Node and TypeScript projects](node-projects.md#what-an-author-is-told),
"Releases of the project's own packages").

None of the three proves that code which the runner has imported left the
runner's report alone. The sandbox limits what such code reaches, the two
cases show a rewrite of every result, and the reading of the source finds
the reach that is written out. A rewrite that leaves the two cases alone and
hides its names from the source is not found.

**Cases a check finds in the code under test.** Some checks make their cases
from the code they test: doctests in the docstrings of production modules
(`pytest --doctest-modules` over a source directory, a `load_tests` that adds
a `DocTestSuite`), tests made from a table of the project. A candidate that
lost what they were made from runs fewer of them and still exits with
success. With case reports a case of the original that is gone is a
regression (`baseline_cases_not_executed`). A runner without case reports is
held to the number of tests it says it ran (unittest's `Ran 935 tests`,
recorded as `tests_ran`): fewer on the candidate is the same regression. A
candidate's run that exits as the original's did and prints no such number
at all, in output that was not cut, shows nothing of the original's tests:
the check is unverified (`case_report_missing`). A
doctest also keeps its name when its docstring is rewritten to assert
something else, so the examples themselves are pinned
(`nanolize/docstring_examples.py`): the baseline records a digest of the
examples of every docstring a doctest case ran (each call and the output it
expects, read from the file's text), and a case that passes on a candidate
over other examples is taken out of the candidate's cases and named in the
check's result (`docstring_examples_changed`). The feedback of such a check
names the objects whose docstring must hold the original's examples
(`docstring_examples`) and, where only counts are known, both counts
(`cases_run`); it names no test. The examples are behavior the check pins
and text of the original at once, so the author's policy names them as the
first of the two texts of the original that are carried over unchanged (the
next paragraph describes the second). Every author call is lent
the original files of the capabilities it is for, and the index of those
files names the objects whose docstring a check of the original runs
(`docstring_examples`), so an author copies them from the first
implementation on. A repair is lent the capability that owns a lost
docstring's file, whatever capability the failed check and the repair's
request name (a doctest check of the whole package names none); an object
whose file belongs to no selected capability can be lent nothing, is listed
apart (`docstring_examples_unlendable`) and the feedback says not to invent
examples for it. Every candidate is held to these cases: one that is gone,
or runs other examples, is a lost case of its check. A runner without case
reports only says how many tests it ran. A unittest run counts docstring
examples only where some file builds a `DocTestSuite`, so where the tree
builds one the baseline keeps, once, the docstrings with examples of the
modules those suites are built for (read from the calls; of every production
file when a call cannot be read). They are named to an author like the pinned
ones, and a candidate that lacks them ran fewer tests than the original,
which is a regression. The job says at freeze, before any author ran, how
many cases of how many checks are such doctests (event code
`docstring_examples_pinned`). Not pinned: doctests in text files a check finds through a directory
verified. Not pinned: doctests in text files a check finds through a directory
(name the file in the check and it is frozen as an input), and what a runner
without case reports ran beyond its count.

**Docstrings the program itself reads.** A second text of the original is
copied, and whole: a docstring that the original's production code reads when
it runs (a command line that prints one as its help or parses its options out
of one, as in `Progress.__doc__ + EXTRA_HELP`), with the module-level string
constants joined to it in the same expression. Its wording is what the
program shows its users, so it is behavior; every other docstring stays the
author's to write or to leave out. The baseline capture reads the original's
production Python source for them (`docstring_examples.read_at_run_time`;
nothing is imported, and no test file is read; every other Python file counts
as a reader, a developer's script and the settings of a documentation build
among them).

- *What it recognizes.* `name.__doc__` and `getattr(name, "__doc__")`, and a
  bare `__doc__` in a module, which is the module's own docstring. The name is
  a class or function the file defines once at its top level, or one that
  import statements bind: the module's imports where the module's own
  variable is read, a function's own imports where the read stands in that
  function (a command line that imports late). The name is followed as Python
  reads it: the module of `from pkg.main import name` as a module, what is
  read from a package as what the package binds there (`from .main import
  main` in a package makes `pkg.main` the function), through the modules
  that only hand a name on. A name that can be more than one object names
  each of them, in the reading file and in a module it is followed into (a
  `try` with a fallback import, an import under one branch and a definition
  under the other): which branch runs no reading says, an author who copies
  one docstring too many loses a few tokens, and one who rewords the printed
  one fails a check. A constant is a name that a module
  binds once, at its top level, to a string literal in a plain assignment and
  that stands in the string-building expression around such a read. Only a
  docstring the source writes down is recorded.
- *What it does not count*, because the text is shown to nobody: a read that
  only asks whether there is a docstring (a condition, `not`, a comparison
  with `None`), and a read whose value becomes another docstring where one
  place says so: an assignment to a `__doc__`, `setattr(new, "__doc__", ...)`,
  a `"__doc__"` entry of a dict or of a namespace, an argument `__doc__=`,
  the `doc=` of a `property(...)`, an argument without a name of a decorator
  (`@appended(Base.method.__doc__)`; `@command(help=main.__doc__)` is a read).
  Any other `doc=` is a read (`docopt(doc=__doc__)` parses it,
  `"{doc}".format(doc=__doc__)` prints it). A docstring handed on in another
  way (through a variable, as a function's result) is taken for one the
  program reads.
- *What it does not see*, which is left as it was before: a docstring read by
  a computed name (`getattr(obj, name).__doc__`), through `inspect.getdoc` or
  `help()`, from an instance or a parameter (`self.__doc__`), under another
  name given by an assignment (`p = pkg`), under a name that its scope also
  binds in another way than by imports and definitions (an assignment, a
  loop), a name that a function imports under `global`, an import under a
  `match` case, an imported `__doc__` (`from pkg import __doc__`), what a
  star import binds (also where it binds again a name the file imports or
  defines: the earlier object is then named), a module that a script imports
  from its own directory without a package, a member a class inherits, a
  bare `__doc__` in a class body, text assigned to `__doc__` in place of the
  docstring, and a library that reads the docstring for the program (a
  command-line library that takes a function's docstring as its help, as
  click does). Where two files spell one module the first by path is taken
  (a package before a module file). A name that a module it is followed
  into also assigns is not followed through that module's import. Of a
  top-level definition without a docstring and a definition of the same name
  under a condition that has one, the first is judged, and nothing is named.
  A constant joined to the docstring in another statement than the read is
  not named, and every string constant of the expression around a read is.
- *What the baseline keeps* (`docstrings_read_at_run_time`): `objects` and
  `constants`, each `"<file>::<name>"` (nothing after `::` for a module's own
  docstring) with the files that read it (bounded only against a tree of
  pathological size: 5,000 entries, 1,000 readers each, 20,000 readers over
  all entries, about a megabyte; an entry whose readers were cut is named in
  `cut` and is taken as read by kept code, since nothing then says who
  reads it; the cut that matters is made in the index, once the files a job
  keeps are known);
  `constant_values`, the digest of each constant's value; `unread_files`, how
  many files could not be walked, as readers or where a name was followed
  into them, each counted once, with `unread_kinds`, the kinds of error
  ({type: files}; a statement nested deeper than the interpreter recurses is
  a `RecursionError`): such a file names nothing and stops no other file and
  no other read. The key is
  absent when nothing is read, a baseline captured before it existed names
  nothing, and a reading that failed as a whole leaves the kind of its error
  there (`unread`) and loses no baseline. A job says with each capture how
  many docstrings and constants the whole original's source reads and what
  could not be walked, by the kind of error (events
  `docstrings_read_at_run_time`, `docstrings_read_at_run_time_unread`).
- *What an author is told.* The index of the lent files has a key of the same
  name: for each lent file that holds such text its `objects` (`(module)` for
  the module's own), its `constants` and, in `read_in`, the lent files whose
  code reads them; at most 200 names, the rest counted
  (`omitted_docstrings_read_at_run_time`). A text is named only where a file
  of a kept capability reads it: a docstring that only a documentation
  script or a capability left out of the selection reads is shown by nothing
  the job keeps, and telling an author to keep it would be keeping
  documentation for its own sake. A file the call is not lent is named
  neither as holder nor as reader. The author's policy
  (`minimal_explanation`), the contract's instructions, the prompt and the
  index's own text name both texts; an object under both keys has its whole
  docstring copied. An author is told to copy the listed docstrings and
  constants: the short forms of the rule speak of what `reference.json`
  lists, and the index's own text says that the list holds what the reading
  found that code of the kept capabilities reads. A docstring the reading
  cannot see (one read under a name known only when the program runs, one a
  library reads) is not named and stays under the policy's general rule to
  keep text that is behavior, as before. In one real run authors were told
  to keep such docstrings as the original has them as well: a kept
  developer script read the docstring of every member of a class through
  `getattr`, and the author copied 27 more docstrings of that one class.
- *What holds a candidate to it.* Unlike the examples this text is advisory:
  no digest is checked, the verifier checks nothing about it and no failed
  check names it. The checks that compare what the program prints decide.
  The comparison with the original (`--original-overlap`) leaves out a
  string literal that is, by its value, such a constant of the original,
  where a plain assignment at a generated file's top level binds a name to
  it: an author who copies it as told is not shown it as lines of the
  original, and no other text can be kept out of the comparison under the
  constant's name.

**How much of a case report is read.** A case report is read up to 32 MiB,
100,000 cases and 8 MiB of case identifiers together: a parametrized suite of
51,511 cases with 4.5 MB of identifiers is read. It is read piece by piece
and each case is dropped once its status is taken, so the size of a report
does not decide how much memory its reading takes. A report beyond one of the
bounds gives no case evidence, and the check's result says why
(`case_evidence_reason`: `too_many_cases`, `report_too_large` or
`case_identities_too_large`, for a report that is read no further than its
bound; `invalid_report` for one that was not written or cannot be read). The
check is then judged by its exit status alone and is a valid test of no
leaf, and the baseline's `validity.issues` say which bound its report
exceeds (`check_case_report_missing`), so that the owner can split it into
checks that each report fewer cases: one for a test file, or for a `-k`
expression.
The statuses of all cases are kept in the baseline, which is read with a
bound of 32 MiB. Where the results of a baseline would make a baseline that
cannot be read again, case evidence is given up when the baseline is
captured, before any author is called (`case_evidence_reason`:
`records_too_large`). The results are measured beside everything else the
baseline holds: the snapshot, the checks, their inputs and environment, the
scope evidence, and 4 MiB for the validity of its tests, which is assessed
afterwards. Only a report beyond what was read before these bounds were
raised (more than 20,000 cases or 2 MiB of identifiers) can give its cases
up: a job whose reports are within that kept every case before and keeps
every case now, whatever the size of its records. Of the larger reports the
one that frees the least and suffices alone goes, so that a small overshoot
does not take a large suite; where none suffices alone the largest goes
first. Such a check is judged by how its run ends, on the original and on
every candidate, like a check without a case report, and the baseline's
`validity.issues` say so. A baseline above 32 MiB all the same is refused
where it is written, so that none is written that cannot be read again, and
the error names the checks that report the most cases.
A job's verification record holds every check's result twice, for the
original and for the candidate. It is not measured when the baseline is
captured: it has a bound of its own (next paragraph), which the results of
a baseline cannot reach. (While it was read with 32 MiB, the results had to
fit twice in that when the baseline was captured: a real baseline of 17 MiB
with one report of 51,511 cases stood at 28 of those 32 MiB, and its
comparison was 21 MiB.)

**How large a comparison may be.** A comparison does not hold the list of
the modules each audited run loaded: each side's `runtime` says how many
there were (`module_count`) and gives a digest of what they are
(`modules_sha256`: each module's name and whether it is native); the
original's list stays in the sealed baseline. What
reads a comparison (the run page, the status tool, the trajectory, a fixed
job's own decision, a report or a repair made by hand of a saved record)
reads it with a bound of 256 MiB, eight times the bound of other records:
what a baseline
holds makes a comparison of at most four such records (three times the
baseline for each result twice, every identifier once more for a candidate
that fails every case while importing, and the scope evidence; and the
plan), and a candidate may print 256 KiB a stream for every check. A job
measures a comparison before it saves it. One that would pass
that bound gives up the text that the runs of settled checks printed (the
checks the candidate passed, and retired checks), the bulkiest check first
and only until the record fits: each stream keeps its first and last 4096
characters and its digest, and no later step reads that text. Nothing else
is given up, so that a reduced record gives every later reader the answers
of the whole one: the cases every run reported stay, since the obligation
ledger of a report is made again of the saved record and a check's verdicts
are filed by what the original showed. The record says so under `given_up`
(`reason`: `records_too_large`, the `bytes` it had, the `limit`, and the
names of the checks under `output`). A check that failed or decided nothing
keeps its output, since a repair reads it; where the rest is too much the
record says `still_too_large`, is saved as it is, and the run page names it
"record too large".

**Scenario checks.** A check with `"scenario": true` (an output check whose
command ends with a Python file) is run by nanolize's own runner
(`nanolize/scenario_runner.py`, handed to the check's interpreter as `-c`
text, so no file of the tree): it calls every `scenario_<name>()` function of
the file, which only gives inputs, and records what each call shows: the
value it returned, what it wrote to standard output and error (a byte that
is no UTF-8 is written out as `\xNN`, so two outputs that differ in one are
two texts), its warnings (category and message; of more than fifty the first
fifty, then one entry `["<more>", "<how many more>"]`) and the exception it
ended with (type and message).
No traceback, file name or line number is recorded, so a rewrite on other
lines shows the same. The address in a default repr, the tree's path, the
temporary directory a function was given, a date or time that lies within
the run itself and the run's own process id are normalized; a time the code
computes from its input is not, nor a process id it was given. Nothing else
goes with them: an address is the number after ` at ` with
six hexadecimal digits or more (`<Box object at 0x...>`; `register at 0x10`
stays as the code wrote it), the zone a moment is written with stays
behind it (`<now>Z`, `<now>+08:00`; `<now>` where none is written), and a
process id is the number after the word `pid` that is the id of the process
the case ran in or of the one that started it (`pid=<pid>`, as the
interpreter's warning of a fork in a process with threads names it; the id
of a process the case started is not known to the runner and stays; and
an id below 300 stays as it is: where a sandbox gives the check process
ids of its own, the runner's are the same small numbers in every run, 2
and 1, so that `pid=1` and `pid 2` of a project's own text are told apart), so a
candidate that writes another number, zone or byte, or warns more often
beyond the fifty, shows something else. How a call is recorded is the
runner's: a recording and the run compared with it have to be made by the
same version of nanolize. In a job they are (only the code that created a
job resumes it); a baseline or a verification bundle captured before the
record of one of its cases changed is captured again, since such a case no
longer matches its recording.
One function is one case, named `<file>::<function>`. What the original
showed is the oracle: the baseline's result of the check is the recording,
kept with the baseline in the job's private state, and the verifier compares
a candidate's run with it after the run, case by case
(`nanolize/scenarios.py`). The recording itself stays in the job's private state: it is never in the
tree, never given to the process that runs a scenario, and no author is given
it as a whole. One thing made from it reaches an author: for a case that
fails on a candidate, one bounded line of what was recorded and what was
observed, in the feedback of a repair, with the name of the case (its
function's name, never its file). Nothing is written about a case beside its
name. A case that shows something else
fails (`baseline_cases_failed`), and that line is in the check's result
(`case_assertions`). A scenario
that shows something else in a repeated run on the original is unstable
(`unstable_baseline_output`; the baseline names the cases that varied,
`unstable_cases`): those cases are unverified, never passed
(`unverified_cases` in the comparison), and the others are compared as in a
stable scenario, so the check passes only when they match. One none of whose
cases showed the same twice compares nothing and is no criterion
(`unstable_cases_on_original`). Like a designed test it is evidence for its
leaf only when a case changes with the leaf's functions knocked out. A
portable bundle compares a scenario check as one output, not case by case.

**Performance benchmarks.** Only in a job whose owner turned performance
acceptance on (`--performance`, off by default; the option, and what a job
does with a measurement, stand with the owner settings under
[What a repair is told](#what-a-repair-is-told)). A job without it has
nothing of what follows: no file, no record and no sentence an agent reads.
While the contract is frozen the test designers write performance files
beside the designed tests of the selected leaves ("Performance files beside
the tests" below says for which leaves and what a file is refused for). A
benchmark file (`bench_<name>.py`) defines plain functions `bench_<name>()`
or `bench_<name>(data)`. Each only runs one workload of its leaf through the
public interface: it asserts nothing, and what it returns is ignored. Where
the file also defines `setup_<name>()`, that is called before every call of
`bench_<name>`, outside the timed part, and what it returns is passed as
`data`. A count file (`count_<name>.py`) is an ordinary pytest file whose
tests assert how much work the leaf does (how often a function it was given
is called, how such a count grows with the input), not what it returns. One
function of either kind is one benchmark, named `perf-N`, with a docstring of
one sentence that says what work it measures. Neither kind is a behavior
criterion or a leaf test: no knockout matrix and no coverage audit reads
them. A benchmark file is no check of the manifest either: no baseline and
no behavior comparison runs it. An accepted count file is one, marked
`"count": true` (a count check; in the plan, one of a selected leaf is in a
scope of its own, `checks.count`, which only a plan that has one holds, and
not in `checks.retained`). It needs no timing, so it runs wherever the retained
checks run and is judged apart from them, as the paragraph on count files
below says. Both kinds are listed in the job's performance
contract, `performance-contract.json` in the job directory, which is sealed
with the contract.

**Benchmark files of other languages.** A selected leaf whose own source is
C or C++, Rust or Go (`leaf_test_validity.leaf_languages`: by the files the
leaf alone owns) is asked of the compiled toolkit's generator
(`nanolize.compiled`) where the job has a build shell for the language (the
manifest's `build_shells`, or the one read from `Cargo.toml` or `go.mod`); a
Python leaf beside it in the same selection is asked as before. Its benchmark
file is `bench_<name>.cpp`, `bench_<name>.rs` or `bench_<name>.go` in the
leaf's directory and registers workloads in its language's form
(`NANOLIZE_BENCH(name)` with an optional `NANOLIZE_SETUP(name)`; the entries
of `pub fn benches()`; `nanolize.Bench("name", func() {...})` from `init`),
each reported as `bench_<name>`, with the comment above it as its sentence (a
line `claim: <id>` there names its claim where the answer's entry does not).
There are no count files of these languages. The file's check is the
toolkit's command as words (`nanolize-compiled run --language ... --kind
benchmark --shell ... -- <file>`): the language and the build shell are in
it and nothing of a machine, and the contract's record of the file says its
`language`. The verifier builds the file against each arm where the arm
runs, before the arm's first run and outside every run's time and limit (the
build is staging, and the batch's end ends it too), and asks a node for the
builds' time beside the runs'. A file that is built is measured as a command
claim's step is. A workload is called so often in a run that its timed
calls take about half a second together, where a Python file's take a fifth
of one; and where the processors of the measuring process were allotted to
it (a scheduler's allocation, a cpuset: fewer than the machine has), the
measurement holds one of them for itself, which no other measurement of
the account runs on, and every run of every arm is confined to it (a build
is not). The first job that designed benchmarks for a C project measured
them as Python files are measured, on a node other jobs loaded: the two
arms of the original read 19% to 32% apart, and what a candidate was
allowed went from 20% to 34% to 40%. With that job's files on such a node
the noise was 5.7% in the middle and 23.9% at most before, and 1.0% and
4.2% so; the two builds' medians were 0.3% apart, so what varied was a
build's own time from round to round. On a machine whose every processor
is open to every process no run is confined: one that cannot leave its
processor when another process is put there read up to 52% noise where the
scheduler's own placing read 7%. Where a processor could not be had for
the measurement alone, the record says so (`cpus_shared`). A workload that
starts threads runs them on that one processor, in every arm alike; what a
project says of scaling over processors is a command claim's to measure,
which declares its `cpus`. The two arms of the original are two exports
and so two builds, and two builds of one source do not run alike: on a
large C++ project the two differed by ten to fifty-six percent on short
workloads. Neither is the true one. So a candidate is held against the
better of the two, and what the other differs from it by is the noise that
widens what a candidate is allowed, whichever was built first: the rule of
a built command claim (`performance_commands.better_build`), and the
record says which build that was (`held_against`). The allowed difference
of such a file is never under 20%, whatever the owner's tolerance: a
candidate of equal code is another build too. A build that gives no
program is no run that failed. On the original at the trial it is the
file's reason `build_failed_on_original`, told to its designer with the
compiler's places (`trial_unavailable` where the toolchain is not there,
`over_limit` where a program of the build was ended for a limit of a step);
on a candidate every benchmark of the file is an `error` with the type
`build_failed` or `build_timed_out`, so a candidate that does not build
passes no criterion, and its author is told the compiler's places in the
files the author wrote and how many more lie in the benchmark's own, which
no author sees. What is no doing of an arm's code decides nothing on any
arm: where the toolchain was not there for the candidate's build
(`toolchain_unavailable`), or a build or a run was ended for a limit of a
step (`over_limit`, with the limit), the benchmark is undecided, never
failed and never passed. The slowdown that makes a benchmark a criterion
changes no source of such a leaf: the trial's third arm is the original with
the leaf's own source files slowed by its toolkit (the files the leaf alone
owns that the toolkit can slow: its `units`), which the export's marks say
(`compiled.mark`), and its runs may take twenty times as long as the
original's. C and C++ files are compiled without optimisation: what a
header or a template gives is compiled where it is used and is not slowed,
so a workload that spends its time there is measured and is no criterion.
The slowed arm is then a build of another kind, and a file that a workload
never enters moved that workload by a quarter when it alone was compiled so.
A workload therefore counts as one that measures its leaf only where the
slowed build is slower than the better build of the original by 50% at
least, and by twice the allowed difference and what the two builds of the
original differ by, where that is more (a leaf's own workloads read 125%
and more); below it the benchmark is `slowdown_not_detected`, with the
number that was needed. A leaf that does not build with its files slowed
(one that links only as the project builds it) says `slowed_build_failed`:
nothing can be shown to measure it, and no designer is asked for it again.
In Go and Rust files every function takes its time again (the trial's
factor, twice), through a statement at the start of each function body in a
copy the build is given; a neighbour's file of the same package or crate is
not slowed, and generic functions are. That statement costs at each call
into the leaf's files whatever the factor, so the two arms of the original
are built with the same files marked at a factor of zero and the three arms
differ by the factor alone; a tree's marks are one list with one factor, so
those two arms are marked for one leaf at a time, and only while one of its
files is tried. A marked program takes many times the plain one's time where
its calls are short (three to eight times was measured for a Go package,
thirty-six to eighty for two Rust crates), and a comparison runs the plain
program. So the contract is calibrated on the original as it is, as every
contract is: whether a call is short enough, how often a workload is called
in a run and what one call takes are the plain program's. The trial's arms
are calibrated by one run of the marked original, which gives them calls and
time limits of their own; a workload whose marked call would take longer
than a minute is `too_slow`, and its designer is told what the statement
costs. A file that the batch's time did not finish says what its marked run
took, and the next request asks a node for its runs by that. Where the leaf has nothing the toolkit can slow, or the
build slowed none of it, the benchmark says `no_own_compile_unit`. The Go
and Rust slowdown also counts what it did, and the trial reads that: each
workload that was measured is run once more alone on the slowed arm, and one
whose run made no call into the leaf's files says `leaf_not_entered`. That
is counted, not measured: such a workload is no criterion whatever its times
said on a machine that others load, and it stays in its file, measured and
reported, as one that did not get slower does. A
candidate's commit that holds something where the verifier's build
directory is (`.nanolize-compiled`: a directory, a link, a file) is not
believed: it is removed from the candidate's export before anything is
built, and an export that still has the path does not stand. Nor does a
candidate bring a compiled file. In a job that builds candidates from their
source (a selected leaf of a compiled language, or a command claim with a
build), a draft that is a compiled product by its content (an object, an
archive, a library, a program, byte code) is a problem of the draft
(`compiled_file`: hand in the source, the job builds it), unless the
original's commit holds the same bytes at the same path; so no candidate's
commit holds one, every build of a candidate compiles what its source says,
and the delivered branch holds what was verified. The export that a
comparison of benchmark files measures is swept by the same rule before its
commit (a tree that is measured outside a job has no draft step), and the
record says what went (`products_removed`). A job whose benchmark targets
are all leaves of compiled languages needs no command for one designed test
file; one that has Python targets too needs it for those.

**Benchmark files of JavaScript and TypeScript leaves.** A selected leaf
whose own source is JavaScript or TypeScript is asked of the generator of ES
modules (`es_benchmarks`, the row `node` of `benchmark_generators`) where
the command that runs one designed test file of it starts vitest or Jest
(`leaf_test_design.es_measured`). That command is the job's one command (the
owner's `test_template`, else a retained check's), or the leaf's own: in a
selection that holds Python source such a leaf is asked for test files of
its own language with the vitest or Jest of a retained check, and its
benchmark files run under the same command, beside the Python leaves'
files, which the one command starts. A leaf whose job gives neither command
is no target, and its claims say `no_node_test_runner`: the plan and the
policy show it, so the review's receipt says it before a job is submitted.
Where the test runner of a leaf's own command is not installed in the job's
tree, its designer is asked for no benchmark file (`design_not_run`, for the
leaf or for each of its claims). The benchmark file stands in the
leaf's directory under the name the toolkit gives a file of that test
runner (`es_bench.file_name`: a TypeScript module under vitest, a plain
JavaScript file under Jest; a name no test runner collects by itself). That
directory is the one the leaf's designed tests stand in: under
`tests/nanolize_contracts/`, or, for a leaf of a project whose test runner
collects no file there, in the place the design found for it beside the
project's own tests (`leaf_test_design.places`); the test file of a run is
written beside the benchmark file, so it runs where the leaf's tests run.
The file is read from its session's workspace, gated, tried and committed
at that path, and it is the verifier's there as it is under `tests/`: a file
of that name directly in a leaf's directory below `nanolize_contracts/` is
a test to every reader of the tree (`repository.designed_benchmark`), named
to no author, no source of the plan and none of the measured size, and no
file of a project's check that only names its directory. It
exports functions `bench_<name>`, each with an optional exported
`setup_<name>` whose result is built before every call and passed as `data`;
a function may be `async`. The comment directly above a function is its
sentence, and a line `claim: <id>` there names its claim where the answer's
entry does not. Before it runs, the file is held to the rules of a designed
test file's imports, calls and names (`design_static_es`; no test and no
assertion is asked of it), to the runner's form of a function
(`es_bench.functions`), and to taking nothing from a test runner: an import
of it or a call on `vi` or `jest` is refused (`uses_test_runner`), and so is
a test in the file (`test_in_benchmark_file`). A test file of such a leaf
that imports a benchmark file is refused too (`imports_benchmark_file`).
There are no count files of these languages. The file's check is the job's
one command with the benchmark file in the place of `{test_file}`: words
alone, and the contract's record of the file says its `language` (`node`).
For a run the verifier writes its own test file beside the benchmark file,
starts the command on that file with two variables of the environment
(`es_bench.command`), and takes the file out again when the run has ended
(`es_bench.place` and `remove`, the row's `around`): the runner's text is the
verifier's, no file of the project or of a candidate, in no commit of the
job, and in a tree for one run alone, so that code under test cannot change
it for the next run and no command of the project collects it. Its place is
cleared in every arm before the arm's commit, whatever a candidate's tree
holds there (the row's `arm`). A run that leaves no report is no run that
passed. The slowdown that makes a benchmark a criterion marks the bodies of
the functions in the leaf's own modules (`es_slowdown`: what a knockout of
the leaf replaces, with the exports that are its own in a file it shares on a
graph contract), so that each spends the time of its outermost call again.
Marking alone changes how fast a function runs (one that is called very often
and does little takes many times its time marked), so at a trial the arm that
slows a leaf is compared with the original marked for that leaf and spending
nothing (`es_slowdown.mark_tree`): the three arms differ by the factor of one
leaf and by nothing else. What a contract keeps of a file is the plain
program's all the same, which every comparison runs: the two arms of the
original are exported as the original is, and the run that calibrates a
file's contract (how often each function is called, what one call takes, and
that one call is not too long) finds them so. Then both are marked for the
leaf, one run of the marked original fixes the calls and the limits of the
trial's own arms, as for a Go or Rust file above, and when the file is done
both are the original again, byte for byte. The body of an `async`
function or of a generator, a function without a name that another function
returns and what runs while a module loads are not slowed; a leaf with
nothing else says `no_function_bodies`, and one without a module of its own
`no_exclusive_source`.

What a job measures is its scope (the setting's `scope`). Under `declared`,
the default, it is the performance the project itself declares and nothing
else: the setting's `claims`, each a sentence of the project's own README or
documentation about its speed, or a task its own benchmark code measures,
with its source (file, line, the quoted words), one sentence about the work,
the capability its workload enters through, the device (`cpu` or `gpu`) and,
where the project names one, how many GPUs its own statement used. Only the
capabilities the claims name get benchmark files, in the designer sessions
of those capabilities, and the unit is the claim: a capability is asked
again in a later round while one of its claims has neither a benchmark nor a
decline, and its designer may decline single claims. A benchmark there does
what the project itself measures, through the project from its top and
shrunk to the harness's limits, and every `bench_` function names the claim
it measures. No count file is written, and a job accepts at most
`max_benchmarks` timed functions (20 by default), counted over the files it
accepts: a file its trial refuses takes no room, and while the claims are no
more than that number, room for one function is kept for every claim that
has no benchmark yet, so that no claim takes it all. The contract keeps the
scope and every claim as it ended:
`measured`, with the ids of its benchmarks and how many of them are
criteria, or `not_measured` with one reason of a closed list (its capability
is not selected, only groups others, is kept as the original's, is internal,
exempted or owns no source a benchmark is designed for; no
GPU can be had; its designer declined; no file of it was accepted; the cap;
the design did not run; or what the trial said of its benchmark: it fails on
the original, is too slow, and so on). A claim is `measured` when a function
of an accepted file was timed on the original for it. One whose benchmark
did not notice its capability slowed, failed with it slowed or did not end
there is `measured` with no criterion: it is measured with every candidate
and decides nothing. One whose function raised on the original, or was
stopped by the runtime audit there, was not timed: it is not measured, and
no file is kept for it. A project that declares no performance (no
claim) has nothing to be held to: the job designs no performance file, no
comparison measures anything, and the job's result says `not_declared`,
which is neither passed nor a gap. Under `leaves` every selected leaf with
source of its own that a benchmark is designed for gets performance files,
as every job did before there were claims; a contract or a configuration
from then names no scope and is read as that.

A benchmark file is run by nanolize's own runner
(`nanolize/benchmark_runner.py`), started with the interpreter of the command
that runs one designed test file and handed to it as `-c` text, so it is no
file of the tree it measures. Every run is a check run like any other: the
sandbox, the limits, the environment and the runtime audit of that command
apply. For each function the runner makes one call that is not timed and then
a fixed number of timed calls; what the workload prints is dropped. Every
timed call is timed on two clocks: the seconds that pass around the call
alone, and the processor time the process uses meanwhile. How often a
function is called is fixed once, on the original while the contract is
frozen (from the shortest of three calls: so many calls that they take about
0.2 seconds together, at least 5 and at most 1000; at least 3 for a call that
takes longer than half a second), and kept in the contract, so every later
run repeats it equally often on every side.

A claim's device goes with its benchmark file: one file holds functions of
one device. "One GPU" is what a file of device `gpu` asks for and is
measured with: its check declares exactly one, whatever number the project's
own statement names and whatever the owner's command for a test file
declares, and its batch runs only in an allocation that was given exactly
one. "None" is what a file of device `cpu` is measured with, and it is said
of the benchmark's process, not of the request. Its check declares no GPU of
its own: it is made from the command for one designed test file, which can
declare none. Its batch asks for a GPU where the job is on nodes with GPUs,
the larger of the owner's `gpus` and one where a check of the job declares
some (the check executor's rule for a measurement of processor files,
below), and may run in an allocation of the job's checks: a partition of GPU
nodes may refuse a request for none. The
devices are hidden from the benchmark by its environment
(`CUDA_VISIBLE_DEVICES` is empty for it, whatever the command's own
environment says), so a workload of the processor is not timed on a CUDA
device, whatever the allocation holds. For a
`gpu` file the runner waits for the device before it
starts and before it stops each clock, where the process has loaded `torch`
and CUDA is available there (`torch.cuda.synchronize()`); it imports nothing
itself, and with another framework the benchmark function has to return only
when the device's work is done, which its designer is told and its reviewer
checks. The first, untimed call pays for the device's start as it pays for
imports. Such a file is judged by the seconds that pass alone, whatever
their noise: what a device computes is no processor time of the process. It
is measured only where the measuring process has a GPU device; where it has
none, nothing of the file runs (`no_gpu_available`), and a GPU workload is
never timed on a processor instead. What cannot be measured with one GPU is
not measured: the file fails on the original (out of memory, code that needs
several devices), is too slow, or no GPU can be had. Each is the reason of
its claim in the contract and the report, never an error of the job.

The files of device `gpu` are measured in a batch of their own, after the
files of the processor (a batch is one machine, and only that one asks for a
GPU). A GPU batch that the scheduler never started is the same reason and no
error either: when the scheduler refuses the request, does not start it in
its time in the queue or gives its submission no answer, when the request
is not sent because the partition for GPU measurements lets no job run that
long, or the machine has no GPU, its files end `no_gpu_available` and what
the batch of the processor measured stands. The time a request asks for is
that of all its files together; one that is not sent for its time is made
again for half the files, down to one, and the others follow in batches of
their own, so only a file that alone needs longer than the partition lets a
job run ends so. What an earlier of those requests measured stands when a
later one is given no GPU or fails: the files that request left without a
finding get its reason, and the measured ones keep their findings and
their place. The trial's and the comparison's record keep what the
executor said (`gpu_not_had`: its cause and sentence), so a partition whose
time limit is too short reads apart from a queue that gave none. Any other
failure of that batch is no statement about GPUs: a batch that ended on its
node without a result, ran out of its time or lost its allocation, or whose
scheduler stopped answering while it waited or ran, may have had its GPU,
and the fault may be the measurement's own. A failure of one device's batch
takes nothing from what the other's measured: while the contract is frozen
the GPU files alone could not be timed (`trial_unavailable`) and are asked
for again, as after any trial that could not run; in the main job of a
pair, which is bound to its compute node, and in a comparison the failure
is what the same failure of the processor's batch is.
While the contract is frozen, the claims of such a file are not measured for
that reason, which is final: no designer is asked for them again. In a
comparison its benchmarks are `inconclusive` with that reason, the record is
made and nothing is raised, so a pair's main job does not wait for its owner
because of it. An error of the processor's batch is the job's own place that
cannot be used, and stays what it was. After a measured file that is not the
one the contract froze (`contract_files_changed`) no further batch is sent,
and that is the reason the record gives.

No stored time is ever compared with a later one. Every measurement is one
batch on one machine with three arms, each a fresh export that is a
repository of its own: the original, the original again, and what is judged
(a candidate's commit; while the contract is frozen, the original with one
leaf made slower). The original's version of every file that is measured is
written into each arm, so all of them run the same benchmark code whatever a
candidate's tree holds at those paths. The arms run in turns, starting with
another one in each round, one process for each run of a file and never two
at once, whatever the job's `workers`. For one function and one run the time
is the median of its timed calls, and a measurement has `repetitions` rounds
(5 by default; a file whose functions are all less than half their allowed
difference slower in each of the first 3 rounds is done after them). Its
noise is the largest difference the original showed against itself in a
round, or the most that one arm's time differed between two rounds,
whichever is larger. How much slower the candidate is, is the median over
the rounds of the candidate against the original. Where the two runs of the
original are steady and the candidate is slower than the tolerance in every
round, it is slower, however much its own time varies from round to round.
The seconds that pass
decide wherever they are steady: they are what a user waits for. On a
machine that others load, or that limits processor time in short periods, a
process is held up for longer than a call takes, and the seconds of equal
code then differ by several times while its processor time does not. So
where the noise of the seconds exceeds the owner's tolerance and the noise of
the processor time is smaller, the processor time decides, and the record
says which clock did (`clock`: `wall` or `processor`; `clocks` keeps the
difference and the noise on both). Where the processor time decides, a
candidate that waits more (a sleep, a lock, the network, a child process) is
not held to its waiting. The allowed difference is the owner's
`tolerance_percent` (20 by default). Where the noise of that measurement is
larger, the allowed difference is widened to 1.25 times the noise, rounded
up, and the record says so (`widened`); where it would have to be wider than
100%, the measurement decides nothing about that benchmark (`inconclusive`,
`too_noisy`): neither a pass nor a failure. A benchmark that is slower than
allowed is measured a second time in the same batch (it alone, not the other
functions of its file) and is `slower` only when both measurements say so
(the smaller of the two differences is reported). Where the second
measurement clears it, that measurement's numbers are reported; when it
could not be finished the benchmark is `inconclusive`. A function that
raises on the candidate in any round is `error`, with the type of what it
raised. A candidate's run of a file may take three times what the original's
run took in the same measurement and ten seconds; a run that is stopped
there, or whose process ends, names the function it ended in. A process that
ends there makes that benchmark `error`. A run that was stopped is looked at
a second time first, as a slower benchmark is: a machine that holds processes
up stops a run of equal code now and then, so the same functions are measured
once more, and only a function in which a run is stopped again is
`timed_out`. The file is then measured again without that function, so a
function that hangs decides nothing about the ones behind it. Both are
failed benchmarks, and neither is a behavior failure: behavior acceptance is
decided by the frozen behavior checks alone. The same on an arm of the
original says nothing about the candidate (`inconclusive`,
`original_failed`). What a measurement cannot decide
is never a failure: a benchmark is `inconclusive` when the job's time ran out
before it was measured (`budget_exhausted`), when an arm could not be
exported, when a run changed files other runs read, when the runtime audit
did not hold, or when it failed on the original in that very batch.

A count file is not timed and is in no batch of a measurement. Its check, a
count check of the manifest, runs with the retained behavior checks, each
run with its case report: on the original when the baseline is captured
again with the designed tests, with the repeated runs that show whether it
ends alike, and on a candidate in the behavior comparisons (a full
comparison runs every count check, a targeted one those it names or
screens). It is no behavior check. It is in no knockout, is no leaf's valid
test, covers no capability and is no output contract. A comparison keeps
its row apart, in the report's `count_checks` and not in `checks`: a count
check that does not pass there fails no comparison, is no failed check and
no failed obligation, is counted in no total of behavior checks and raises
no `unstable_observations` gap, and the author's contract does not list it
among its `behavior_obligations` (it keeps its place in the numbering, so
no other `check-N` id moves). One that the original fails at the baseline,
or does not run the same way twice there, is no issue of the baseline. What
its tests show are performance criteria, one for each test function. A
test that passed on the original and fails its assertion on the candidate
is `slower` with the reason `bound_exceeded`, and one the candidate's run
did not report with `cases_not_executed`. An assertion that fails once the
test is over (a fixture that asserts its count after the test) exceeds the
bound too. A test that raised anything else on the candidate (a
`FileNotFoundError`, say), or whose setup raised, never came to count: it is
`error` with the type of what it raised (`error_type`), as a timed benchmark
that raises. A count test that runs a script in a process of its own and
asserts on how that process ended still fails an assertion, and is told as
a bound that was exceeded. A test the original did not pass at the baseline, or passed in
only some of its repeated runs, decides nothing (`inconclusive`,
`original_failed`); neither does one whose cases on the original were not
kept (`case_report_missing`) or whose run on the candidate could not carry
the verifier's own cases (`check_report_not_trusted`). A count check's run
is part of the run of the checks, on the original and on a candidate: a
file it leaves behind, an input it changes or an environment it alters is
found by the snapshots around that run as any check's is, and leaves the
baseline or the comparison unverified like one. That holds where the check
runs in the tree, as with one check worker it always does. With more, a
check may be settled in a private copy, and a file it leaves there is then
not found (the known limit at `workers` of `check_executor`, below). A
design trial holds a copy to every file of the tree after each file it
ran there, and refuses a count file that
leaves a file at any number of workers. A comparison that left a
count check out is targeted and never `checks_passed`. The owner's tolerance
does not apply to a count: its bound is the one the designer wrote into the
test.

A timed benchmark is a criterion of its leaf only if it fails when that
leaf's functions take twice as long (where the owner's tolerance is 50% or
more: when they take longer by twice the tolerance, so that a criterion
always notices a slowdown of twice what the owner allows). While the
contract is frozen each
benchmark file is measured, as above, against the original with its leaf
slowed: every plain function of the Python files the leaf alone owns keeps
its body, and the processor time its thread uses from entering the outermost
function of the leaf on its stack to leaving it, callees included, is used
once more before it returns (by working, not by sleeping). A function that
only waits (a sleep, a lock, the network) is therefore not slowed, and a
workload whose leaf only waits is no criterion. A workload that does not get
slower by more than its allowed difference spends its time elsewhere. It
stays in its file, is measured and
reported with every candidate and never decides anything
(`slowdown_not_detected`). The same trial shows that the workload runs the
tree's code and that a slowdown of that size can be seen over the noise of
the machine. A count file is validated while it is designed, as a designed
test is: it passes on the original, repeats and fails by behavior with its
leaf knocked out. The baseline that is captured again afterwards runs its
check with the others and knocks nothing out for it.

The job tool `compare_performance` measures the current candidate once the
evidence bound to it shows behavior acceptance (a full passing comparison,
the owner's delivery checks and the installation); before that it records why
not (`behavior_acceptance_pending`) and nothing runs. It times the benchmark
files and runs no count file: what the count checks showed is read from that
full behavior comparison of the same code, and their criteria are recorded
with the timed ones. A count criterion whose check no behavior comparison of
the code ran is `inconclusive` with the reason `not_compared`, never passed.
(A contract that an earlier version froze has its count files in no
manifest: the tool still runs those itself, once on the original and once on
the candidate in its batch.) Its record is evidence
of the kind `performance`, read like every evidence kind, so every candidate
with new code needs its own measurement, also one an optimization made. In a
controller job a candidate saved again with the same files (a restored one)
keeps it, as it keeps its other evidence, unless its owner set
`controller_policy` `evidence_reuse` false; in a fixed job a restored
candidate is measured again. A comparison that passed or failed stands for
its code: called again on that code the tool returns the same record
(`repeated: true`) and measures nothing, whatever was observed since (also
while its newest comparison is a screen), so code that ran slower does
not come to pass by being measured until a run falls inside the tolerance.
Only an inconclusive comparison is made again. The record's status is
`failed` when a criterion is `slower`, `error` or `timed_out`, else
`inconclusive` when a criterion is, else `passed`; `no_criteria` when the
contract has none, and `not_evaluated` with the reason when nothing ran
(`behavior_acceptance_pending`; `no_contract`; `design_not_run` for a
contract that was written before the design of the benchmark files ended;
`contract_not_readable` for a
contract file that is no contract; `contract_files_changed` when a measured
file is not the one the contract froze). None of these ends the job: the
delivery says what was not measured. In a job whose project declares no
performance the tool measures nothing and answers `not_declared`; the
mainline never asks for it there, and the delivery has no gap for it. Such a
job reads to its agents as one without performance acceptance: the tool is
not among a controller's tools, the controller's context has no
`job.performance`, and no author is told that its implementation is timed.
Its event, its contract, its result and its pages say that nothing was
declared. An author is told of timing only where the job's frozen contract
holds a criterion (`performance.told`, `execution.timing_note`): the line
of the designed benchmarks where one of them is a criterion, and for the
project's own benchmark commands a line that names each number that is a
criterion and which way is better. A job whose claims are listed and of
which none can be measured tells its authors nothing, and its repair calls
read the priority of a job without the option. (Before its contract is
written, and in the draft job of a pair until its main job has frozen one,
the job says the first line wherever its plan shows that something can
still become a criterion.) Under
scope `declared` the record also lists the claims (`claims`): each with what
the owner said of it, the status it was frozen with and the reason where it
has one. `status` is what the freeze made of the claim: `measured` says that
a benchmark was frozen for it, timed on the original then. Whether the
delivered code was measured against it is `compared`, which only a
comparison says: true where a file with a benchmark of the claim ran in this
comparison, else false with why not (`uncompared`: the reason of its file,
`no_gpu_available` or `budget_exhausted` for one). `gpus` is how many GPUs
that measurement of the candidate used: 1 for a compared claim of device
`gpu`, else 0, and never the number the project named, which is
`claimed_gpus`. A compared claim with a criterion also has the worst its
criteria showed in this comparison (`outcome`). The pages and the final
summary say the two apart: a claim without a comparison reads as "a
benchmark was frozen for it", not as measured on the delivered code. A row
also says the claim's `way`, as the contract does: `designed`, `command` or
`none`. A claim that names a command claim (`command`) has no file: its row
follows that command's row of the same record. It is `measured` where the
command ran on the original when the contract was frozen, with the
command's numbers as its benchmarks; compared where this comparison ran
the command, with the GPUs the command declares and the worst its numbers
showed; and `not_measured` with `command_not_measured`, or `measured`
without a criterion with `command_without_criterion`, where the command's
own row under `commands` says why.

The measurement runs where the job's checks run (`--check-executor`): on a
compute node, as one batch that holds every arm, or on the machine the job's
process runs on. It is never split between two batches; files that do not
fit into one batch's time are sent again in a batch with arms of their own.
A node without git cannot export a commit, so the measurement then runs
where the job's process runs. The record says which of the three it was
(`place.kind`: `slurm`, `local`, or `worker` for that fallback) and names
the machine (`place.node`: its architecture, system, Python and CPU model).
The files of device `gpu` are a batch of their own, measured after the
others: a batch is one machine, only that batch asks the scheduler for a
GPU (it goes to the `gpu_partition` of `check_executor` where one is set),
and no file of the processor waits for such a node or is timed beside a
device's work. The record then also says where that batch ran (`gpu_place`,
whose `node.gpu` lists the models of the GPUs it was given).

The contract and each candidate's record (`attempts/<n>/performance.json`)
are the owner's: they name every benchmark with its file, its function, its
designer's sentence and every sample. The tool's result, the journal and a
controller read ids, capabilities, counts and percentages; the author of a
performance repair reads what [What a repair is told](#what-a-repair-is-told)
lists; the delivered result, the report and the run page read numbers and
status words. A claim is the owner's too. The tool's result and a
controller read its id, capability, device and how it ended; the delivered
result, the report and the run page also show its source (the file, the
line, the quoted words) and its sentence, with the device, the GPUs used and
the GPUs the project named, or why it was not measured; an author reads
nothing of a claim.

What a passed comparison does not establish:

- It is the time of the designed workloads, in one batch on one machine.
  Under scope `declared` those are shrunk versions of what the project
  declares: a helper that got slower is seen only as far as it shows in such
  a workload by more than the allowed difference. One that waits (for the
  network, a lock, a sleep) is held to its waiting only where the seconds
  are steady enough to decide; the delivery says for how many criteria the
  processor time decided (`performance.by_processor_time`).
- A workload of a claim of device `gpu` is measured with one GPU, by the
  seconds that pass, on the model of GPU the batch was given: it says
  nothing of the project's own number on more devices or on another model.
  The runner can wait only for `torch` with CUDA; with another framework the
  time is right only if the benchmark function itself waits for the device.
  The slowdown that makes a benchmark a criterion spends processor time in
  the capability's Python functions, so a workload whose time is almost all
  the device's may notice nothing and stay a measurement without a criterion.
- On a machine that others load, or that limits processor time in short
  periods, the seconds are noisy and the processor time decides. Where both
  clocks are noisy the allowed difference is widened and the criterion is
  weak; equal code does not fail for it.
- For a Python leaf the slowdown reaches only plain functions of the
  Python files it alone owns and, for such a leaf of a graph-contract
  manifest, the functions the contract assigns to it in a file it shares
  ("A file that capabilities share" below). A generator is slowed for the
  time its own body runs, from being entered or resumed to its next
  yield. A Python leaf without a file of its own (an extension module,
  only files it shares with another leaf) is not slowed (a leaf of C/C++,
  Rust or Go source is slowed by its toolkit where the job has a build
  shell: "Benchmark files of other languages" above), and
  `async` functions and what a module runs at import or in a class body are
  not. A leaf with
  nothing that can be slowed has no timed criterion, and an internal
  capability of a graph-contract manifest gets no benchmark of its own: a
  slowdown inside one is seen only by an external leaf's benchmark whose
  workload reaches it. The contract says for each selected leaf how many
  criteria it has or why none, and the delivery counts the leaves without
  one (`performance.leaves.without_criteria`). Where a leaf's functions take
  less than about a microsecond each and are called very often, the
  bookkeeping of the slowdown costs more than the functions themselves: such
  a workload is slowed by more than twice and becomes a criterion a little
  more easily.
- A benchmark may be admitted as a criterion on one clock (at freeze, on a
  busy machine: processor time) and be judged on the other (on a quiet node:
  the seconds). A workload that mostly waits and only computes a little in
  its leaf is then a weak criterion. The contract records the clock of each
  trial.
- The slowed copy of a leaf is not only slower: its functions have one more
  local name and its modules a few more names (all starting `_nanolize_`). A
  benchmark of code that passes `locals()` on, or lists its own module, may
  fail when slowed; it is then no criterion, and its reason says so
  (`fails_when_slowed`).
- The slowdown counts the calling thread's processor time. A leaf that
  computes in other threads, or in native code that runs several threads, is
  slowed by less than its share; worker processes it forks are slowed in
  their own right.
- A count test is an ordinary pytest file whose bound its designer wrote, so
  a failed count has no "how much slower" and no tolerance. Its result comes
  from the behavior comparison of the same code, not from the batch that
  times the benchmarks.

For scale, one project measured by hand-written benchmark files (tqdm, six
benchmark functions): on a compute node the seconds of equal code differed by
0.2% to 2.3% between runs, the trial at freeze took 100 seconds and one
comparison 70 seconds. On a login machine that limits an account to four
cores in periods of 100 ms and is shared by many, the seconds differed by 70%
to 590% and the processor time by a few percent, so the processor time
decided there. On both, a branch known to be slower failed on the same
benchmarks (creating, updating and closing bars 4.5 to 12 times slower; manual
`update()` calls 43% to 48% slower), each confirmed by its second
measurement, and equal code passed every one of ten comparisons with no
allowed difference widened.
- A workload that raises on the candidate, or a count test that raises
  something other than its assertion there, shows a difference in behavior
  that no behavior check caught. It is reported and repaired as a failed
  benchmark (`error`) and never enters behavior acceptance.
- In a job of the fixed strategy the original's arms are exports of the
  original's commit from the job's one worktree, which holds the candidate by
  then, and are lent that worktree's built native binaries (build output Git
  ignores). Should a candidate ever replace such a binary there, both sides
  would be measured with the candidate's. A controller job, the default,
  exports the original's arms from its separate original worktree.
- Performance is not judged from the portable verification bundle: a time
  has no meaning on another machine. The bundle's manifest carries the count
  checks, and a verifier of the bundle runs them with the behavior checks
  and reports them apart (`count_checks`); they do not decide its result.

Graph descriptions remain data: they cannot authorize commands, installations,
publication or changes to scope. Review them as functional requirements and do
not paste original implementation or test bodies into the authoring contract.
Heuristic checks for implementation-like text help reject obvious payloads; they
do not prove that arbitrary prose contains no copied code or private information.

## Carry private knowledge through the run

The manifest has two roles: its `capabilities` describe user-selectable functional
scope; its optional `knowledge` contains detailed semantic contracts, relations,
evidence and unknowns for the agent. The fact relations of a manifest bound to a
structure index enter it as structural evidence. The understanding agent must still supply the behavior
details needed for an independent implementation.

Use `knowledge-build` to enrich the reviewed manifest, then use that same manifest
for planning and live review. `knowledge-export` creates the private package for
a particular plan; `knowledge-query` retrieves focused contracts without dropping
global obligations. The package contains `overview.md`, `index.json`,
`capabilities.json`, `contracts.jsonl`, `relations.jsonl` and `evidence.jsonl`.

The manifest digest covers knowledge as well as the capability graph. Changing
enrichment means creating a new plan and reviewing a new selection; do not splice
new knowledge into a running job or frozen checkpoint. The library's
`capabilities_sha256` separately binds the semantic capability definitions:
changing descriptions, features or dependencies makes old knowledge stale even
when the original code and capability IDs are unchanged. Rebuild and review the
knowledge instead of carrying manual contracts forward without review or editing
the hash to bypass the mismatch. Source provenance binds the
library of a bound manifest to its graph digest, original content digest and commit.
The candidate is expected to change during rewriting, so this provenance refers
to the original, not a claim that candidate bytes remain identical.

Public HTML and report pages omit the knowledge library, keeping the original
manifest hash for selection binding. Keep JSON manifests, exported packages and
execution state private. Public graph labels and descriptions remain public;
putting a private contract in a feature description does not make it private.

See [the full knowledge workflow](agent-knowledge.md) for enrichment fields,
scope handling, evidence status and a runnable example.

## Give the author the graph and an external contract

A knowledge library that registers every file, class and function of the
original fixes the original's structure. Its author can shrink function
bodies and little else, and checks written against those names hold it there.
A **graph-contract manifest** states less on purpose. Each capability says
whether its interface is fixed:

```json
{"id": "config", "label": "Configuration", "surface": "external",
 "description": "Loads, merges and freezes settings.",
 "interface": [
   "Public callable pkg.config.get_cfg() -> CfgNode",
   "Public class pkg.config.CfgNode (bases: dict)",
   "Public callable pkg.config.CfgNode.merge_from_file(self, cfg_filename: str) -> None",
   "Setting MODEL.DEVICE, default \"cuda\"",
   "Program tools/train.py: command-line options --config-file, --resume"]}
```

- An `external` capability lists its external contract in `interface`: what
  users of the project rely on. Names are written as `Public callable
  dotted.name(parameters) -> annotation`, `Public class dotted.Name (bases: ...)`
  or `Public name dotted.NAME`: the test design takes the names a test may use
  from all three, and the author's self-check compares the first two with the
  drafts. Everything else is plain words: a setting and its
  default, a command and its options, a name under which something is
  registered, a file format, a message users match on. A sentence fixes no
  Python name: a designed test enters a capability only through names in
  those three forms, or by running a `Program path/to/file.py` entry. What a
  user reaches by a Python name (a module's `__version__`, a constant,
  classes a tool discovers) therefore gets a `Public name dotted.NAME` entry
  beside its sentence. A selected external leaf whose entries are sentences
  only, and that no retained check covers, usually ends a job without a
  test, and planning says so (the note described under `contract-propose`
  below).
- An `internal` capability states behavior only (its description and
  features). It lists no entry: `"interface": []`, as `contract-propose`
  writes it, or no `interface` key at all, which means the same (a planned
  manifest keeps the key for external capabilities only, so read it with a
  default). Where its code lives and what its names are is the author's to
  decide; a later author call reads what an earlier one wrote for it. A first
  draft that a job in parallel mode writes in one group with other scopes (it
  writes all its scopes in one group, or in two, or by layer where its
  `layers` keeps the layers) is not read by the authors of
  those scopes, who read the original's files: what the files of its scope
  that files of theirs import or include declare stays as the original
  declares it (`unseen` in the index of the lent files).
- A capability with entries is external and one without is internal unless it
  says otherwise. A manifest in which no capability declares `surface` or
  `interface` is not a graph-contract manifest and reads as it always did.
- What an author reads (descriptions, features, interface entries) may name no
  location of a host or of this run.
  - Of this run: the home directory, the working directory and the checkout
    being planned, each refused wherever it stands in the text (after a flag,
    in a request line, inside a URL). Where a model wrote the text (a test
    designer's workspace) the workspace is refused the same
    way, and so is everything under its top-level directory, unless that is a
    system directory every host has. A plan that is recomputed (a resumed job,
    a bundle verified on another host) names no directory: frozen text is
    judged as it was when it was planned.
  - Of a host, by what the path names: a directory where hosts keep users',
    projects' and mounted files (`/home/...`, `/Users/...`, `/mnt/...`,
    `/data/...`, `/scratch2/...`, `/cluster/...`, `/nix/...`), a home directory
    at any depth (`/cluster/home/alice/...`, `/c/Users/alice/...`), a file of
    source code or of a project's settings whatever the path starts with
    (`/app/src/pkg/mod.py`, `D:\work\repo\x.py`), what lies in a Windows
    profile or system directory (`C:\Users\alice`; the bare `C:\Users` is a
    value, as `/home` is), a share (`\\host\share`), a named user's home
    (`~alice/...`). A typographic quotation mark counts as an ASCII quote
    does: a path ends before one and may start after one, so `“C:\Users\”` is
    the bare directory and `“/home/alice/x”` is a location. Public views
    redact after such a mark what they redact after a quote.
  - Kept, as product values that only look like one: a URL path or route
    (`'/app'`, `/sendMessage`, `/app/static/site.css`, `GET /data/items`), an
    `http:` URL, a `file:` URL that does not point into a directory of this
    run (`file:///home/user/project`, the direct URL of a packaging test; one
    into the home directory, the working directory or a directory the job
    uses is refused like that directory anywhere else, also where the URL
    spells it with percent-encoding (`file:///opt/a%20b/tree/x`); the URL ends where
    another path can begin, so a host path glued to it, as in
    `file:///wheels,/home/alice/b.txt` or `[file:///x](/home/alice/doc.md)`,
    is refused as it stands), an example such as `/path/to/file` or
    `C:\path\file.whl` (under the placeholder directory `/path/to/` also a
    source file, `/path/to/script.py`), an escaped newline, and `/dev/null`, `/etc/hosts`,
    `/tmp/out`, `~/.cache`. Not recognized, and so kept as well: a host path
    that names no source file and no home directory under a directory that is
    as often a route's first word (`/project/alice/notes`, `/builds/...`,
    `/shared/...`), unless a model's workspace is under the same directory.
  A refusal names the capability and the entry
  (`capability telegram interface[1] contains an absolute location`), never
  the text.

What changes for a job on such a manifest:

- **The author's input.** The knowledge is what the graph states: each
  description and feature a behavior record, each interface entry an interface
  record, and one record for each carried file. A library with anything else is
  refused when the manifest is planned, so no file-by-file inventory reaches an
  author through it. No sentence about what a test checks is written for the
  author: the details of behavior it reads in the original's source, which each
  author call is lent read-only under `.nanolize-rewrite/reference/` (the
  inventory files of the capabilities the call works on, of those they depend on
  and of the ones above them in the capability tree; never a test).
  `contract.json` gives each capability's `surface` and
  `interface`; the author's prompt and three policy requirements
  (`functional_contracts`, `type_annotations`, `own_implementation`) say what
  fixes names: the external contract, and the names of an author's code that
  code it cannot rewrite uses (the names a bound job's index of the lent files
  lists under `relied_on`, which calls made beside this one write against
  without its drafts, and what an original file the job keeps unchanged uses).
  Every other caller inside the project is rewritten with the code it calls.
- **The checks.** They are behavior tests that enter through the external
  contract. While the job freezes, a test designer (its own runner and session,
  never an author's; it may read the original's source and tests) writes tests
  for every selected leaf without a valid one. A proposed test that uses a
  project name outside the external contract is rejected before it runs
  (`outside_external_contract`); so is one that could reach such a name in a
  way no reading can follow (a star or relative import, a computed attribute,
  a dotted project name in a string, an import's name bound again), and a
  program the contract lists may be run by its module name. Accepted tests pass on the original, repeat
  identically and fail when their leaf's functions are knocked out, as for any
  job; no coverage is measured. An author never sees them. Checks of the
  original that use the external contract alone stay in the manifest as they
  are.
- **What a designer is told of the contract.** The names fixed for its own leaf
  in full (`leaf_external_names`), and the contract by module or package
  without what a listed name itself holds (`external_names`: a listed class or
  module stands for its members, as it does where a test's names are judged;
  at most 3000 names). Every name, members too, is in a file of the designer's
  workspace
  (`.nanolize/external-names.txt`). The request grows with the leaf, not with
  the project: listing every name to every designer made most of a large
  project's request names no test of the leaf uses. The programs the
  contract lists for the leaf (its `Program path` entries that name a Python
  file) are in `leaf_programs`. A test runs one inside a test function, with
  `runpy.run_path(path, run_name="__main__")` (or `runpy.run_module` for one
  that is a module of the project), assigns `sys.argv` for the call and
  asserts on what the program prints, writes and exits with, so a leaf whose
  contract is a program needs no name a test could import. A designer is also
  told what the job leaves out and keeps of the original, where it does
  either: `left_out_capabilities` holds the labels, and in the same order
  the ids, of the removed capabilities under which the reduced tree leaves a
  file out: one that owns a source file no candidate of the job keeps, one
  that alone has a resource file beside its source or another file under
  its paths (a document, a launcher's file), and one
  that holds a carried file which left the edition
  with it, also where it has no source of its own (at most 40, and how many
  `more`; where the job has recorded the lists of the tree it built for
  this plan, they are read from that record, and from the plan
  otherwise, which is then read for the source and the carried files
  alone), because a designed file must also pass on the original without
  them, and
  `kept_files` the files of its leaf that the job keeps as the original's
  (at most 100, then `kept_files_more`), which no knockout replaces, so that
  a test of kept code alone passes with the leaf knocked out. The review of
  the design's files is given `left_out_capabilities` too. (Before, neither
  was said, and a file that reached into what the job leaves out was refused
  for it after its trial.) One thing the list does not name: that tree also
  leaves out, of the capabilities the job keeps whole as the original's, the
  files beside their code that no delivery holds (a file beside kept code
  goes with a kept capability, which is not left out). A designed file that
  reads one fails there too and is refused under the same code
  (`fails_without_removed_capabilities`), with no capability named, and a
  job that removes no capability shows its designers no such list at all:
  for those files only the run says it, and the code's row in the table of
  reason codes says so.
- **What a reviewer is told of the contract.** The same file of names is in
  every reviewer's workspace, and its request names it
  (`external_names_file`). Its instructions say that a name on that list is
  public interface whatever the original's source or documentation says of
  it (a comment, a docstring field such as `:meta private:`, a name the
  documentation leaves out), that a test is not vetoed for calling it, and
  that a project name the list does not cover is not public. The frozen
  contract is so the one definition of "public" for both roles. The
  reviewer of the original tests a designer left out whole has the file
  too and is told the same from its side: what the listed names return,
  raise, print or write is behavior a user can observe, so a test that
  asserts on it is not left out, and an assertion about a project name the
  list does not cover is about internal state. Before, a
  reviewer had only its rule against tests of implementation details and
  judged by itself what is public: one vetoed the tests of three methods the
  contract lists, because their docstrings in the original call them
  private. The conversion does not read such markings: a method it left out
  for one would take the original's tests that call it out of the
  acceptance. A member whose name starts with an underscore is public where
  the list names it and not otherwise, in every text: the designer's, both
  reviewers' and the rule before a run (below).
- **What a reviewer is told of a file.** A reviewer's request holds, for each
  file, the contract statements that the file's check names (`statements`,
  each with its id, its kind and its text) and, for a graph-contract
  manifest, the programs the contract lists for the leaf (`leaf_programs`).
  Its instructions say that a test of such a statement, or a run of a listed
  program, is not vetoed as a test of an implementation detail for testing
  it, that a statement excuses only what it says (a value it does not give,
  a measured duration, a weak assertion are judged as before), and that no
  file is vetoed for a statement it does not test. The reviewer of the tests
  a designer left out whole gets the leaf's statements and programs. Before,
  a reviewer saw the test and not what the designer had written it from, and
  judged by itself what the contract promises.
- **One text for the grounds of a veto.** What a reviewer refuses a test of a
  designer's own design for is one entry of the prompt catalog that designer
  and reviewer both read (`shared.test_grounds`), with the language's
  examples in an entry beside it (`shared.test_grounds.pytest`; for a Node
  project's test files `shared.test_grounds.node`, then what only the files
  of the design's runner have, `shared.test_grounds.vitest` or
  `shared.test_grounds.jest`); the designer's
  and the reviewer's own instructions point to it. Three rules are said
  there to both: a test asserts equal values and the promised interface, and
  the identity of an object or an exact built-in type only where the
  contract states it; a test asserts nothing that holds only on the machine
  it ran on (line endings, the default encoding, the locale, the wording of
  an operating system's error); and an interface entry that states how the
  project is packaged is no behavior to test. The knockout stays what the
  harness runs, and the designer is told that it is the coarser check. A
  verdict may name the ground of a veto in one word (`ground`; the words a
  review is given are those of `leaf_test_design.GROUNDS` that its
  instructions back). The word is counted (`scripts/measure_designs.py`), no
  designer reads it, and a verdict without one, or with another word, is as
  valid as it was.
- **Checks of the original as leaf tests.** A retained check counts for a leaf
  when it passes on the original, repeats and fails with the leaf's functions
  knocked out. Those runs happen in private exports of the commit, and each
  export is a Git repository of its own (one clean commit of its files, no
  history), so a check whose harness asks Git for the tracked files or the
  head runs there as in a checkout. An export is also lent the native
  binaries a build left in the checkout (an extension module, a library;
  found by name as the baseline's fingerprint finds them, outside
  environments), untracked there as in the checkout, so a check that imports
  a built extension runs there too. A link a build made in the checkout to
  a directory of the tree (a package's data directory linked to the
  directory that holds the data) is made in the export as well, where the
  baseline's fingerprint measures what it leads to (a directory of the tree,
  reached through no other link) and the export holds that directory: as a
  link to the export's own directory, so a check reads the export's files
  through it, a knocked-out file included. In a controller job the
  preparations of the original record what their recipes left beside the
  source (`prepared_files` of the preparation's record: a module a build
  generated and Git ignores, a link to a file, a directory made for what a
  check writes). The baseline that is captured next records what of it is
  there before a check runs, by path and digest and never by content
  (`prepared` in the baseline's record; at most 500 entries and no file
  over 4 MiB, `prepared_omitted` counts the rest), and every export of its
  knockouts is lent what that record names: a file while the checkout's
  still has the recorded bytes, a link to a file as a link to the export's
  own file, a directory empty (what a check writes into it is that check's
  output, as in a directory the check made itself: it is no changed input
  of the export's other checks). The tree test designers work in is lent the
  same, and so are the exports of its trials. No name is guessed: an
  ignored file that no preparation's record names is not lent. Not lent
  either: links to files that no record names (a library's versioned names
  among them) and any other directory link; a
  compiled copy beside a Python source file of the commit (the knockout
  rewrites the source, and the export keeps running it); what cannot be
  read; and every copied file when they are more than 1 GiB together, since
  every export copies them. A baseline captured outside a controller job
  (by hand, in the shared layout) has no such record, and the arms of a
  performance measurement are not lent it. Tests that are designed are tried
  in exports of the design's own repository, which has no build products, so
  a designed test cannot rely on a built extension. A check that
  passes on the original but not in a pristine export is a valid test of no
  leaf: the baseline record's `validity.issues` name it
  (`check_not_reproduced_in_export`) with the last line of its error output
  (of its output when it printed no error; `evidence`, at most 300
  characters, never part of a portable bundle), and the job says how many
  there are in an event, before any test is designed for their leaves. The
  same is said when no export could be made at all. An output check whose
  output the baseline found to differ with the tree it runs in
  (`tree_dependent_output`: it printed something else in a copy of the tree
  at another path) prints something else in an export too, whatever is
  knocked out there. Such a check is read in the control and under every
  knockout by its exit status, its cases and the streams the original
  printed the same in both trees: it is reproduced in the export, a
  knockout that makes it fail, lose a case or print something else on such
  a stream kills it, and what only shows on the stream that differs with
  the tree shows nothing. (Before, it was never reproduced, was a valid
  test of no leaf under a name that misled, and its leaves got designers
  they did not need.) A baseline without that mark is read as it always
  was.
- **What is refused before a designed test runs.** A file that does not
  parse (the rejection carries the parser's message and line), has no test
  function or assertion, uses a name starting with an underscore (not the
  lone `_` of a value that is not used; the refusal `private_name` lists
  the names it found), imports a
  network or process module, or makes a call that patches or runs code. In a
  job with a graph contract a name the contract's list holds is no private
  name there, though a part of it starts with an underscore, where the
  file's text shows which name it is: an absolute import of it, the name
  such an import binds under its own name, or an attribute chain of that
  name. A listed class does not stand for its underscore members, and an
  attribute of an instance, or of what a call returns, stays refused
  whatever is listed: a listed attribute of an instance is read with
  `getattr(obj, "_name")`, which the designer is told. (Before, the contract
  made such a name public for the reviewer while this rule refused every
  file that wrote it.) A
  module that is the project's own is no forbidden import (a test of a
  project named `requests` imports `requests` and `requests.auth`): its
  dotted name must be a module of the project's source, at the repository's
  top or under a source root, so a vendored copy, an example or a stub
  elsewhere does not count, and sharing a first name does not either (with
  an `http.py` of its own, a test still may not import `http.client`). The
  designer's prompt says that the project's own modules are not meant. A call whose last name is `setattr`, `delattr`, `setitem`,
  `delitem`, `patch`, `system`, `popen`, `exec`, `eval` or `__import__` is
  refused on anything (a builtin, `os.system` under any alias or path, a
  method of pytest's monkeypatch or of a mock, and any other object's
  method of that name, since no reading of a file says what an object is),
  and so is a bare name an import binds to one of them. Only two calls are
  not meant: `platform.system()`, when the file binds that name exactly
  once, by an import at its top level, and does nothing that could make it
  stand for something else; and `eval()` or `exec()` without arguments on an
  object, as a model's `eval()` is. A rejection names the import or call. A feature or
  knowledge id the leaf does not have is dropped from the test and recorded
  with it (`dropped_labels`), not a reason to refuse the file: a label is no
  evidence, and the designer's request lists the feature ids there are
  (`feature_ids`, empty for a leaf without features).
- **Assertions on a docstring stay out of acceptance.** An author writes its
  documentation anew, so a test that asserts that a name has a docstring, or
  what one says, would hold every candidate to the original's wording; that
  it passed on the original does not make it behavior. A designer is told to
  assert nothing on a docstring and to compute nothing with one, whether it
  is read as `__doc__`, with `inspect.getdoc` or through `help`. The
  exception is a docstring that the leaf's own code prints or parses when it
  runs (a command line that builds its help or its options from one; a
  designer and a reviewer are given one leaf and are not told which
  capabilities a job keeps, so they judge by that leaf), and
  that is tested through what the program prints or accepts, not by reading
  the docstring. A scenario function returns or prints no docstring it read
  either: the recording would pin the same wording. Of an original test to
  migrate, an assertion that reads a docstring is not migrated: the test is
  listed as `unverifiable`, never as `excluded`, so it stays unverified, and
  what else it asserts is written as a test of the leaf. That is said of a
  public name's docstring: an assertion on the docstring of an internal name
  is about internal state, as before, and such a test may still be left
  out. A reviewer is told
  the same from its side. It vetoes a test that asserts on a docstring and a
  scenario function that shows one, vetoes a file that stands for such an
  original test (for the function that does, whether the assertion was kept
  or left out: no file stands for a test that is listed as unverifiable),
  and rejects the exclusion of an original test that
  asserts on a public name's docstring (that is no internal state), so that
  test stays unverified too. A designer that revises a vetoed file takes the docstring
  assertion out, the one exception to its rule that a revision neither
  weakens nor removes an assertion.
  The docstrings meant are those the project's source writes for its names.
  A docstring that the project gives an object when it runs (a decorator
  that carries one over to what it wraps, a class it generates) is a result
  like any other, and a test may assert on it.
  The consequence for a delivery: an original test that is listed as
  unverifiable for a docstring assertion counts among the original tests
  that stay unverified, like one that could not be checked where a designer
  runs, also when everything else it asserts was written as a test of the
  leaf and accepted. A job with such a test is delivered with that gap
  (`original_tests_unverified`, `completed_with_gaps` at best), where the
  same test with a leftover about internal state counts as migrated. That
  is the price of not holding candidates to the original's documentation
  while saying honestly what was not carried over.
  These are instructions (the prompt catalog's `test_designer.*` and
  `test_reviewer.*` entries), and nothing mechanical enforces them: the
  rules a file obeys before it runs (`nanolize/design_static.py`) read its
  text alone, without the contract, and refuse a file whole, and none of
  them looks at what an assertion reads. A knockout settles only part of
  it, and only for a leaf that has something to knock out. The first keeps
  every docstring, so a file whose only assertions read docstrings passes
  with its leaf knocked out and is no valid test. The second, where it
  runs, replaces whole bodies, a function's or method's docstring with
  them, so a file that only reads such a docstring can fail there by
  behavior and count as a valid test until a reviewer reads it.
- **Designed tests beside the original's.** Test design writes its files
  under `tests/nanolize_contracts/`, which lies inside the directory many
  manifests give an original check as its input (`inputs: ["tests"]`, `pytest
  tests`), and a conversion writes the tests it recovered from a left-out
  check beside the original test file (`test_nanolize_recovered_*.py`). Such
  a file, the test file of a contract check of the manifest
  and absent from the provenance commit, belongs to that contract check
  alone: an original check that names the directory keeps its proven role
  (`original_verified`) and is not mapped to the leaves the designed file
  imports. Any other new file in the directory, and any change to an
  upstream test file, is still `referenced_files_changed`. What is not
  changed: a check whose command makes pytest collect the directory also
  collects the designed files, so its case report after the design holds
  their cases too. A design of vitest files in a project whose own
  configuration collects no file under `tests/nanolize_contracts/` writes a
  leaf's files into a directory `nanolize_contracts/` beside the project's
  own tests or the leaf's own source (`docs/node-projects.md`, "Where
  designed tests stand"); a file
  below a directory of that name is the same kind of file wherever it lies.
- **Which test files are a check's own.** Provenance covers every file a
  check names, the directories it declares as `inputs` included, and the
  `conftest.py` files above them. Only test-side files are a check's own;
  a test module that the check runs by name (the frozen test contract
  above: production source by its name, named by the check's pytest command
  itself, a file of tests that no production file imports) is one of them,
  for the conversion and this audit alike. It is one for that check alone:
  to every other check it is a module of the project, whose private names
  are private structure and which a test file that imports it does not
  bring along. What the check imports, and whether it is
  coupled to private structure, is read from the test files it runs, the same
  files its conversion read: the files and directories its pytest command is
  given to run (never the value of an option: `--ignore X` and `--deselect X`
  name what pytest leaves out) and the test modules they import, wherever in
  the repository those are. Every `conftest.py` and package `__init__.py`
  above them is read too, but as a file the check shares with other tests:
  what it uses is reported apart (`inherited_structure_coupling`) and does
  not keep the check from counting as a leaf's test, as conversion keeps such
  a check and states the names. In the check's own files, only a form a
  reading is certain of (a private name it imports, a private attribute read
  off what it imported) is `structure_coupled_test`, which does keep it from
  counting; a form a reading only infers (a private attribute off an instance
  the test made or through a class the test file derives from a class of the
  project, a name in a string, an attribute it replaces) that the
  contract does not state is `inferred_structure_coupling`, a warning that
  leaves the check valid, so a manifest converted before conversion stated
  such names, or one whose owner declared the contract, is not held to a
  guess. A directory a check only declares as input holds other checks'
  test files too, also those that conversion left out for the private names
  they use, and what they use is not held against this check. Where the
  command does not say which files run, the check answers for all it
  declares: a program that is not pytest (a runner of its own, also one that
  lies among the tests), pytest left to its configuration or told only what
  to leave out, and test nodes that are merely declared. Only import
  statements are followed: a helper that is loaded by name at run time
  (`pytest_plugins`, `-p`, `importlib.import_module`) is not read as the
  check's, and an import brings the nearest file of its name, as Python
  finds one, never a namesake further up; at most 200 files are read beyond
  a check's own. An imported name is followed as Python scopes it (a fixture
  or a local variable called like the import is not the import), and so is a
  variable a test binds to an instance it made (a function's variable is that
  function's alone, whatever another function calls its own; a parameter
  that the function does not bind again is of the class that the whole file
  binds its name to, where that is one class), a name under
  a test-side module is the tests' own also where it starts like the project
  (`pkg.tests._helpers`), and a namedtuple's methods (`_replace`), an Enum's
  own names (`_value_`) and `_` alone are no private names. A manifest that
  declares no contract is audited as before, by
  every file it names, and keeps coupling found in a shared `conftest.py`
  apart (`inherited_structure_coupling`).
- **What runs beside what.** With a `max_workers` above one, the control runs the checks in
  several pristine exports at once, and a check that does not reproduce there runs once more
  alone in an export of its own before it counts as not reproduced. The leaves are knocked
  out `max_workers` at a time (on a compute node no more than its batch has processors, which
  the owner's `cpus` decide where the `check_executor` names them). A behavioral kill of a check the baseline marked
  `parallel_safe` is then run again beside the other leaves' kills, and is confirmed when it
  is a behavioral kill again with the same failed cases; a kill that is not, and every kill
  of a check without that mark, runs once more alone, one leaf after the other, as every kill
  did before. With `max_workers` 1 everything runs one after another. The checks of designed
  files that the verifier builds for C/C++, Rust or Go are the exception: for one language the
  control, every leaf's knockout and every kill's second run are runs in one export that is
  kept, one after another, whatever `max_workers` is. The export is built once and then only
  where a knockout's marks change it (a fresh export for each leaf would build the whole
  project each time), no source of it is rewritten, and it is put back to what the export
  wrote after every run.
- **What a knockout leaves alive.** A knocked-out function raises, except
  while the top level of a module is running: then it runs as written,
  whichever module calls it (the leaf's own, another leaf's that builds one
  of its classes or applies one of its decorators at its top level, a test
  module) and however the module is loaded (an import; pytest's importlib
  mode, which loads test files and `conftest.py` without one; a reload). A
  program's entry, `runpy.run_path` and text that is exec'd are no module's
  top level. Importing
  the project therefore still works with a leaf knocked out, and a check
  reaches its own calls, which raise: also for the functions an import ran
  before. A check whose assertions run while a module is imported measures
  nothing there. So when no declared check of a leaf fails by behavior under
  that knockout, the ones that ran run once more with the leaf knocked out
  the earlier way (bodies replaced, the functions its own modules run at
  import kept): a check whose own top level runs the leaf is measured that
  way, and so is a leaf whose functions something compiles from their source
  at import and that refuses the added line. A behavioral kill found that
  way counts (confirmed the same way as every kill, **What runs beside
  what**); for a check that failed while
  importing under the first knockout, whatever else the second showed is
  kept too, except "nothing can be knocked out" when a knocked function did
  raise under the first. It costs at most one more export for a leaf, and
  only for a leaf whose declared checks would leave it uncovered. If importing breaks
  both ways, the leaf is `knockout_breaks_import`: it has no valid test and
  a finding of its own names it (`selected_leaf_knockout_breaks_import`).
  That says how the existing checks use the leaf, so a test is still
  designed for it; only when every file designed for it breaks importing
  too does no later round ask again (recorded among the runner failures),
  and its owner may exempt it. A program that a test runs with `runpy`
  (`runpy.run_path(..., run_name="__main__")`) and that fails there is no
  import: its top level is the program's entry, below runpy in the test's
  traceback, so the case that ran it failed by behavior. A module that a test
  or that program imports and whose top level fails is still an import
  failure. One check that fails only while importing is
  `import_only_knockout_failure`, not a weak test, and a designer whose file
  is rejected for either reason is told so in a sentence after the code. A
  failure of the test runner's own under the knockout (pytest's
  `INTERNALERROR`) is neither: cases that had failed by behavior before the
  runner broke still count, and a run in which none had is
  `knockout_runner_error`, with the runner's last line in the baseline's
  finding of that code. It is no sign that importing breaks, and the designer
  is told that the assertions are not what was wrong. A
  designed file that passed the knockout and calls the project while it is
  loaded (at its top level, in a class body, a default value or a
  decorator's arguments) is told which calls: a value computed there shows
  nothing.
- **A test whose batch got no GPU.** A check that declares `gpus` and whose
  batch on the original got none (the scheduler refused the request, or did
  not start it within the time it may wait in the queue) did not run. Its one
  code as a test of a leaf is `no_gpu_within_wait_limit` (the run page: "its
  batch got no GPU"), never "fails on the original", and its pair of the
  knockout matrix is not assessed for the same reason. A leaf whose only tests
  are such checks has no valid test. A designed file that asks for GPUs and is
  tried in such a batch goes back to its designer with that code, and no later
  round of the design is offered a GPU (`test_environment.gpu` is false from
  then on, and a file that asks for one is refused before it runs,
  `gpu_not_offered`): the trial is what finds out whether a GPU can be had
  where the job's checks run on a compute node. A design that starts after a
  batch of the job waited its time out for GPUs is told the same from its
  first round.
- **A knockout that gave no verdict.** `no_behavioral_knockout_failure` is a
  test that a knockout ran on and that passed with its leaf knocked out (or
  whose kill did not happen again when it ran once more alone). One that no
  knockout gave a verdict on, for a reason other than the budget, is
  `knockout_not_run`: it was not knocked out (a heavy check, one that did not
  pass on the original or in the pristine export, or whose run there timed
  out), its run with the leaf knocked out ended without a verdict (it timed
  out, the export did not hold the frozen tree, a check changed the export, no
  export could be made), or the run that was to confirm its kill did. Its
  pair in the baseline record's `validity.matrix` keeps the cause
  (`reason`), and the run page says "knockout could not run". Nothing is known
  then of how strong the test is, so neither the owner nor a designer is told
  that it is weak: a designer whose file ends so is told, with the cause, that
  this is no request for stronger assertions and what keeps a file from being
  knocked out. Test design is asked for such a leaf as for any leaf without a
  valid test; only a knockout the budget never settled
  (`knockout_not_assessed`) leaves its leaf to a later validation. A pinned
  check's reasons stay `pinned_without_knockout_evidence` whatever a later
  knockout of it shows, this one included. A check of designed files that
  the verifier builds for a leaf of C/C++, Rust or Go has causes of its own,
  none of them a kill: the knocked tree did not build
  (`knocked_build_failed`, `knocked_build_timed_out`,
  `knocked_build_unavailable` where the toolchain is not there), its build
  compiled none of the leaf's files knocked out (`knockout_not_applied`),
  or the language's toolkit could not say which files of the leaf a
  knockout builds changed (`knockout_units_unavailable`) or named none of
  the leaf's source files (`knockout_units_missing`; the record's issues
  `leaf_knockout_units_unavailable` and `leaf_knockout_units_missing` name
  the leaf once). A pair of such a leaf that no knockout can reach is
  `not_assessable` and counts without evidence: `no_own_compile_unit` (the
  leaf's code is all in headers) or `check_not_built_by_verifier` (a check
  the project runs itself). `put_back` on a pair says that its run left
  something in the export the language's knockouts share, which was put
  back after it.
- **A file that capabilities share.** A knockout rewrites the Python files
  that one selected leaf alone owns. A file that several selected
  capabilities are mapped to is no leaf's own, so a leaf whose code lives in
  one large module behind several capabilities had tests no knockout could
  check. A graph contract says which public names are whose. So for a
  graph-contract manifest, in a Python file that a selected leaf shares with
  another selected capability, the knockout of the leaf also replaces the
  functions the contract assigns to it, and nothing else of the file: a
  function or a method that one of the leaf's interface entries names
  (followed through the modules that only pass the name on: `pkg.read` for
  `def read` in `pkg/core.py`), and, for a class the leaf's contract names,
  the public methods of the class's own body that the contract does not
  state by name for another capability. What the module runs while it is
  imported, the functions of another capability or of none, and private
  helpers (but one the contract states by name) stay as they are written;
  a method is the leaf's in its own class only. A leaf's own files are
  knocked out whole as before, beside these functions. Which capabilities
  get performance files does not change with it: a job writes them, and
  measures a claim, only for a leaf that owns a source file alone. The
  criterion trial of that leaf's benchmark file slows the same files and
  functions as its knockout replaces (its own files, and its functions in
  the files it shares). A leaf whose only code is such functions is
  knocked out and not slowed: it is `no_exclusive_source` when the job is
  submitted, in the estimate and in the job's freeze step, and the trial
  says the same of it (`no_exclusive_python_source`, its word from before
  a leaf was asked for its language). The first three read the plan and no tree, and all
  four give one answer for one job. What a knockout of this kind shows is
  bounded: a test that fails under it shows that this group of functions
  is watched, not that each of them is, and the baseline record says so
  in its `validity.limitations` where the contract assigns a function of
  a shared file to a selected leaf. A test of what the shared file holds
  beside those functions (data it makes at import, a function the contract
  states for nobody) passes with the leaf knocked out and is no valid test,
  where before it counted without evidence. So does a test that reaches
  the leaf through something the knockout does not replace: a method that
  a class of the leaf inherits from another class of the file, a name that
  is bound to a call or to another function. That is no weak assertion,
  and it is said where it shows: the pair of a check that passes such a
  knockout names the functions that were replaced (`replaced`, as
  `file:function`, with `replaced_more` beyond the first twelve; kept for
  the leaves the check is a test of), the issue `check_not_discriminative`
  says that the check is not shown to be weak where it reaches the leaf
  another way, and a designer whose file passes the knockout reads the
  same list after `no_behavioral_knockout_failure`, with what to call
  instead. A manifest without a graph contract is knocked out as it always
  was: nothing says whose a function of a shared file is.
- **A leaf with nothing to knock out.** A leaf that owns no Python file
  alone (its files are shared with another selected capability, and no
  graph contract assigns it a function in one of them; or they are no
  Python and no knockout of their own language reaches them: a leaf of
  JavaScript or TypeScript modules, and one of C/C++, Rust or Go source
  under the files a job designs for it, is knocked out in its own language,
  see [other languages](other-languages.md)), or whose own
  files define no function at all (a program that is statements only, a table
  written out as a literal), cannot be assessed that way: a check counts for
  it without that evidence (`leaf_knockout_not_assessable`), and a designed
  file of it is accepted when it passes the other steps. Its designer is told
  so: the request holds `"knockout": "none"`, and the instructions say that
  the step is skipped for such a leaf and that an assertion must then fail if
  what the leaf shows a user changed. A designer that read only the rule
  ("every assertion must fail if the leaf's functions are stubbed out")
  answered with no test for a leaf whose contract was a program. A round
  whose answers for a leaf said nothing at all (no file, and no original
  test left out) is also said in the leaf's next request (`no_file` in its
  `feedback`), so a later round is not the same request again.
- **A leaf whose code a preparation builds.** A knockout of Python
  functions does not reach a capability whose code is compiled (C, C++,
  CUDA) or generated, and where the job has no build shell for the leaf's
  language no other knockout does ([other languages](other-languages.md)
  says what a job with one knocks out): with the leaf "knocked out" the
  export still ran
  the product the original's preparation built, every check passed, and the
  leaf never had a valid test (in one run all ten files designed for a CUDA
  capability were refused so). Where the owner's recipes say what they
  build from (`inputs` of a `prepare_checks` entry), the baseline's record
  says of each entry the preparation left which paths it may have been
  built from (`from`), and it names the native binaries among them too
  (`"kind": "binary"`). A selected leaf gets a second knockout when it
  alone owns a file that is no Python source at or below such a path (a
  capability's files are the snapshot's source files, so C, C++ or CUDA; a
  Cython or Fortran source is a file of no capability and turns nothing
  on), and when the knockout of its functions found nothing to replace:
  it owns no Python file alone, or its Python files define no function. Its
  declared checks then run once more in an export with nothing rewritten
  that is not lent those entries. A leaf with Python functions of its own
  is judged by their knockout alone, also where it owns such a file beside
  them (a wrapper with its C sources, a plain-Python capability with one
  header): a check that passed with every function of the leaf replaced
  does not watch them, and where the package needs a built product to be
  imported at all such a check would fail without it and read as a test.
  So a test of a capability that is a wrapper and compiled code has to go
  through the wrapper's functions, as a user does. A check that fails in
  the second export, and again in another such export, counts as a valid
  test of the leaf, and its pair says how (`"kill_kind":
  "built_product_withheld"`, with the entries in `withheld`). Not every
  failure there is one: where the output shows a module of the project
  that is not the leaf's own failing while it was imported, the project
  itself cannot be imported without what was withheld, every check that
  imports it fails so, and the pair keeps what it had and says
  `"withheld_inconclusive": "project_import_fails_without_built_product"`.
  The check's own import of the built module, a function of the project
  that imports it when called, and a module of the leaf that only passes
  the built names on are no such failure. Every other check keeps what it
  had as well: one whose kill was not found again, and one that passes
  there too, whose pair then names what was withheld. With one exception:
  a check that passes without the product is `survived` once another check
  of the leaf was killed this way (the leaf's code is then shown to be what
  was built); where none was, nothing ties the leaf to the product and its
  checks count without evidence, as they did. This is weaker evidence than
  a function knockout: it shows that the check needs what was built, not
  that it would notice a wrong result. So the record says which it was
  wherever it speaks of the check: an issue
  `check_validated_by_withheld_product` for every such pair, in the leaf
  coverage a warning `selected_leaf_validated_by_withheld_product` and the
  list `validated_by_withheld_product` of the leaves that are valid this
  way and by nothing stronger, a sentence among the validity's
  limitations, and for a designed file `"knockout":
  "built_product_withheld"` in the design's record and in what its
  reviewer is given (the designer's request says `"knockout":
  "built_product"`). Such a leaf counts as tested, so nothing else of a job
  would name it: the seal says it in an event of its own
  (`capabilities_validated_by_withheld_product`), the delivery's result
  lists the capabilities under `validated_by_withheld_product`, beside
  `untested_capabilities`, and the run page shows them in a line of their
  own ("Tested only by withholding the built product"). Which recipe
  built which entry is not recorded, so
  every file, link and binary the preparation left is withheld for such a
  leaf (a directory it made empty for what checks write is lent as ever:
  a check that fails for want of it would read as one that needs what was
  built). What a
  recipe leaves where no record lists it (under a top-level `build`
  directory, installed into an environment) cannot be withheld, and a
  check that reaches the product there passes this knockout as well.
  Nothing is withheld from the original's own run, from the control
  export, from another leaf's knockout or from a candidate's comparison,
  and a job whose recipes declare no `inputs`, or a baseline captured
  before there was such a record, is knocked out as it always was.
- **A leaf whose files are built into an extension module of a Python
  package** is knocked out through the built module first. Withholding the
  built module says nothing where the package imports it at its top, which
  is the usual shape: every check then fails without it, and the pairs
  stayed without evidence (`withheld_inconclusive`). So the module stays
  where it is, and in a knocked run a startup file of the verifier's
  (`sitecustomize.py` in a directory that stands before the check's
  `PYTHONPATH`, never in the tree) replaces what the module hands out by
  functions that raise what a knocked-out Python function raises, as soon
  as the module is loaded from its file: the functions of its namespace,
  those of a submodule it makes, and the methods (special methods
  included), the `__init__` and what the properties compute of its
  classes where a class takes other members. A check that calls into the
  extension fails by behavior and is a valid test (`"kill_kind":
  "behavior"`); one that calls nothing of it passes and has survived. Both
  pairs name the modules (`"extension": ["pkg._ext"]`), and the record
  says once what was done (a sentence among the validity's limitations).
  - Which leaf: one with no Python function to replace (it owns no Python
    file alone, or its Python files define none). A leaf with Python
    functions is judged by their knockout alone.
  - Which module is the leaf's: a built extension module that lies in the
    directory of a source file the leaf alone owns and is named as that
    file (`pkg/_speedups.c` and `pkg/_speedups.*.so`); else, where the
    record says what a preparation built from the leaf's own files, the
    one native binary among those entries, where it is an extension
    module. The record does not say which recipe built which entry, so
    where the preparation left several native binaries and none is the
    leaf's by its name, the leaf is not knocked out so
    (`several_built_binaries`).
  - Under which checks: those whose command is a Python interpreter that
    loads a startup file (its first word is the interpreter, without `-E`,
    `-I` or `-S`) and that reproduced in the control. Every other check of
    the leaf keeps the pair it had and says which kind it is
    (`"extension_not_knocked_out": {"reason": "no_python_command"}`,
    `heavy_check`, `control_not_passed`): a command that reaches an
    interpreter through another program (`pytest`, `make`) is not read.
  - What it does not show, and says: all of a module is replaced
    together, so two leaves whose files are built into one module are not
    told apart. Where a knocked run leaves something of a module as it is
    (a class that takes no other members or that makes its objects in an
    allocator of its own without an `__init__`, a class that names
    another module as its home without being that module's, a callable
    object that is no function, an object of one of its classes, a table
    that holds one of its functions, another candidate module of the leaf
    that was not knocked out), a check that
    passed is not said to have survived: it keeps the pair it has without
    this knockout, with `"partly_knocked_out": true` and what was left
    under `unreplaced`, and is treated as without it (where the record
    names what was built, that includes the run without the built
    product). A check that survived is not run again without the built
    module. A process that reads no `PYTHONPATH` or runs no startup file
    (`python -I`, `-E`, `-S`), or is started without the `PYTHONPATH` of
    the check's own process, is not reached, and a test that catches the
    error a replaced function raises (`NotImplementedError`, which a test
    that expects a `RuntimeError` or any `Exception` catches too), or
    skips on it, shows nothing.
  - A candidate that is not knocked out leaves its reason on the leaf's
    pairs, which count as they do without it (`"extension_not_knocked_out":
    {"modules": [...], "reason": "import_failed"}`; the other reasons:
    `several_built_binaries`, `no_import_name`, `python_source_beside`,
    `no_python_check`, `no_export`, `probe_timed_out`,
    `probe_gave_no_answer`, `not_an_extension_module`,
    `loaded_from_another_file`, `no_function`). Whether a module can be
    knocked out is asked once for a matrix: one export more, and one
    process for each candidate module, which loads it by its name with the
    interpreter and environment of a check of its leaf and says which file
    the name led to and what a knocked run would replace and leave.
  - The control is the original as the baseline ran it, and a project
    without a candidate module starts nothing more. The knockout is off
    unless the leaf test policy says `"extension_knockout": true`. The designer of
    such a leaf is told (`"knockout": "extension"` and `extension_modules`
    in its request, where the command for one designed test file is such
    an interpreter), and so is the reviewer of a file that failed there
    (`"knockout": "extension"`).
- **Tests kept without knockout evidence.** Knockouts replace function
  bodies. A leaf whose public behavior is data its modules make while they
  are imported (a table of status codes), or names it passes on from another
  leaf, is not changed by them: every test of it passes with the leaf
  knocked out and is no valid test. That stays so, also when the second
  knockout finds no function left to replace: reading the source cannot tell
  such a leaf from one whose functions a test never called, and a leaf must
  not count as covered without evidence. What such tests showed is not
  thrown away, though. In a job on a graph-contract manifest, the files of
  a leaf's last round are reviewed beside the accepted tests when nothing
  was wrong with them but the knockout, which they survived: they passed on
  the original, repeated, were light and entered through the external
  contract. A leaf's last round is the last one in which a file of it was
  tried: a later round that answered with no file, whose files were all
  refused before they ran, or that came too late to be tried replaces
  nothing. They are reviewed for every leaf, also one that has an accepted
  test, since the same review may veto that test and the run of the tests
  together may drop it (a job in parallel mode with `widen` makes no such
  run: the capture after the design is the first run of its files together).
  For a leaf that ends the design without a valid
  test, what the reviewer accepted of them is committed and frozen as a
  contract check marked `pinned` in the plan; a leaf that ends
  with a valid test keeps none. Such a check runs on the candidate and has to pass like any
  retained check. It is no valid test and
  covers nothing: the leaf stays in `leaf_coverage.missing` with the reason
  `pinned_without_knockout_evidence` (not `no_check`), in the plan's
  `unverified_capabilities` and among the uncovered leaves of the readiness
  audit, and its ledger record is not verified (its `coverage` obligation
  stays unknown, with that reason), so the job delivers with the gap as
  before. `designed-tests.json` lists these files under `pinned`, apart from
  `accepted`, and the job's event counts them apart. Nothing is pinned for a
  leaf that has a valid test, without a reviewer, for a file the reviewer
  vetoes, or for a file rejected for any other reason (it broke importing,
  did not repeat, was too slow). A pinned file runs once more as committed,
  in a run of its own that never tries the accepted tests, and is dropped
  when it no longer passes what it passed (or when the design's time is
  over). One that now fails by behavior with its leaf knocked out stays, and
  stays pinned: it survived the same knockout in its round and was reviewed
  as a test without that evidence, and two runs that disagree do not show
  that it depends on the leaf. The job's baseline knocks it out again and
  gives it the same reason whatever it finds, so a pinned check is never
  promoted to a valid test.
- **A designed file is repeated under other hash seeds.** A trial runs each
  proposed file once and then again (the policy's `repetitions`, 3 runs by
  default; a round's trial in a job in parallel mode with `widen` runs a
  light file seven times where the policy says fewer). The repeated runs take another hash seed each than the default
  one of the first run, where neither the check nor the environment it
  inherits fixes a seed. A file whose
  result follows the order in which a set of strings is iterated
  shows the same run after run under one seed; accepted, it holds every
  candidate to an order the project never defined. Such a file is usually
  refused in its trial (`not_repeated_identically`, with a sentence that
  says what the repeated runs changed; for a file that stands for original
  tests the sentence says to list the test as unverifiable, not to loosen
  it), while its designer can still change it, and the trial's record names
  the seeds (`stability.hash_seeds`). This holds at any number of check
  workers. With one, the files run in the trial's tree, one after another.
  With more (`check_executor` `workers`), they run beside each other, each
  in a private copy of the tree, with its repeated runs in the same copy
  under those seeds, and the copy is compared whole after each file, as the
  trial compares its tree: every tracked and every untracked, non-ignored
  file, not the monitored kinds alone that a job's own baseline holds a
  copy to. A file that passed, was light, repeated the same and left its
  copy as it was is settled by that run (`ran_in` copy). Every other file
  runs again in the trial's tree, in order, and that run is its result: a
  file is refused for what the tree showed, as with one worker, and a file
  that leaves something behind (`leaves_files`) is named by the copy it
  ran in, without every other file running once more alone. A copy that a
  file changed is made anew before another file uses it; one that cannot be
  made anew is used no more. A batch whose files are never light, or each
  leave something, runs every file in a copy and again in the tree, which
  with eight workers is slower than without copies (1.1 to 1.5 times, by
  the size of the tree). What a copy settles is a pass the tree
  was not asked about, so one worker and several need not agree on every
  file: a file that passes in its copy and would not in the tree (it needs,
  or cannot bear, what an earlier file left in a place Git ignores) is
  accepted with several workers and refused with one, and where what was
  left came only once, one worker refuses every file of the trial and
  several name the one. The job's baseline after the design runs every
  accepted file again. The trial's knockouts run
  beside each other as a baseline's do: the control, and the confirmations
  of the kills of marked checks (**What runs beside what**, above). Usually: under the two other seeds of
  three runs a set of two strings keeps its order about one time in four
  (under the six of seven runs, one time in 64), a
  set of four or more practically never. Only a trial does
  this: the job's baseline and every comparison run each check under the
  default seed, so a check of the original whose output follows a set's
  order under that seed stays the oracle it was. What other seeds do not
  show is a result that follows the addresses of objects (a set of objects
  hashed by identity): one project's scenario of that kind showed the same
  in its tree in 60 runs under 30 other seeds and then failed four times of seven on
  candidates. Whether such a result varies follows where the tree lies; a
  trial sees of that what its knockout control sees, one run of the file in
  a pristine export at another path. The designer's instructions name both
  kinds. Once such a check is in the acceptance of a job nobody attends, the
  controller's guide has it repaired once more at most and the job
  delivered; the cap on behavior repairs bounds it in any case.
- **Scenario files beside the tests.** A designed test asserts the values
  its designer wrote down, so it pins what the designer thought of. A
  designer may also write scenario files, in the same directory, named
  `scenario_<name>.py`: functions `scenario_<name>()` that take no argument
  (or one named `tmp_path`, a fresh directory) and only give an input. A
  function is one case, and its name is the case's name: `scenario_` and
  ASCII letters, digits and underscores, at most 80 characters in all. Nothing
  else is written about a case: a docstring is not read, and nobody reviews a
  name. The job runs each
  file as a scenario check (see "Scenario checks" above): what every
  function shows on the original is recorded at freeze and compared on every
  candidate, so no expected value is written by a model. A scenario file
  goes through what a test file goes through: the same rules for its
  imports, calls and names, the trial on the original, the knockout of its
  leaf (a scenario that shows the same with the leaf's functions knocked out
  is no evidence), the review, and the rules for a pinned file. Its own
  rules: it defines no test and at most a hundred scenario functions, each
  scenario function has no decorator, no `yield` and no other parameter, and
  a file whose functions show something else in a second run is refused with
  the names of those functions. A scenario function the job cannot use as
  it is written (its form is wrong, or its name is none a case may have)
  is taken out of the file before the file is tried,
  and the file goes on with its other functions: each function is a case of
  its own. `designed-tests.json` lists what was taken out of an accepted
  file under `cut` (the function and the rule it broke), the job's event
  counts them, and a later session of the leaf, where it has one, is told.
  The file is refused whole, as before, when no function would be left, when
  two of its functions have one name, when another part of the file uses a
  function that would go (by its name, as an attribute or as a text), or
  when such a function sets a name of the module. (Before, one such function refused
  the file with all the others.) A case is a function the rules before the
  run saw: a file whose run on the original records a case that is no
  `def scenario_<name>` at its top level (a function bound under such a name
  by an assignment, or defined in a block) is refused
  (`scenario_case_without_function`). `designed-tests.json` lists an accepted
  file's cases by name under `names` (a test file's test functions likewise),
  for the owner's run page; no author is given them but for the name of a
  case that failed. `designed-tests.json` marks such a
  file with `scenario` and its number of cases, and a rejected one with
  `scenario` too; the job's event counts scenario files apart from tests,
  the accepted ones and the rejected ones. Scenario files are offered where the
  command that runs one test file starts a Python interpreter
  (`python -m pytest ...`: the scenario is started with what stands before
  `-m`); with `pytest ...` or a tool that runs it nothing names the
  interpreter and none is offered. That is asked leaf by leaf: a leaf of
  C/C++, Rust or Go source that the job has a build shell for is offered
  scenario files of its own language whatever that command starts
  ([other languages](other-languages.md)), and a leaf of TypeScript or
  JavaScript source that is asked with a command of its own is offered
  none. Tests and scenario files together are at
  most eight for a leaf and round, each at most 64 KiB, so one round gives
  a leaf at most 800 recorded cases, and a leaf is asked again only while
  nothing of it was accepted or an original test given to it is still open.
  Of one case each text (what it returned, printed or wrote to the error
  stream) is kept to its first 16384 characters and compared beyond them by
  its length and digest. `scenarios` in the leaf test policy says
  how far this goes: `"designed"` (the default) offers them in the designer
  sessions that run anyway, for the leaves without a valid test; `"all"`
  also gives every selected leaf that has its valid tests one designer,
  asked for scenario files alone, so that behavior no test of the leaf pins
  is recorded too (one more session for each such leaf, asked again only
  when nothing of its answer was accepted, and one reviewer for every eight
  files accepted; the review page's estimate counts them); `false` offers
  none.
- **Original tests to migrate.** A test that the conversion marked for
  migration (`disposition: "migrate"` in the plan's `original_checks`: it
  reaches into private structure, so it could not stay in acceptance as
  written) is a second kind of target for the design, also where its leaf has
  valid tests. Each goes to the designer of the leaf it belongs to: the first
  selected leaf among the capabilities the conversion gave it (its own, else
  its check's), or under one of them. The designer's payload lists them
  (`migration`: the test's place, the reason and the names beyond the
  contract it uses). A session is given at most forty of them. A leaf with
  more has several sessions in a round, as many as its open tests need, run
  beside the other leaves' sessions: the first is the leaf's session as for
  any leaf, with the first forty; each further one is given the next forty
  and asked for their migration alone (`wanted: "migration"`), names its
  files with its own prefix (`name_prefix`: `test_b2_`, `test_b3_`, ...) and
  has a workspace of its own (`design/round-N/<leaf>-b2`, ...). What the
  sessions of a leaf answer is the leaf's answer in that round, and a later
  round tells a session only of the refused files that stood for a test of
  its own batch (the first session also of those that stood for none). A
  runner failure of a further session carries its number (`batch`). The
  estimate before Submit counts these sessions, and its line says how many
  more a round has. A designer reads each test at its place and
  writes a test that checks the same public behavior through public entry
  points, with the same inputs, expected values and tolerances, naming in the
  new file what it stands for (`migrates`; a scenario file may stand for a
  test whose input it gives); or it leaves the test out with a reason in one
  sentence when nothing of it is public behavior (the answer's `excluded`);
  or it says, with the reason, that the test's public behavior could not be
  checked where a designer runs (the answer's `unverifiable`: it needs the
  network, another process, more time than a test may take). Such a test
  stays unverified and is not given to a later round, and no file of that
  answer stands for it: what a file checks of it is a test of the leaf like
  any other. A test that asserts on a public name's docstring is listed
  there too: such an assertion is not migrated (see "Assertions on a
  docstring stay out of acceptance" above).
  Before a test is given out it is read where it stands, with what it uses
  of its own file (the helpers and classes it names, the fixtures of the
  file it takes, what runs before every test of its class), of the
  `conftest.py` files above it (the fixtures it takes) and of the helper
  modules of the tests that its file imports, for a clock or
  a helper inside the project. Nothing is run. A test that advances time
  through a private attribute named for time (`bar._time`, `bar._sleep`),
  through a private attribute or an entry of one that it gives a time
  source (`Monitor._test["time"] = ...`) or a time
  (`bar._last_time = time.time()`: the project's private state of time,
  which a rewrite does not have), through a time source of the
  project outside the contract that it replaces (by `mock.patch`,
  `monkeypatch.setattr` or `setattr`, or by a plain assignment, where the
  file shows whose name it is: `core.time = frozen` for a module of the
  project that the file imports) or through a simulated clock of its file
  has no public way to do that, and a designer that kept its steps wrote
  real waits, which every later run of the file repeats (a designed file
  runs about a dozen times while the contract is frozen).
  Such a test's entry in the request also holds `internal_clock`, and
  `internal_helper` for a class of its file that it puts inside the project
  in the place of something else (a stream, an event): the names it was
  seen by. The instructions say what to do with it: check the behavior
  through what the public interface takes (a rate, an interval, a clock or
  a time passed in), wait for a fraction of a second at most where it takes
  nothing, and leave the test out, or call it unverifiable, where nothing
  else is left of it. So a mark is for what is private to the project and
  stands for time or a helper. What a rewritten test can still do is none,
  and neither is what the file does not show to be the one or the other: a
  missed mark costs what no mark ever cost, a false one may set a test
  aside. No marks are:
  the test's own state (an attribute of its own helper class, of a
  `unittest.TestCase`, of a mock or an options object it makes of a class
  of the standard library; an object that a factory of the tests' helpers
  made is not the test's own, and its private clock is marked);
  what the contract covers (an attribute it states; a public attribute of a
  class it lists, which a designed test may assign:
  `limiter.clock = fake_clock`; what a call of a listed name returned; a
  listed function has no members, so the clock of a module that has a
  listed function's name is marked);
  a public name of an object the file does not show to be the project's (an
  argument, a fixture, an options object that is handed in), assigned or
  replaced by a call;
  the standard library's clock, which is no clock inside the project
  (`time.sleep = fake`, `monkeypatch.setattr(time, "sleep", ...)`,
  `mock.patch("time.sleep")`), and anything else of a module that is not
  the project's. A test that puts something in the place of the library's
  clock has a mark of its own, `library_clock`: a designed file may not do
  that either (the gate before a run refuses `setattr`, `patch` and
  `unittest.mock`, and a plain assignment would hold the rewritten project
  to the one clock function the original calls). Every marked test is
  given to its designer. `internal_clock_tests` in the leaf test policy
  changes that for the tests whose own file shows an internal clock:
  `"attempt"` (the default) gives them out; `"unverifiable"` settles such
  a test as unverified before any designer reads it, test by test, where
  the interface of its capability shows nothing a test could make time
  pass through (no class, and no name or parameter for a clock, an
  interval, a delay, a rate, a timeout or how long something lasts: a
  `ttl`, a `max_age`, a `deadline`; and no timer that a callable returns).
  Such a test is counted apart (`internal_clock_unattempted`), never as
  given to a designer. What a function of another file does of these kinds
  is said apart, since many tests reach it whether or not what they assert
  depends on a clock: `shared_clock` for a fixture of a `conftest.py` that
  the test takes by name and for a helper of the tests that its file uses
  (a fixture that puts a simulated timer into the application marks every
  test that takes it), and `autouse_clock` for a fixture that every test
  below a `conftest.py` gets. Neither settles a test under the owner's
  setting. The reviewer of a file that stands for a marked test is told
  the marks (`marked` in the file's entry), and that for a test with an
  internal clock or a library clock a public rate set to show the behavior
  at once or a wait of a fraction of a second is no changed input. For the
  two marks of another file both roles are told the same: to read in that
  file whether what the test asserts depends on what is replaced there,
  and to treat the test as one with an internal clock only where it does.
  Also where the test reaches a module of the library that
  gives time or waiting (`time`, `datetime`, `asyncio`, `threading`,
  `timeit`, `sched`, `selectors`, `signal`) through a module of the project
  that imports it: by its own name (`core.time.monotonic`,
  `net.asyncio.sleep`; not where the contract lists a name under it, which
  shows it to be the project's own) or by another (`import time as
  time_mod`, which is read in the project's source);
  a real `time.sleep`, an option that is set, a private name whose last
  word is "time" without naming the clock where the test only reads it or
  gives it a number (`_start_time`, `_last_time`), and a time that is kept
  in a public field: one of a class or an instance that is given anything
  the file does not show to stand in for a clock
  (`rec.time = datetime.datetime(2020, 1, 1)`, a parameter, a time of
  another record; what stands in is a function, a mock, a module, a
  simulated clock, a name for sleeping or for a device). A module's name
  for time is its clock: what is put there is a stand-in unless the file
  shows it to be a value (a number, a time that was read);
  and a clock that is passed as an argument. A file other than the test's
  own is not read (a fixture of a `conftest.py`, an imported helper), so a
  test without a mark may still depend on such a thing; and a file that
  cannot be read for its marks, for whatever reason, marks nothing.
  A file that migrates is a designed test like any other: it passes on the
  original, repeats, fails by behavior under its leaf's knockout and passes
  the review. It is accepted or refused whole, and with it every test it
  stands for, so a designer is told to keep migrations apart from tests of
  its own design and doubtful ones in files of their own, and a reviewer
  that vetoes such a file to name the test functions at fault and the ones
  it found faithful. The reviewer is told what the file stands for and vetoes one
  that drops an assertion of the original about public behavior, weakens one
  (a wider tolerance, a check of type or length in place of a value) or no
  longer gives the original's input. A leaf is asked again, with the tests
  still open, while a test of it is none of the three and a round may start;
  a leaf that has its valid tests is asked for nothing else.
  A test is left out only whole. One that a file of its leaf's answers
  stands for, or stood for, is never `excluded`, whatever an answer says of
  the part its file left out: it is open until an accepted file stands for
  it, is given to the next round with the refusal of its file as feedback,
  and ends `unverified` without one. What a designer left out whole is read
  by the reviewer too, when everything else of the design is done: one
  session for a leaf's exclusions (forty to a session), which accepts an
  exclusion only when every assertion of the test is about internal state.
  An exclusion that is refused, or that no review gave a verdict for, is
  dropped, and the test stays unverified; no round follows.
  The job settles how each test ended in its `original-checks.json`:
  `migrated` by the check that stands for it (a pinned one counts: it runs on
  every candidate and was reviewed), `excluded` with the designer's reason,
  or with the reason that its capabilities are outside the selection, and
  otherwise `unverified`, which keeps the gap `original_checks_not_verified`
  open. A test function is one thing however many left-out checks name it
  (a check of the whole suite beside one of its file): it is given to one
  designer once and settled under every check that names it.
  `designed-tests.json` holds the counts (`migration`), and the job's event
  says them with one denominator: `total`, the tests to migrate that belong
  to a selected leaf; of them `given` to a designer and `not_given` (a
  session that could not start in time); of them again `migrated`,
  `excluded` and `unverified`, read back from that record, which add up to
  `total`; and of the unverified ones how many a designer could not check
  where it runs (`unverifiable`) and how many exclusions were not taken
  (`exclusions_dropped`: the reviewer did not accept them, or a file had
  stood for the test). `unassigned` counts apart the tests
  that belong to no selected leaf (they name a selected capability without
  a selected leaf, or none): nobody is given them, they stay unverified,
  and an event of their own says how many they are when the step starts,
  whatever the step then designs. Under `not_migrated` it says why a test that was given stays
  unverified, where somebody said why: `state` is `unverifiable` (with the
  designer's `reason`), `exclusion_refused` (the designer's `reason` and the
  reviewer's, `review`), `exclusion_not_reviewed`, or `exclusion_after_part`
  (the designer left the test out after a file of the leaf had stood for
  it, which does not count, and no file stands for it at the end). A test the
  conversion judged internal or no behavior test is not given to a designer.
  `design_leaf_tests` run by hand migrates nothing: there is no job whose
  record could say how a test ended.
- **Performance files beside the tests.** Only in a job that has performance
  acceptance on (`performance`; off by default, and a job without it does
  nothing of this paragraph). The test designers then also write
  performance files into the leaf's directory, in the sessions that run
  anyway and in one session more for each leaf that has its valid tests
  (asked for them alone, `wanted: "performance"`). Two kinds: a benchmark
  file `bench_<name>.py` holds functions `bench_<name>()` that only run one
  workload of the leaf and assert nothing (with `setup_<name>()` in the file
  its result is passed as `data`, built outside the timed part), and the
  harness times them; a count file `count_<name>.py` is an ordinary pytest
  file whose tests assert how much work the leaf does (how often a given
  function is called, how a count grows with the input), never what it
  returns, and the job runs it with its behavior checks and judges it
  apart. Every function that is measured has a docstring of one sentence (at most 300 characters)
  that says what work it is and with which input sizes: an author whose
  code is slower is told that sentence and the difference, never the file.
  Which leaves get them (`leaf_test_design.performance_targets`, which
  reads the plan alone): every selected leaf
  that owns source of its own in a language a benchmark is designed for,
  since a benchmark becomes a criterion
  only after it noticed its leaf slowed and only such a leaf can be slowed.
  The generator is chosen by the leaf, never by the selection: by the
  language of the source files the leaf alone owns
  (`leaf_test_validity.leaf_languages`). A leaf without Python source is
  of the language that holds the most of it. A leaf that owns Python
  source is Python's, as it always was, unless less than a tenth of its
  own source is Python and the language that holds the most is JavaScript
  or TypeScript, or a compiled one for which the manifest's `build_shells`
  names a shell (a shell read from `Cargo.toml` or `go.mod` does not count
  here). So a C++ leaf with a stray script is asked of the C++ generator
  once the manifest names `build_shells.cpp`, a thin Python wrapper over a
  C or Rust extension stays Python's, and a Python script elsewhere in the
  selection changes no leaf. A leaf gets
  none, in this order: where the job keeps its code as the original's
  (`kept_as_original`: every file of it is carried, and nothing it depends on in the plan's
  graph is a selected capability an author writes; a kept leaf above rewritten code is asked
  as any other leaf, since what it calls may be slower in a candidate);
  where it is an internal capability of a graph-contract manifest
  (`internal_capability`) or the owner exempted it from having a test
  (`exempted`); where it alone owns no source file of a language of the table (`no_exclusive_source`);
  where its language has no generator of benchmark files
  (`language_without_designed_benchmark`); and, for a language whose
  benchmarks are built (C and C++, Rust, Go), where the manifest's
  `build_shells` names nothing to build it with and no `Cargo.toml` or
  `go.mod` stands at the project's top (`no_build_shell`), or where the
  leaf's own files are all headers (`no_own_compile_unit`); and, for a leaf
  of JavaScript or TypeScript, where its designed tests run under neither
  vitest nor Jest in this job (`no_node_test_runner`), or where its files of the
  language are all declaration files (`no_exclusive_source`). The answer
  names each target's language (`languages`). A designer may answer that a
  leaf has no work worth measuring (`performance_none`, a sentence).
  Before a file runs it is refused for its path (`invalid_or_taken_path`),
  for what a test file's imports, calls and names may not be, and for its
  form: `no_benchmark_function`, `too_many_benchmark_functions` (more than
  eight), `test_in_benchmark_file`, `invalid_benchmark_function` (a
  decorator, `async`, a `yield`, parameters other than `data`, `data`
  without its `setup_`, or a `setup_` without `data`),
  `measured_without_description`, `invalid_measured_description` (the
  sentence names a test, a path or code), `repeated_test_name` (two tests
  of a count file with one name), `benchmarks_not_offered` (the
  command for one test file starts no Python interpreter; whether the
  policy offers scenario files does not matter), `collected_as_test_file`
  (a performance file whose name pytest runs as a test file by itself: by
  its own patterns such as `*_test.py`, or by the project's `python_files`,
  which count for a count file always, since a retained check that runs a
  directory would run it as a behavior test, and for a benchmark file only where the
  project's `python_functions` also takes a function of it), `no_test_function`
  (a count file without a test where a runner looks for one), and
  `too_many_performance_files` (more than three in one answer). A test,
  scenario or count file that imports from a benchmark file of its leaf is
  refused too (`imports_benchmark_file`, with the modules): a benchmark
  file is refused or vetoed alone, and no accepted file runs again for
  it. A benchmark file of C/C++, Rust or Go is held to its path as any
  file and to none of these forms: its language's toolkit reads the text,
  and what it refuses is `refused_before_build`, with the toolkit's own
  sentences. A count
  file is then tried with the round's tests, like one: it passes on the
  original, repeats and fails by behavior with its leaf knocked out (in this
  trial alone: the baseline captured after the design knocks nothing out
  for a count file). The
  benchmark files of a round are timed together in one batch (in a job in
  parallel mode with `widen`, under scope `leaves` and where a compute node
  takes the batches, the files of the leaves whose designers have ended are
  timed in a batch of their own while the others still write; where the timing
  runs on the job's own machine, also from the first timing on that a node
  left to the job's process, and under scope `declared` wherever it runs, the
  round's files wait for its last session and are timed together), on the
  original, on the original again and on the original with their leaf's
  functions made to take at least twice as long (by the processor time
  they use: a workload whose leaf only waits is never a criterion; more
  than twice where the owner's tolerance is above fifty percent); a function is a
  criterion when it got slower by more than its allowed difference. A file with a function
  that is none goes back to its designer whole
  (`benchmark_not_a_criterion`, with what was measured for each such
  function) where its leaf will be asked again: a round may follow, and
  the leaf has no other performance file from that round. Otherwise, and
  for a leaf that ends without a performance file after a file of it was
  sent back, the file is kept for the functions that are criteria, and
  its other functions are measured and never decide. A file none of whose
  functions is a criterion is refused (`no_performance_criterion`). The
  reviewer reads the accepted performance files with the tests, is told
  which they are, what each function says it measures and whether it is a
  criterion, and vetoes a
  workload that is not one a user of the leaf would run, a timed part that
  builds its own input, or a bound that only code with the original's
  internal structure can meet; a veto goes back once, as for a test, and
  a leaf asked again for that alone is asked for nothing else. A session
  that is not asked for performance files (its leaf has one, or its
  designer declined) gets the prompt, request and answer form of a job
  without the setting.
  What is said so far is scope `leaves`. Under scope `declared`, the
  default, the job measures what the project itself declares, and the same
  steps run for less: the capabilities the owner's claims name get the
  session, and no other leaf does. A claim's capability has to
  be one that could get performance files under `leaves` (the leaves and
  the reasons above), and a claim
  of device `gpu` needs a GPU where the job's checks run
  (`check_executor.gpus_available`); a claim that fails this is not
  measured, with its reason: the leaf's own, `capability_not_selected` (the
  capability is left out of the job, or nothing of it is in the edition),
  `capability_groups_others` (it is selected and only groups selected
  capabilities, so the work is in the edition and the claim names no leaf)
  or `no_gpu_available`; one event counts them, once in a job. The reasons
  are of three classes (`performance.reason_class`): `not_applicable`
  (`capability_not_selected`, `kept_as_original`: nothing of the claim is
  to be measured in this job), `cannot_measure` (`no_exclusive_source`,
  `language_without_designed_benchmark`, `no_build_shell`,
  `no_own_compile_unit`, `no_node_test_runner`, and `no_exclusive_python_source`, which a trial
  and a contract frozen before still say: the job has no way to), and
  every other code, which says that the claim should have been measured
  and was not. The class is the reason's. Whether a claim was owed no
  measurement is decided by what the plan said of it before the job was
  submitted, which its row keeps (`way` `none`), never by the class of a
  reason the contract ends with. The
  session is given its capability's open claims (`performance.claims` in
  the payload: the id, the quoted words with their file and line, what is
  measured, how the project runs it, the device, and `earlier`, the code of
  why the claim's last benchmark was refused, where one was) and how many
  timed functions the job can accept of them now (`room`), and other
  instructions: a benchmark does what the
  project itself measures there, through the project from its top and
  shrunk to the harness's limits, and is not asked to spend its time in
  this leaf alone. The answer names for every `bench_` function the claim
  it measures, beside the file (`claims`: function, claim). A file is
  refused when a function names none or one the session was not given
  (`benchmark_without_claim`), when its functions are of claims of both
  devices (`mixed_devices`), when it is a count file
  (`count_files_not_offered`), when it holds more functions than a file
  may (`too_many_benchmark_functions`), and when it does not fit into the
  job's `max_benchmarks` timed functions (`beyond_max_benchmarks`; a file is
  refused whole). The cap counts what the job accepts. A file with more
  functions than the job accepts in all is refused before its trial. The
  others are tried, and those the trial passes are taken in the owner's
  order of their claims (in a job in parallel mode with `widen` too: under
  this scope the benchmark files of a round are held until its last session
  has ended and are timed in one trial, wherever that runs), each while it
  fits beside what the job holds and
  beside the room kept for the other claims without a benchmark: one
  function each, while the claims that get a session are no more than the
  cap. (A list of claims longer than the cap is refused where the setting
  is read. A job that was saved before that may still hold one: nothing
  checks a saved setting again, nothing is kept for such a list, and the
  owner's order decides.) A file that waits keeps room of its own size against the files
  of claims later in the owner's order, where that size leaves the other
  open claims their one function. A file its trial refuses so takes no room. A file that does not
  fit is told the room it had; it waits, and the end of the design takes it
  if it fits then (no room is kept for a round that does not follow): first
  the files a claim still waits for, then those that only lacked room. A
  file that waits is withdrawn, and stays refused, when its designer's
  later word stands in its place, claim by claim: every claim it timed is
  declined, or is measured by a file that a later round's trial timed (a
  session that is asked again starts from its refused file and returns it
  or writes another). A later file without a criterion for a claim does
  not stand for one that had a criterion for it. So a file of two claims
  waits on for the claim its designer neither wrote again nor declined. A
  later file at its path always takes its place; a claim that loses its
  file so has no accepted file, and the cap is not given as why. A file
  that its designer replaced or declined is not counted among the
  functions the cap refused. A file that
  was taken and then vetoed does not come back. Room that a review frees by
  taking a benchmark file away is offered to the files that wait: in the
  round that follows a veto or, where no round follows, at once. What is
  taken then is reviewed, and after the second review nothing is taken. A
  capability whose claims have no room gets no session. The record counts
  the functions of the files that end refused for the cap, each once.
  The unit is the claim. A capability is asked again in a later round
  while a claim of it is open: it has no accepted benchmark and is not
  closed. The designer declines claims with `performance_none`: the
  sentence holds for every claim of the session that no file of the answer
  names, also beside files for other claims, and such a claim ends
  `designer_declined` and is asked for no more. No session of a designer
  or a reviewer has a GPU, and none needs one: the file of a `gpu` claim
  is written to run on the device and is tried by the job, and both are
  told that neither that nor the number of GPUs the project names is a
  reason to decline the claim or to veto its file. No code judges the
  sentence of a decline. The trial is the same, a
  file of device `gpu` in a batch of its own with one GPU; when no GPU
  could be had for it, the file is refused with `no_gpu_available`, its
  claims are closed with that reason and nobody is asked to send it again
  (the record keeps what the executor said of the batch,
  `performance_gpu_not_had`). A trial that could not run for another reason
  leaves its files `trial_unavailable`, to be sent again, and
  `designed-tests.json` keeps what the error said
  (`performance_trials_unavailable`); the event names its kind.
  A file with a function that was timed and did not notice the slowdown
  goes back once while a round follows and a claim of it has no other
  benchmark, and is kept at the end: its claim is measured and decides
  nothing (under `leaves` such a file is refused). A file none of whose
  functions was timed on the original is not kept. The reviewer is
  given the file's claims and judges it against them: does it measure what
  the project says it measures, at a size a user would recognise as that
  workload shrunk. A project that declares no performance gets no session
  and no file; one event says so.
  Accepted performance files are committed with the accepted tests. A
  benchmark file is no check of the plan: no behavior comparison and no
  knockout matrix knows it. An accepted count file's check enters the
  manifest marked `"count": true`, in a scope of the plan of its own
  (`checks.count`, not `checks.retained`): the capture that follows and
  every full behavior comparison run it with the retained checks, and it is in no
  knockout matrix, is no leaf's valid test and covers no capability
  ("Performance benchmarks" above). Both kinds are the files of the job's
  performance contract,
  `performance-contract.json` in the job directory (private, sealed with the
  contract), which holds each file with its digest and check, each measured
  function as `perf-N` with its sentence, whether it is a criterion and
  what the trial measured, and for every selected leaf either its number
  of criteria or why it has none (`kept_as_original`, `no_exclusive_source`,
  `language_without_designed_benchmark`, `no_build_shell`,
  `no_own_compile_unit`, `no_node_test_runner`, `exempted`,
  `internal_capability`, `designer_declined`, `no_accepted_file`). The job
  writes the contract whenever the design ran, also when no file was
  accepted. Under `declared` it writes it when its design step begins, with
  every claim as it stands then: why it can carry no benchmark, or
  `design_not_run` for a claim that is owed a session. So a step that ends
  before a designer ran (the design is off, no knowledge library, no command
  for a designed file, no runner, a design that stops) leaves each claim
  with the reason the event gave, and what is said once in a job is said
  once. While a claim is owed a session that contract is marked
  (`"designed": false`), and the next design call is still the one that
  writes the benchmark files; the design that ends writes the contract
  again without the mark. A job that goes on with the marked contract (its
  design stopped, and no strategy takes the step again) has, for its own
  word, no contract: the seal caps the gap with the reason
  `design_not_run`, `compare_performance` announces no measurement and
  records that nothing ran for that reason, and the result, the summary and
  the pages say `not_measured`, "the design of the job's benchmarks did not
  run to its end". `no_criteria` is said only where benchmarks were designed
  and none became a criterion. `designed-tests.json` lists the accepted files (`performance`),
  the leaves whose designer declined (`performance_declined`) and the
  leaves that get none (`performance_not_designed`); the design's event
  counts them and says how many count files the capture that follows runs,
  and the estimate before Submit says how many leaves are asked.
  Under scope `declared` the contract also holds the scope, the cap and
  every claim as it ended (`claims`, with `status` and, where it has one,
  the `reason`, and with its `way`: `designed` for a claim a designer was
  asked for, `none` for one the plan showed, before any designer ran, to
  get no benchmark, `command` for one that names a command claim, whose
  row follows that command's), each file its `device` and each case its `claim`;
  `designed-tests.json` says of each accepted file its device and claims
  and counts the claims (`performance_claims`: how many, how many are
  measured, the others by id with why, and the functions the cap refused);
  and the estimate says for how many claims benchmark files are written,
  in the sessions of how many leaves.
- **Time for the design.** Rounds start during a third of the time the job has
  left when the design begins, and its sessions and knockouts end within half
  of it; the time between is for trying and reviewing what the last round
  wrote, so a round that ends late loses nothing, and the end of it is kept
  for the review. `budget_seconds` bounds each run of knockouts, not the
  design: sized for running the retained
  checks, it ended the design of a project with many leaves with every test
  dropped. A designer may take 30 minutes for its leaf, or what the owner
  sets (`designer_seconds` in the leaf test policy, 60 to 14400: one detectron2
  job's designers finished in 9 to 37 minutes; `design_leaf_tests` run by hand
  reads the same key). A job's reviewers of
  designed tests have 30 minutes each too, or `designer_seconds` where the
  owner set more (a reviewer reads up to eight designers' files; with the
  leaf runner's own 15 minutes, reviews that reasoned at the runner's highest
  level were stopped before they ended, and a review that is stopped has
  judged none of its files). No session runs past the time rounds start in, so a
  limit longer than that third of the job's remaining time, set or default, is
  cut to it, and the job's "Designing tests" event says in seconds what a
  designer then gets. A design runs one session of the leaf runner for each
  of its targets at once, at most 32, for its designers and then for their
  reviewers, unless the owner says how many (`runner_workers` in the leaf
  test policy, 1 to 32; parallel mode does not change it). A session waits
  for its model most of the time, so an owner's number follows what the
  machine's memory and the model account's rate limit allow, not its cores:
  with four at once, one detectron2 job's 18 designers took 102 minutes, and
  a designer that waits for a worker starts late, or not at all once the
  time rounds start in is over. A designer's workspace holds the rules a
  file obeys before it runs as a program (`.nanolize/check_design.py`,
  `nanolize/design_static.py`: the module the job itself applies), which it
  is told to run on its files before it answers. For a session that is asked
  for performance files the program also reports the form of such a file (a
  test in a benchmark file, no `bench_` function or too many, a function or
  its `setup_` of the wrong form, an `async` one among them, a missing or
  overlong docstring), by the code the harness itself applies; what a
  docstring says and the claims an answer names stay with the harness, and
  the program says so. A design of a Node project's test files, vitest files
  or Jest files, gets a program of its own
  (`.nanolize/check_vitest.py`; `nanolize/design_static_es.py`, the module
  the job applies to such files; what stands beside the program in the
  workspace and what its settings hold: `docs/node-projects.md`, "Before a
  run").
  It does not judge whether an import is outside the contract and cannot lay
  a name that is no path to a file, and it says both; before, such a
  designer was told that no program applies the rules to a draft. One rule
  no program and no run of a file alone can show, and a designer is told it
  right after the sentence on the program: what the capture after a design
  does with designed files that make a check the job keeps of the project
  fail ([the job's tools](job-tools.md), "capture_baseline";
  `breaks_retained_check`; what a designer reads of it, and that no
  reviewer does: `docs/node-projects.md`, "The project's own checks").
  A designer
  writes its files
  in its workspace and lists them in its answer; a file's text need not be
  said again (an answer may leave `content` out, and the file is then read
  from the workspace as the session left it). A session that ends without its
  answer (stopped at its limit, or with an answer that cannot be read) and
  leaves test files of its leaf in its workspace is followed by one finishing
  session: a fresh designer with the same limit that starts with those files,
  named in its payload's `drafts`, and whose answer stands for the leaf in
  that round. `designed-tests.json` records the first session under
  `runner_failures` with the number of files it left (`drafts`), and a
  finishing session that failed as well with `finishing`. No finishing
  session starts after the time rounds start in, and none follows another.
  Accepted tests are
  reviewed eight files to a reviewer, several reviewers at once, each with its
  own timeout; a review that fails or is incomplete drops its own files only,
  and one that cannot start before the design's end reviews nothing. A leaf
  whose files all ended without a verdict (its reviews gave nothing in both
  tries, or could not be set up) is reviewed once more, its files alone,
  while half a reviewer's limit is left, in half of the time that remains;
  not where an earlier try already had its files as the same units. A
  reviewer judges the tests themselves: whether a test is tautological, pins
  an implementation detail or a duration, would pass if its leaf were wrong,
  reaches the project another way than a user does, or asserts on a
  docstring that the program itself neither prints nor parses; whether a
  scenario's result depends on the clock, a random number or the machine, or
  a scenario function shows such a docstring; whether a
  migrated test is as strong as its original. It is told where the tests ran
  (the owner's command for one test file, its environment and the
  distributions found beside its interpreter), runs nothing, and is not to
  veto a test for an import that list does not hold. A review
  that answered counts also when a process its session started is not known
  to have ended (its run is `cleanup_pending`): the runner gives a run that
  status only after it has read the answer and checked it, and a reviewer
  leaves nothing else. The same holds for a review of the
  tests a designer leaves out (the sessions are still
  counted by the status of their receipt); a designer's own session is not
  read then, since its files may yet change. A veto
  goes back to the designer once: when the review leaves a leaf without an
  accepted test (it vetoed a valid file of the leaf, or a surviving one when
  it accepted no other of the leaf), or vetoed a file that stood for
  original tests which are open again (also where the leaf keeps other
  accepted files), or vetoed a valid test or scenario file of a leaf that
  keeps another accepted test, and a round may still start,
  one more round asks those leaves again, with the reviewer's reasons as the
  feedback a refused file gets, and what it writes is tried, knocked out and
  reviewed like any round's. A leaf that keeps an accepted test, and of
  which no original test is open again, is asked in that round for a
  revision (`wanted`: `revision` in its payload): its one session finds the
  vetoed files in its workspace as the reviewer read them (`revise` lists
  them, at most eight, what one answer may list), reads the reviewer's
  reason for each and no older refusal of a test, is given no original test
  to migrate, and is told to correct what the reason names without
  loosening what a file checks (but for an assertion on a docstring that
  the reason names, which it takes out) and to write no new test. It is
  asked for
  performance files beside them only where the same review vetoed the
  leaf's performance file. A session of this kind that fails, or that is
  due too late, is marked `revision` among the `runner_failures` and is not
  counted among the design attempts that gave nothing to review: its leaf
  has a valid test, and the file that stayed uncorrected is listed as
  unrevised (below). A leaf whose accepted files only fail, with the leaf
  knocked out, in cases that expect an error is asked once more, while a
  round may follow, for a case that returns a value: a knocked-out function
  raises, so such a case fails under the knockout whatever the leaf returns
  for input it accepts. This is a note, never a refusal, and the files stay
  accepted. The reviewer is told to name in a veto the functions
  at fault. (Before, such a leaf was not asked again. A review judges a
  file whole, so one thing that a reviewer found wanting
  cost every test of the file, and no designer read why: in one job on tqdm
  14 of 17 vetoed files, with 204 tests and scenario functions, were
  dropped that way, and 21 of the cases they held showed a difference in
  the code the job delivered with every check passing.) No round follows
  that second review, so a file
  it vetoes is dropped; a round that is due after the time rounds start in
  is recorded as `design_deadline`, like any round that is too late. The
  records number it one past the rounds a design has (round 3 by default).
  A review that failed gave no reason to hand on, so its files are only
  dropped, and a leaf whose files broke importing is not asked again.
  Every other session that is asked again about a leaf starts from the
  leaf's earlier files too: a later round after a file was refused before
  it ran or by its trial, and the round after a review for a leaf that is
  asked for more than a revision. The refused files of the leaf's earlier
  answers that the session's feedback speaks of are in its workspace as
  they were when they were refused, at their own paths, which are free
  again (`earlier_files` in its request names them, at most eight: the
  ones refused last first, and of those the first by path), and its
  instructions say to correct a file where its reasons can be met by a
  correction and to write another where they cannot. What the session is
  asked for is what it was (tests for a leaf without a valid one, the
  original tests that are open again), and a file its answer does not
  list is not read. A file is handed over only at a path a file of the
  leaf may have, in the leaf's own directory, and to one session of a
  leaf that has several in a round. (Before, such a session read a path
  and the reasons and wrote the file again from nothing.)
  What ends refused without a designer having been asked to correct it
  (a file of a last round or of the second review, of a round that was too
  late, of a leaf that was not asked again) is listed in
  `designed-tests.json` under `unrevised`, each file with its leaf, the
  round and how many tests or scenario functions it held as its designer
  wrote it (`cases`), and the
  job's event and stage 03 of the run page count these files and cases: a
  number of rejections alone does not say that what they checked is checked
  by nothing. They change no status of the job.
- **Leaves without a check.** A leaf that has none when the job is submitted is
  not refused while its tests can be designed: the leaf test policy keeps
  `design` on, a command for one test file is known and the designers have a
  runner (the policy's `runner_argv`, or the job's own codex). Otherwise it is
  refused as for any manifest. A selection that retains no check at all is
  refused too where the design does not run (the review has no leaf test
  policy, or its policy turns `design` off): nothing would verify its
  rewrite, under either strategy. A job that reaches the sealing of its contract
  without any behavior check still stops there, and a leaf the design leaves
  without a valid test is reported as unverified (and stops the job under a
  `strict` policy).
- **What a job is refused for when it is submitted.** A step the leaf test
  policy keeps on is never skipped in silence. While `design` is
  on, the test designers need a runner: the policy's
  `runner_argv`, or the job's own runner when that is codex; a job whose
  runner is not codex and whose policy names none is refused, also when every
  leaf has a check. While `design` is on, a command for one designed test
  file must be known (the next point); a job whose selection retains no
  pytest check and whose policy gives no `test_template` is refused. The refusal
  names the setting to give; `"design": false` turns the
  step off for a job that does not need it. A manifest without an external
  contract is submitted as before: such a job skips the step and says so in
  an event (`leaf_runner_unconfigured`).
- **Internal capabilities.** They need no test of their own and are listed as
  exempted. An internal capability is reached through the external ones that
  depend on it or hold it in the graph: it counts as verified when the checks
  of those, and of what they hold or depend on, passed, and as unverified
  otherwise. One that no selected external capability reaches shows no
  behavior through the external contract: it is no obligation (the ledger
  lists it as retired, with the reason
  `not_reached_through_external_contract`, never as verified), and a rewrite
  may leave it out. The proposal's report names such capabilities when they
  have no check of their own (`internal_capabilities_not_reached`): declare
  what uses them, give them an interface, or leave them out of the selection.
- **How a designed test runs.** As the job's first retained pytest check runs:
  with its program, environment, time limit and `runtime` audit (where the
  project's modules are imported from), so a designed check is audited and
  reports the audit like the retained one. The check's pytest options that
  say how tests run are carried over with their values: `-n`,
  `--numprocesses`, `--dist`, `--maxprocesses`, `-p`, `-c`, `--rootdir`,
  `--confcutdir`, `-o`, `--override-ini`, `-W`, `--pythonwarnings`,
  `--import-mode`, `--timeout`, `--capture` (the value as the next argument,
  as `--option=value`, or written onto a short option: `-n0`,
  `-pno:randomly`, `-Werror`) and the flags `-s`, `--strict-markers`,
  `--strict-config`, `--runxfail`, `--no-cov`. So a project whose checks run
  `pytest -n 0 -p no:cacheprovider tests` has its designed tests run with
  `-n 0 -p no:cacheprovider` too. Left out are the check's targets, what
  selects tests (`-k`, `-m`, `--deselect`, `--ignore`), what writes reports
  (`--junitxml`, of which the command gets its own, `--cov`, `-q`, `-v`,
  `--tb`) and every option not in that list: an unknown plugin option
  written as two arguments (`--reruns 3`) cannot be told from a flag
  followed by a target, and keeping it could put the test file in its
  value's place. Options are read up to `--`: what follows it are targets,
  also one named like an option (`pytest -- -n0`). An option that takes its
  value as the next argument takes that argument with it whatever it looks
  like, so `-k -s` keeps no `-s` and `--timeout -1` keeps both; only
  `--cov`, whose value may be left out, leaves an option after it to be
  read for itself (`--cov -n 0` keeps `-n 0`). A kept option is kept with
  its value or not at all, short options written together (`-sv`, `-vn 0`)
  are not taken apart, and an option given twice is kept twice. A job that
  needs another option names the whole command itself (`test_template`,
  below). A template the owner gives may set `env`, `timeout`, `inputs` and
  `runtime` beside its `argv`, and is taken as it is written.
  A manifest that keeps no pytest check names the command in the policy:
  `--check-validation` with a file that holds
  `{"test_template": {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], "env": {}}}`
  (the interpreter is one that has the project's test dependencies). When
  the selection retains no pytest check and the policy gives no template, a
  job that keeps `design` on is refused when it is submitted, unless no
  capability that would be asked with that command holds Python source: a
  leaf of C/C++, Rust or Go source that the job has a build shell for, and a
  leaf of TypeScript or JavaScript source where a retained check starts its
  test runner, is asked with a command of its own language. The question is
  asked leaf by leaf, of the selection alone: a leaf of C/C++, Rust or Go
  source is that language's also where it holds a Python script beside its
  code, and no pytest file is designed for it, whether a designer of its
  language is started or not; Python files that no selected capability owns
  are not read. In a selection that holds such leaves the refusal names the
  capabilities the command is for, each with the Python file that makes it
  Python's (a tenth or more of the source it alone owns that nanolize reads
  as source is Python, or the manifest names no build shell for the language
  of the rest).
- **What is no longer compared.** The author's feedback and the delivery's
  result report no `signature_changes`, and the self-check compares only the
  names the external contract lists. The parts of a group too large for one
  session are still divided by the original's files, and each part is told
  those files (`part` in the index of its lent files) with every record of the
  group: it implements the external contract entries that its own files define.

`nanolize contract-propose` writes such a manifest from one that has none:

```bash
nanolize contract-propose /path/to/original --manifest manifest.json --output graph-manifest.json --json
```

An agent that works through the MCP tools takes the same step with
`propose_contract` (`path`, `manifest_path`, `output_path`, `keep_checks`, `carry`,
`recover`, `inputs`): the same conversion and the same report, written to a new file and
never over an existing one.

The conversion writes one more thing, into the repository itself: the tests
of a left-out check that use the external contract alone, in new test files
beside the original ones (see "A left-out check is taken apart by test
function" below; `--no-recover` writes none). A job runs from a commit and
refuses tests that are not committed, so commit those files before planning
and submitting. The report lists the ones that are not committed as they
stand, and the one command that commits exactly them:

```bash
# recovered_files.command of the report, for example:
git add -- tests/test_nanolize_recovered_tests_tqdm.py \
  && git commit -m 'Add the test files nanolize recovered' -- tests/test_nanolize_recovered_tests_tqdm.py
```

A review is refused while the commit it would run from lacks the file of a
recovered check, also where an ignore rule of the repository matches the file
and Git therefore lists nothing to commit: the refusal names each path with
its check and that same command. For a file that is not in the working tree
either, it says to convert again.

A manifest that declares no external contract is still planned and reviewed
as it always was. Where the original's measured source holds Python, `nanolize
plan` and `nanolize review` say so in a note on stderr, and the tools
`plan_capabilities` and `start_execution_review` in a `notice` field of their
result: such a manifest holds its author to the original's structure, and the
default is to convert it first. The note changes no plan, plan file, receipt
or digest; ignore it when the original's structure is to be kept.

A graph-contract manifest gets a note in the same places when selected
external leaves state their contract in words only: no entry written as
`Public callable|class|name dotted.name`, no `Program path/to/file.py` entry,
and no retained check mapped to the leaf. The note names them (the first
twenty, and how many more). The test design gives the designer of such a leaf
no name a test may import and no program a test may run, so the leaf is likely
to end a job without a test: three leaves of one project did, whose entries
were one sentence each about the package's metadata, its benchmarks and its
documentation. Write the names users reach in the fixed form (`Public name
pkg.__version__`), map a check to the capability, or make it internal. This
note refuses nothing either; ignore it for a capability that may stay
unverified. A designer whose list of names is empty is told what is left to
it: to test what the entries state through names the contract fixes
elsewhere, by running a listed program, or by reading a file the entries name
as a user would (a Python file with `runpy.run_path`).

The note does not name a leaf of C, C++, Rust or Go source whose own source
the job's build shell builds: the job designs tests of its own language for
it, and a test file of such a language enters through the project's public
headers and exported items, by no entry. The note does not ask for the
toolchain: where it is missing for the job, such a leaf is asked for pytest
files and is not named either. Whether a shell builds the leaf's own source
is asked of a shell of the kind `sources` alone: under a `cmake` shell every
leaf of C or C++ source counts as built, since which files that shell builds
is known only once the tree is configured, and a build shell of Rust or of Go
takes every leaf of that language out of the list, whichever crate or module
holds its files. A leaf of such source without a build shell is named like
any other, and so is a leaf of C or C++ source none of whose source files a
shell of the kind `sources` holds in its patterns (a leaf of headers alone
counts as built): where the job
has a pytest command it asks such a leaf for pytest files, which enter through
the `Public` and `Program` entries alone. It needs a build shell that builds
its source declared in the manifest (`build_shells`), a check or, where the
job has a pytest command, such an entry of a name its users reach from
Python, after which it is no longer named; where no shell can be declared (a
Rust crate that builds only a `cdylib`), the check or that entry is the way.
A job without a pytest command asks nobody for tests of such a leaf: there an
entry takes it off the list and gives it no test, and the note offers none
where the plan shows no such command (no retained check starts pytest, no
selected capability holds Python source).
A leaf that owns a Python script beside its Rust or Go source is
a Python leaf, and named, until the manifest names the shell, which makes it
a leaf of its other language where Python is less than a tenth of its own
source; with a tenth or more it stays a Python leaf, and named.
The note reads the shell as the job does where planning has the repository:
the manifest's entry, else the `Cargo.toml` or `go.mod` at the project's top,
and where that file gives the job no shell (such a crate, or a workspace
without a package of its own) the leaf is named. A package file that cannot
be read or parsed gives no shell either. A plan that names no repository, or
one whose repository is no directory, is read by its names: such a file at
the top then counts as the shell.

It reads the Python source without running it. A public name of a public
module is proposed when the module, or the package that re-exports it, lists
it in `__all__` (a computed `__all__` is read as every public name the module
defines or imports from the project); for a module without `__all__`, when a
test, an example or a script uses it. Re-exports and star imports are followed, a name that is a
module of the project is no entry by itself, and a name that nothing the
reading follows binds is listed under `unresolved_exports`. A class comes with
its public methods and a program with the options it adds. A capability lists
at most 3,000 entries, so that a module's whole public interface fits (a
library of small functions exports several hundred names from one module),
and at most 1,000,000 characters in them together. A proposal gives a whole
manifest at most 8,000 entries: each is one record of its knowledge, which
holds 10,000, and the rest is left for the graph's behavior records.
Where a project exports more, the largest capabilities
give way first, each to the same number. What a proposal cuts for any of
these bounds is counted under `truncated`, never dropped in silence.

Where nothing shows which names of a top-level package its users rely on
(none of the routes above gave one of its names an entry: an `__all__` that
is empty or lists submodules, and a check that only imports a module, give
none; and its owner declared no contract for a capability of it), every
capability of the package is internal: no test can be designed for it. A
repository without tests is usually such a package. The conversion then lists
the names the package's public modules define themselves (no leading
underscore, nothing a module imports, no private module, nothing that an
`__all__` of the module leaves out, no name the imported module would not
have; a `__main__` module as a program of its own), by capability, in the
report under `proposed_without_evidence`, with how many it lists (`entries`,
at most 400) and how many it left out (`left_out`). Only modules that users
import are read for it: source in a package, or a module by itself beside
the packages; not a test module, `setup.py`, `docs/conf.py`, an example or a
script. This is a proposal
without evidence and is kept apart from the entries above: nothing says that
any of these names is relied on, and helper functions may be among them. An
accepted entry is kept by the rewrite and gets tests designed for it, which
holds the rewrite closer to the original's structure and costs size. The
proposal enters the manifest only when the conversion is asked to accept it
(`--accept-proposed-names`, the tool's `accept_proposed`), from the manifest
that was converted or from the one that conversion wrote: the capabilities
are then external and carry `interface_proposed: true`, and the report says
what was written (`accepted`, `accepted_capabilities`, `accepted_entries`).
Planning and a review name every such capability of the manifest in their
notice (the ones the opening selection leaves out said apart), and the review
page counts them in a line of its notes and says it beside the entries. An
owner who has reviewed the entries may take the mark off, and one who wants
only some of the names writes those into the manifest by hand. The proposal
is never made for a package of which something shows the surface, and never
adds to a capability that has an entry by evidence. A module is named
from its first package directory on, and by the directories before it when
the project's own files import it that way (a namespace package); packaging
that maps names elsewhere is not read. The detailed `knowledge` library is
left out, and so is every check whose test files use project names outside
the proposed contract (`--keep-checks` keeps them); the report lists them with
the names, and the capabilities they covered get their tests from the test
design. The code a check carries in its own command (`python -c "..."`) is
read like a test file, and the names such a check uses are proposed as part
of the contract, private or not: its owner wrote it into the manifest, so it
states what has to hold and is never left out for a name it uses. A check whose
command names no test file and carries no such code (`pytest` alone, a script
outside the repository) cannot be looked at: it stays and is listed under
`checks_not_inspected`, and the job runs all the same. A test module that a
check runs by name (`pytest microbenchmarks.py`: production source by its
name, a file of tests that no production file imports) is that check's
test file like one under `tests/`: it is read, and the public names it uses
count as used by a test. It is that for the check that names it alone. To
every other check it stays a module of the project: one that uses its
private names is left out like any other, and its public names that a test
uses are in the contract. The freeze keeps such a module as the original's
only where a kept check freezes it (among its `inputs`, or by its command
where it compares exit codes); where the check that names it is left out,
the module is production source that the author rewrites.
A check that is certainly coupled to private structure is left out as well:
it imports a private name of the project (a part starts with an underscore; a
dunder name is none), or reads, calls or assigns a private attribute off a
name it imported, in its own test files or in a test module they import. The
freeze audit flags such a check (`structure_coupled_test`), so it could not
count as a valid test of a leaf, and it would hold the author to private
internals. Where the reading only infers the coupling, and where the
coupling is in a file the check shares with other tests (a `conftest.py` or a
package's `__init__.py` above its files, in whatever form: one line there
would otherwise cost every check below it), the check is kept and the name
it reaches is stated
in the contract of the capability that holds it, as an entry of its own
(`Public name pkg.Class._cache (an attribute of its instances: a kept check
of the original reads or replaces it)`), so that the author keeps the name
from the start: a private attribute off an instance the test made of a
class the contract lists (a variable that is only ever bound to a call of
that class, in the function whose variable it is: two tests that each call
an object of their own `it` are read apart, and a variable of the module is
every function's that binds none of that name; a parameter that its
function does not bind again is read by the whole file instead, and is an
instance where every binding of its name anywhere in the file is a call of
that one class, as with a fixture `def obj(): obj = Target(); return obj`
beside `def test_a(obj)`), a private attribute read through a class that the
test file itself derives from a class of the project (`class Computed(Target)`
in the test file, at its top or inside a function, also a class of such a
class: `Computed._hook()`, `getattr(Computed, "_hook")`, an instance of it,
and in the class's own methods `self._hook`, `cls._hook` and `super()._hook`
are read as `Target._hook`, where the project's source shows that `Target`,
or a class of the project it derives from, binds `_hook`: in its body, by
`self._hook = ...` in one of its methods, or in its `__slots__`. A base is
followed as the project's module writes it, by a plain name or through a
module of the project that the file imports (`class Target(base.Base)` after
`from . import base`, `import pkg.base` or `import pkg.base as b`), with its
type parameters or without (`class bidict(MutableBidict[KT, VT])`; in the test
file `class Computed(bidict[t.Any, t.Any])` is a class of `bidict`), and a
class that a package passes on with a star import is the class of the module
it names. In the test file a name that the module binds once, by a plain
assignment at its top, to a name of the project stands for that name
(`Alias = Target`, then `class Computed(Alias)`), like an imported one. An attribute
that the project's class is not seen to bind is no name of the project for
certain and is not reported: a marker the test keeps on an instance of its
own class, or an attribute of a base outside the project, such as
`_testMethodName` of the `unittest.TestCase` that a class of the project
derives from. Not an attribute that the file binds itself either, in the body
of the class or of a class of the file above it, by `self.name = ...` in one
of their methods or by assigning `Computed.name`; and only where every base
of the class is a name of the project, `object` or such a class of the file,
and it has no metaclass: a class from elsewhere may be what defines the
attribute), a name
given as a string to `getattr` (without a default), `setattr`,
`monkeypatch.setattr` or `mock.patch.object`, a private name spelled in a
string, the name `mock.patch("pkg.mod.name")` replaces, and an attribute a
test assigns that the contract does not cover. A string counts only where it
spells a module of the project or a name one binds, and not where it is data
in a comparison: an operand of `==` or `in`, an element of a tuple, list, set
or dict that is one, or part of such a literal that a name is bound to once
and that is only compared. An assertion that a documentation setting lists
`("py:class", "pkg._structures.Infinity")` compares the string and looks
nothing up, while the same string given to `importlib`, `mock.patch`,
`sys.modules[...]` or a parametrization may be resolved and still counts. A
string that a test puts together is read as the string it spells where a
reading can tell: an f-string whose fields are plain, `a + b`, `"%s.x" % a`
and `"{}.x".format(a)` with a constant format, `".".join([a, b])`,
`module.__name__` for a module of the project (a class's `__name__` is not
its dotted name) and a variable that is bound once, so that
`importlib.import_module(f"{pkg.__name__}._types")` is `pkg._types`; a name
relative to a package is read with it (`import_module("._types",
package=pkg.__name__)`, one dot). The whole string is the name, not the parts
it is put together from. A string that is only known when the test runs
(`f"pkg.{backend}"`, `pkg.__name__ + suffix`) names nothing a contract could
state: a whole check is not held to it and the freeze audit says nothing of
it, and only where one test is judged (below) does it count. Not read:
`getattr(obj, variable)`, and a name that a function puts together. The
same holds where a designed test is checked against the external contract
(`outside_external_contract`), which reads string constants alone. A name that a test takes from its own package
is followed to the name of the project it stands for: where a test package's
`__init__.py` says `import tomli as tomllib` and a test `from . import
tomllib`, `tomllib._parser` in the test is `tomli._parser`. The name is
followed through relative imports and through absolute ones that a file
beside or above the test answers, from module to module, where each binds
it by an import, by assigning another name of its top level, or by the
module that `importorskip` or `import_module` is given by name; the freeze
audit follows it the same way. A name whose module does not show what it is
(the result of a call, a name it gets by a star import, a name bound to two
names of the project) cannot be followed: what a test reads off it is not
seen, and the report names it under `test_side_names_not_followed` (`file:
name`) for a reviewer to look at. The entry is put after
those of the name it is a member of, in the capability that lists that name
or owns its module; an internal capability stays internal, and the name goes
to the check's own capability or the nearest external one above the owner.
Stated names count against the manifest's bounds like proposed ones. The
report lists these checks under `checks_kept_with_names_stated` (and under
`checks_kept_with_names_not_stated` where the name could not be stated: the
owner declared that capability's contract, which stands as it is, no
external capability could take it, or a bound was reached). The audit takes a
name the contract states as no private structure, so it flags none of them.
A check is judged against the contract as it stands in the end: one that was
left out only for a name another kept check had stated is kept after all.
Both judgements are by file. A
kept check that reaches internal names through an object a fixture hands it
still holds the rewrite to them. All of this is a static reading of the test
files, without running them: it follows the forms named here and no others.
A way to reach private structure that is not among them (a name that a
helper function returns, `getattr` with a variable, a name bound under a
condition or inside a function, a base that is a call) is not seen, and such
a check or test is taken for one of the public interface; that is a known
limit of the reading, and a new form is added when a project shows one.

**A left-out check is taken apart by test function.** A check that runs a few
coupled tests among many used to leave whole, and the tests beside them that
use the public interface alone left the acceptance with it. The conversion now
judges each test function of such a check's files with what it needs: the
function with its decorators and parametrization; the helpers, classes,
constants and imports of its file that it uses; of its class the `setUp` and
`tearDown` methods (in their unittest and pytest spellings), the methods it
names and the fixtures it takes; the fixtures it takes by parameter name or
names in `usefixtures`, in its class, its file and the `conftest.py` files
above it, with every autouse fixture in reach; what runs for every test of the
file (its top level outside the definitions, pytest's hooks, the module's
setup functions); the test modules its imports bring; and the top level of
every `conftest.py` and package `__init__.py` above it. What a test needs is
taken by name (a name it reads, a parameter, for the members of a class an
attribute's name, a string that spells an identifier), which takes more than
Python would and never less. Whether that text is coupled is decided by the
one reading the conversion and the freeze audit share, on the text as it would
be written. Each test gets one disposition:

- `kept`: its whole file uses nothing beyond the contract (another file cost
  the check). The file runs as it stands, in a check of its own, unless a kept
  check runs it already.
- `recovered`: the test and what it needs use nothing beyond the contract. It
  is written into a new test file beside the original one,
  `test_nanolize_recovered_<original name>.py`, which holds the recovered
  tests of that file line for line as they stand there: the original file
  without its other tests, or, where a helper that none of them uses is
  coupled, only what they need. No assertion is touched; an import that keeps
  some of its names is the only statement written again. The file lies beside
  the original so that the `conftest.py` files above it, its relative imports
  and the paths it builds from its own keep working. A file of that name is a
  test file wherever it lies and whatever it imports, also beside the source,
  where a nested `test_*.py` that imports neither pytest nor unittest counts as
  production source: its commit leaves an imported graph current, and no
  capability has to own it. It enters the manifest as
  a `contract` check of its own, whose command is the left-out check's pytest
  command with that file to run, whose `test_nodes` are that file and whose
  `inputs` are that file and the single files the left-out check declared (a
  configuration, a data file), never a directory: a directory among the inputs
  would count pytest's cache as a change of the acceptance evidence. A job measures it like any check: it has
  to pass on the original, the same way each time, and to fail with its
  capability knocked out.
- `migrate`: the test, or something it needs, uses a private name or a name
  outside the contract, and it uses the public interface too. The behavior it
  protects needs a test written another way. A test is judged alone here, so
  a name it only puts together when it runs counts as well: a string that
  certainly starts with a module of the project (`f"pkg.{backend}"`) and is
  given to `import_module`, `__import__`, `importorskip`, `find_spec`,
  `resolve_name`, `mock.patch`, `monkeypatch.setattr` (not to a method called
  `patch` of any other object) or the subscript of `sys.modules` may name a
  private module, and the test is not called public
  (its entry names `pkg.(computed name)`). Two more kinds of test need a test
  written another way though they use nothing beyond the contract: one that
  nothing shows to test a capability, and one that reads a file no candidate
  can hold (both below).
- `internal`: what it reads of the project is all beyond the contract.
- `not_behavior`: it holds no statement.
- `deselected`: the left-out check's own selection (from its command, the
  configuration's `addopts` or its `PYTEST_ADDOPTS`) leaves it out, read statically as
  pytest reads it: a `-k` or `-m` expression by pytest's grammar, and a node id given to
  `--deselect`, which leaves out every test whose node id starts with it (a case, a
  test, a class, a file, a directory). The original check never ran it, so it is neither
  recovered nor unverified, and no check is made for a file of which the selection
  leaves no test. A mark is read where it is written as pytest's: `pytest.mark.NAME`
  under the name the file's top binds once to the package (`import pytest`,
  `import pytest as pt`), or `tag.NAME` of a name the file's top binds once to that
  `mark` (`from pytest import mark`, `from pytest import mark as tag`,
  `tag = pytest.mark`). A class body is read the same way for the decorators and the
  `pytestmark` it holds (`billing = pytest.mark.billing` above `@billing`), and a name it
  binds hides the file's. A name is read only where it can mean one thing: bound once,
  by a plain statement of the file's top or of the class body above its use, not bound
  or unbound another way as well (an assignment expression, `del`, an `except` clause)
  and declared `global` nowhere in the file. The call of a mark that a name is bound to
  (`cases = pytest.mark.parametrize(...)`) is read where the name was bound, with what
  the names inside it (`marks=billing`) meant there, not where the name is used. A
  selection that cannot be read statically (marks not written as
  marks; the `mark` of anything else, which may be the repository's own:
  `helpers.mark.NAME`, `tag = helpers.mark`, a `mark` the file defines; another name
  imported from pytest such as `MARK_GEN`; a parametrization or fixture that is not
  literal; collection hooks; a
  deselected node id that names a case of a test whose cases are not literal, one from
  `addopts` or `PYTEST_ADDOPTS` that names a part of a test file (a class, a test, a
  case) of which the selection leaves another test, since only the command's own node
  ids are renamed with a written file and a written file may hold that part again, or any
  where pytest's rootdir may not be the repository's root, since a node id starts
  there: only a pytest configuration at the root pins it, and with a `setup.py` or a
  `pyproject.toml` without a pytest table alone it is whatever lies above the tree the
  check runs in) leaves the check whole, listed under `recovery_skipped_checks` with why. Two assumptions stand
  behind a reading. A decorator of another library sets no mark: one whose name is a
  builtin or is imported from another library at the file's top (`@mock.patch`); a
  decorator of a name nothing is seen to bind is not read. And of
  the marks that an installed plugin puts on a test while pytest collects it, which no
  test file writes, two are known: `hypothesis` (Hypothesis marks every test that
  `@given` wraps) and `asyncio` (pytest-asyncio's auto mode marks every `async def`
  test). An expression that names one of them is not read for a test that may get it (a
  test under a decorator that is no mark, an `async def` test), so its check stays whole;
  a mark that another plugin adds is not seen, and a test selected by it alone is
  recorded as `deselected`.

A test file that differs from the commit (an uncommitted change), or is in no commit, is
not taken apart: what a written file holds must be what the commit holds. It is listed
under `recovery_skipped_files` (`uncommitted_changes`) and its tests stay unverified until
the owner commits or discards the change and converts again; a file that two left-out
checks select differently is held the same way (`selected_differently`).

No private name is stated in the contract for a recovered test: a test that
needs one is not recovered, also where the name is in a fixture of a
`conftest.py` it takes or in what a `conftest.py` runs for every test. A name
the contract already states for a check that was kept whole is part of the
contract for these tests too. A test that names something by its own test
file's module name in a string is not recovered either (`migrate`): what it
says holds in that file alone, as where a test expects `<test_options.Class1
object at ...>` for an object of a class the test file defines. The file's
path in a string (`tests/test_options.py`) is no such name.

A recovered test belongs to the capabilities whose public names it and what it
needs use: the capability whose contract lists the name, else the one that
owns its module (for an internal capability the nearest external one above
it). A capability that every selection holds beside another one of the test is
not declared (the other depends on it or lies below it, or it is a permanent
foundation), so a check is retained exactly when its tests can run: a
selection that leaves a capability out retires the recovered checks of that
capability and pulls nothing of it in. The tests of one file are written into
one file for each such list (`..._1.py`, `..._2.py` where there are several).

Beside what its tests test, a recovered check declares what its file cannot be
collected and run without: the capabilities of every project name that the
written text uses, the names it only imports among them, and a module it
imports by a name in a string (`importlib.import_module("pkg.speech")`,
`pytest.importorskip`; such a module is judged against the contract like one
an import statement names); and those of what the files around it use that
run with it: the test modules its imports bring, the package `__init__.py`
files above it, and of every `conftest.py` above it the imports of its top
level (pytest imports the file before any test below it), what it runs for
every test and the fixtures the tests take. The module a name is imported
from counts with the name: `from pkg.api import run` needs the capability that
owns `pkg/api.py` beside the one whose contract lists `pkg.api.run`, which is
what the scope audit reads off the import. The packages further up do not
count (a candidate has a package there whatever it holds): the tests of
`pkg.contrib.logging` do not leave with the capability that owns
`pkg/contrib/__init__.py`. The file itself is written as it
always was, the original without its other tests: a test needs more of its
file than it names (a function that a decorator registers, a fixture that
stands in for one of a `conftest.py`, a statement that sets something up), so
an import or a constant at the file's top that only the other tests use stays
in it, and the check says that it needs that capability. A selection that
leaves the capability out then retires the check instead of keeping one that
no candidate could pass, and the scope audit (`audit_check_scope`), which
reads the import statements of a check's test file, finds a recovered check
complete without a manual edit of the manifest. A file whose every test is
recovered still runs as it stands (`kept`) where the whole of it needs no
more than each of its tests declares. Where it needs more (an import at its
top that no test uses), it is written like any other and its check is a
recovered one that declares that too: a check of the original that declared
more than its tests test would be held as a mixed check, which nobody could
adapt, and stop the job. The cost of declaring instead of cutting: the tests
of a file leave with any capability the file imports, and the job's record
then calls them out of scope. Two things are left out of what a file needs: a capability that
every selection holds, which decides nothing (where the required capability
that owns a package's `__init__.py` depends on the parts it re-exports, it
would otherwise stand for all of them, and every check of the package would be
a check of it alone); and nothing is taken away from what the tests test, so
a check stays the check of that capability whatever else its file needs. Not
seen: what a test only needs when it runs (a command that dispatches to
another capability).

A test is recovered only where something shows which capability it tests, or
may. What shows it is read from the test's own part of its file: the test with
what it asks for as Python scopes names (a local variable called like a name
the file imports, or like a fixture, asks for nothing), and nothing that is
written for every test of the file, so that an autouse fixture or a statement
of the file's top level that calls the project shows nothing of one test. In
that part: a name of the project that it reads or imports; a fixture of a
`conftest.py` above it that it asks pytest for (a parameter, a name given to
`usefixtures`) and that does; a test module it imports that does; a module of
the project that it imports by a name in a string; or a command of a Python
interpreter that it writes out and that runs a module of the project with
`-m` or Python source that uses the project with `-c` (`[sys.executable,
"-c", "from pkg.cli import main; main()"]`; what such source uses is judged
against the contract like the test's own code; a program the contract lists
may be run by its module name, and a package by its own: `-m pkg` runs
`pkg/__main__.py`, and the check is one of the capability that owns that
file). The same flags of another program are no such command (`git commit -m
pkg`).

Where the test's part may reach the project in a way that no reading follows,
the conversion does not know what the test tests, and the test stays where it
was before this rule: recovered, with the capabilities its check declared.
That is so where the part starts a program or runs or imports code that it
names only when it runs (`subprocess`, `os.system`, `runpy`, `exec`,
`importlib` with a name it computes); where it asks pytest for a fixture that
neither its file nor a `conftest.py` above it defines and that is none of
pytest's own (a fixture of a plugin, or one that a `conftest.py` imports or
names in `pytest_plugins`); where it reads a name that only a star import of
the project or of a test module can bind; and where it imports relatively
from what is no test module (tests that lie inside the package).

A test without any of these checks something else (the text of a workflow
file or a license, the layout of the repository). It used to take the
capabilities its check declared and was written into the file of the tests
that do test them, where nothing judges one test of a check: the knockout of
a capability fails the other tests of the file, so the check is valid, and
the test stays a criterion that no repair of that capability can satisfy.
Such a test is `migrate`, with the reason "It reads no name of the project's
contract, so nothing shows which capability it tests." and the capabilities
its check declared, whose designers are given it: a designed test that takes
it over has to fail when its leaf is knocked out, or the designer leaves it
out with a reason. A file with such a test no longer runs as it stands: its
other tests are written into a recovered file.

A test that reads a file which other tools run or obey (a workflow under
`.github`, an editor's or an agent's settings, a CI service's file at the
top of the repository) is `migrate` as well, with that file named in its
reason: what an author writes at such a path is left out of every candidate,
and the original's file is there only where the manifest carries it
(`carry`) or the test's check declared it as an input, which the recovered
check then freezes. The file is found by its name, however the test gets to
the repository (the place of its file, the working directory, a fixture): a
string of the test, strings joined with `/` (`ROOT / ".github" / "workflows"
/ "publish.yaml"`, also behind a call that holds the beginning: `Path(".github")
/ "workflows" / "publish.yaml"`) or given to one call (`os.path.join(root, ".github",
"publish.yaml")`, `ROOT.joinpath(...)`), read from the top of the repository,
where the repository has a file of that name. Two things are no name of the
repository's file: what the test joins to a temporary directory that pytest
hands it (`tmp_path / ".pre-commit-config.yaml"`, a call on such a directory
or with one as its first argument, also through a variable made from one),
which is a file of its own making, and a string the test only compares or
asks something of. A directory of such files that a test lists (`(ROOT /
".github" / "workflows").glob("*.yml")`) is not seen, and a file that a test
writes at a plain relative path after it changed into a temporary directory
is taken for the repository's.

A test that uses two capabilities of which neither needs the other
declares both, and a selection that keeps only one of them retires that
check too: its tests use what was left out, nobody wrote the check and so
nobody could adapt it, and held as a mixed check it would be refused at
submission. The selection page lists it among the retired checks, and the
record of the original checks says that those tests are outside the selected
scope. A check its owner wrote for two capabilities still needs an
adaptation, as before.

The files are written when the conversion runs, and only then: the same input
gives the same bytes, a file whose original changed is written again and
listed as `changed`, and a file of that name that the conversion did not write
(its first line does not say it was generated from that original file) is
never written over: the conversion stops before it writes anything and names
the file. A written file that nothing runs any more is listed as `stale` and
left where it is. The report's `recovered_files` holds `written`, `changed`,
`unchanged`, `stale`, the files to `commit` (those that are not committed as
they stand) and the `command` that commits exactly them. For an owner who
declines that commit, `discard` is the command that takes exactly those paths
back to what the last commit holds: what is staged of them is unstaged, a
file the commit holds is restored from it, and a file that is in no commit is
removed, also one that an earlier conversion wrote and nobody committed. That commit is the
owner's wherever an identity is set for the repository (its own or the
account's configuration, or the environment): `commit_identity` is then
`owner`. On an account that sets none, Git left to itself composes one from
the account's name and the host's, which nobody chose and which a pushed
commit would publish, or, on a host without a domain, stops with "Author
identity unknown" after the file was staged. Git is therefore asked with
`user.useConfigOnly`, and where it then has no identity the
command names `nanolize <nanolize@localhost>` as author and committer
itself and `commit_identity` is `nanolize`. Git takes that name only where
it has nothing more particular: with an author in the environment and no
committer, the commit's author is the owner's and only its committer is
nanolize. `commit_identity` is then `mixed`, and `commit_author` and
`commit_committer` say it for each of the two. Nothing is planned before the
command succeeded: where it fails for another reason (a hook of the
repository, a signature that cannot be made, a locked index), what it
staged is left as it is and the failure is reported. The commit goes to the
branch that is checked out (`branch`), and that is the run's input branch:
nothing nanolize adds before a job is committed on a branch of the user's,
and their checkout is not written to. `nanolize input-branch <path>
--state-root <dir>` (MCP `open_input_branch`) makes the input branch,
`nanolize/input-<short id>`, from the commit that is checked out, in a second
worktree of the repository under the run's state directory, and names that
worktree's path. From there on that path is the repository of the run: the
conversion writes into it, the plan is made from it, the review is started on
it, and the job's result branch starts from the input branch's commit. The
same command with `--commit <files>` (the tool's `commit`) commits files of
that worktree on the input branch, with the identity rule above: the
recovered files, or test files a host wrote there at the user's request for
a repository that has none. It refuses to make the worktree where a tracked
file of the checkout differs from its commit, or a source, test or
dependency file is in no commit, since a job run from the worktree would
leave those out in silence. After a run the user's repository holds the
input branch and the result branch beside the branch they work on, which has
no new commit. `nanolize input-branch <worktree> --close` (MCP
`close_input_branch`) removes the input worktree again, the way Git removes one, with its
record in the state directory; the input branch stays, with what was
committed on it, unless `--delete-branch` is given (Git deletes no branch
that a worktree has checked out, so the worktree goes first either way). It
touches only a worktree that the command made and that worktree's own
branch, and refuses while a job of the state can still run or be resumed or
has resources to release, while a review started on the worktree still
runs, and where the worktree holds changes or files that are in no commit
(`--force` lets those go).
A review that is started on an input worktree says so in its receipt
(`input_branch`: the branch, the worktree, the commit, what the user had
checked out, and the files the input branch added or changed), for the
run's last report.

Where another branch than an input branch is checked out, the conversion
writes nothing. Neither does it where none is: with a detached HEAD a
commit would belong to no branch and be lost to the owner with the next
checkout, and in a directory that is no repository none can be made. What
needs no writing is recovered all the
same: a commit that holds the files of an earlier conversion as they would
be written now (a tag, a CI checkout, a branch the input branch was merged
into) gives the same manifest there as on the input branch. Where one file
would have to be written or committed, the
conversion recovers nothing, leaves the checks out whole and says why
(`recovery_skipped`, which tells a branch of the user's, a detached HEAD and
a directory that is no repository apart). A written file that an
ignore rule of the repository matches is in no commit unless it is added
by force: such files are listed under `ignored` and the command adds them
with `--force`, as nanolize adds the tests it designs. A hook of the
repository that changes a file as it is committed (a formatter, an import
sorter, a notice put above the first line) leaves other bytes than the
conversion wrote; the next conversion takes such a file as its own while
its header names the same original file among its first 60 lines and it
holds the same tests apart from layout, comments and the order of its
imports, and lists it as `unchanged`; where it holds anything else it is
written again. The output path is looked at before anything is converted,
and a conversion that is refused after it wrote its files (a manifest no
job could run, a record that is too large) puts back what stood at their
paths: a refusal leaves the repository as it was; `checks_split` says
for each left-out check how many of its tests went where and which checks run
them now, and `checks_recovered` what each new check is. The delivered result
holds the written files as the frozen tests they are, beside the original
test file; test files count on neither side of the size comparison. Where the
left-out check is run by a program other than pytest no command for a written
file is known: nothing is written and its public tests are recorded as
`migrate` with that reason. Where a check selects tests of a file by node id,
only those are judged. `--no-recover` (`recover: false`) leaves a check out
whole as before and writes nothing into the repository. What is not seen: a
test defined by an assignment or made when the file runs, and whether a
written file passes on the original (the job's baseline says).

What leaves acceptance this way is recorded in the manifest itself, under
`original_checks`: one entry per check that left, with the owner's check entry
unchanged, the names it was left out for, and the test functions of its files
as a reading finds them (a `test*` function at a file's top, or such a method
of a class pytest collects; a parametrized test is one). Each test says whether
it is `coupled`: whether the part of the file it stands on, with only the
imports, assignments, helpers and fixtures it uses, reaches anything beyond the
contract. The reading is the conversion's own, so a private attribute read off
an expression, which that reading does not follow, does not make a test
coupled. For a check that was taken apart by test function (`left_out` is
`split`) each test also has its `disposition`, which every reader takes before
`coupled`, and with it the `check` of the manifest that runs it (`kept`,
`recovered`), or the `reason` it needs another test, the `names` beyond the
contract it uses (at most ten) and the `capabilities` it belongs to
(`migrate`, `internal`): the tests with `migrate` are what the test design
is given to write another way. Nothing is run to write the record, and its numbers count test
functions as written, a lower bound of the cases a run reports. A test function
is one thing whatever number of left-out checks name it (a check of the whole
suite and one of a single file of it): it stands under each of them in the
record, every total counts it once, the job settles it under all of them at
once, and the replay runs its file once (for one command: the same program,
arguments, input and environment, whatever else the two checks declare). The report
gives the totals (`original_checks`: checks, tests, public tests). The record
travels with the manifest into the plan: the review page says before anything
is submitted how many original check groups did not stay in acceptance as
written and for which capabilities (those the selection keeps), and of their
test functions how many are criteria again, how many the test design is asked
to rewrite, how many were set aside and how many left with their check; it
says that a job delivers with gaps only when some of them will stay unverified.
It counts within the selection it shows: a test that is a criterion again is one
while the check that runs it is in the selection, is outside the scope when that
check leaves with a capability it declares (a check of recovered tests), and is
unverified when that check needs adaptation, as the job's record will say.
(The plan's public view carries no name: each check lists its tests as numbers,
`original_tests` says for each number what the conversion decided, and
`original_runs` with `original_runners` give for a criterion the capabilities of
the check that runs it.) A job
counts them. While a test of such a check is unverified, the delivery
acceptance lists the gap `original_checks_not_verified`, which is missing
evidence and no failure: a job whose checks and installation all pass ends
`completed_with_gaps`, its summary says how many test functions of how many
original checks nothing verified and how many of them use only the public
interface (also when another gap is open beside it, such as a missing
installation check), its result has the counts by check (as `original-check-N`) and by
capability, and the delivery report shows them where each capability is read.
The names stay in the job's private `original-checks.json`. A test counts as
migrated only while the check that stands for it is a check of the job's plan:
one settled by a design whose files never joined the plan reads as unverified.
A manifest without the record is the manifest it was, and its jobs end as they
did.

When such a job delivers, it replays those tests once on the delivered code
(`original_replay`), as a measure and no criterion. Each test file of a left-out
check runs as one process with a time limit of its own (600 seconds unless the
owner says otherwise), started as its check is started and confined as any
check, first on a copy of the original and then on a copy of the delivered
code, one file after another. A pytest run of a file is given `--maxfail=0`
as its last option, so no limit of failures of the command or of the
project's settings (`-x`, `--maxfail`) ends it: every test the command
selects in the file runs on both sides and is judged by its own outcome. What
else ends a run early (`--stepwise`, a conftest that sets the limit itself)
still does. The files run where the job's checks run. The
copies are made in the temporary directory or, in a job whose checks run on a
compute node, in the job's directory (`original-replay-trees`), which the node
sees; they go when the replay ends. Both copies get the original's version of the
test file with the imports of the project at the file's top made safe: a name
whose import fails becomes a placeholder, and what the file's top makes of it
is a placeholder too, until the file is imported; from then on using one fails
in the test that uses it. So a name the delivered code does not have fails the
tests that use it and not the collection of the whole file. No other line of a
test file changes. With a test file both copies get, made safe the same way,
what it brings with it of the original's test side, as the conversion read it:
the helper modules it imports, followed in turn, and the `conftest.py` and
package `__init__.py` files above it. So a helper module that imports a name
the delivered code does not have is still imported, a test that uses the name
while it runs fails alone, and the delivered code's own file of that name is
never what runs. The guard has a limit: a placeholder is harmless only while
the file that imported it is itself being imported. So a test file that uses a
helper's missing name at its own top (the arguments of a `parametrize` that a
helper's function computes with it) still loses its whole collection, and
every test of that file then passes no more. No module of the project is among
the files brought: each side keeps its own code under test. Each of these
files is written as a file of the copy's own: a symbolic link that a test of an
earlier check left where it goes, or at a directory above it, is taken out of
the copy and never written through, so nothing of a replay is written outside
its two copies.
A test function passed when a run reported at least one of
its cases and none failed. Where two left-out checks run one test file with
different commands (one suite under two environments), a test is judged under
each command by itself, the original's run of that command against the
delivered code's run of it: it passes on the original when one command passes
it there, passes on the delivered code only when every such command does, and
counts once, in whatever order the manifest lists the checks. The result
counts, apart for the public tests, the
structure-coupled ones and those that are criteria again: how many there are,
how many of them a run on the original reported (`replayed`: a test that no
run reported is another thing than one the original does not pass), how many
pass on the original, how many of those pass on the delivered code
and how many do not. A test whose file's run on the delivered code ended without
a result of its own (the job's time ran out, the file was not started) is not
run: nothing was learned of it, it is no difference, and the report says how
many there are. Only a public test that passes on the original and no
more on the delivered code is a behaviour difference; a coupled test that stops
passing is counted and no difference, since a rewrite is free to change the
structure it reaches; a test set aside in the job's record counts in no group.
What is replayed is what left acceptance: a test that is a criterion again (its
whole file stayed a check, or it was recovered into another file that is one) is
run by the job's own checks and is never counted among the public or the coupled
tests, and a test file that holds no other test is not run. Where it shares its
file with tests that left, it runs with the file and its group says how it came
out there. A test that a test of the design stands for (migrated) still counts
as the public or the coupled test it is: the replay asks the original test
itself. So with the default conversion, which recovers the tests that use only
the public interface, no public test is left to replay: the group a behaviour
difference is read from is empty by construction, and the report says that the
replay then measured the structure-coupled tests (those marked for migration),
not that it found no difference. The public group has tests where a check left
whole (`--no-recover`, or a check the conversion could not take apart).
The delivery's result (`original_replay`) and its report give the counts for
the whole delivery and per capability, for each of the three groups: a
capability's row is not the public group alone, which is empty wherever the
conversion recovered the public tests. The totals also say where the tests
that use only the public interface are counted (`public_interface`: how many
there are, as the record of the left-out checks counts them under `public`,
and how many of them left acceptance, are criteria again or were set aside),
so that "0 public tests" in the replay beside "84 public tests" in that record
reads as what it is: all of them are criteria again and count in `kept`. The
job's private `original-replay.json`
lists the differing public tests by name for its owner. The replay runs after
the delivery is decided and changes nothing of it: not the status, not the
candidate. Nothing of its result is given to an author, the controller or any
other agent of the job, and no author is shown the tests, so for a rewrite they
stay a set it never saw. The tests marked for migration are read by the job's
test designers, who write the tests that stand for them: for those the replay
asks whether the original test still agrees with what was designed from it. No
model is called. A replay that cannot be made, runs out of time or is switched off
(`--original-replay off`, `original_replay: false`) is recorded as that and
fails no delivery; `--original-replay SECONDS` (`{"seconds": N}`) sets what one
test file's run may take. The replay ends a minute before the job's own time
does: a file whose turn comes with less than its limit left of that time gets
what is left, and none is started after that.
A check without a `role` stands as the original's own test, and where there
is an upstream commit to compare with (`provenance_ref`) the leaf test
validity proves that role by the test files the check names, byte for byte
at that commit. A program its owner wrote has none: a Python interpreter
running code given in the command (`-c`) or on standard input, or a script
at an absolute path outside the repository, with no file of the repository
named beside production source. Such a check would be a valid test of no
leaf, and every leaf it covers would have new tests designed. The
conversion records it as its owner's `contract` (the report lists them under
`checks_recorded_as_contracts`); a controller is told it is a command that
observes the running code, not a designed test. Left as they are: a check
that names test files of the repository (one changed since upstream is still
reported as such), any other command (`pytest`, a module, a shell, a build
tool or another language: it may run the repository's own tests), a role
its owner wrote other than `original`, a check of more than one capability
(a selection that leaves one out needs it adapted, and an adaptation names
an original) and a check that another one adapts.
Review the result: settings, registered names, file formats and messages are
not found by reading names, and are added to a capability's `interface` in
plain words. A capability that already declares `surface` or `interface` is
left as its owner wrote it. Python files that are pure data (the module is a
docstring and literals assigned to names, with no import, function, class or
call, and at least 90% of its tokens are literal data) are added to the new
manifest's `carry` list
beside the owner's own entries: an author may copy no file of the original, and
a table of data cannot be written in another way. The report's `carried` names each one
with its tokens and its share of literal data (2,000 files at most, with those an owner
asked to keep; `files_not_listed` counts the rest), the tokens of all of them and
their share of the original's measured tokens; these files are in every
candidate unchanged and count on neither side of the size comparison.
`--no-carry` adds none. They pass the checks every carried file passes (no
test file, an ordinary file, at most 10,000 in all; what the list has no room
for is counted under `truncated` and stays a candidate). Among the report's
`carry_candidates`, the entries of kind `data_table` are the data tables that were not carried, at least half
literal data, with each one's share under `carry_candidate_shares`: a table
below 90%, and one with code beside its data whatever its share (a package's
`__init__.py` that imports, a table with a lookup function, a `setup.py`).
Carry one (`--carry`, or the manifest's `carry` list) when its data is a
table users rely on, knowing that its code is then carried as it stands too:
no author sees it, and a draft at its path is refused.

The conversion also takes the owner's keep list, the entry option `carry=`
(`contract-propose --carry auto|PATH`, repeatable or separated by commas; MCP
`carry=["auto", "<path>"]`). Without it no code is kept by a list or a rule; pure data
tables are carried as before (`--no-carry`, MCP `carry=false`, turns that off). A path is a
file or a folder of the repository (every file below it that is no test; the report
names a file it left out as a test), and one that matches nothing is refused. `auto` is
a rule that keeps device kernel code and nothing else: a compiled extension whose
device source (`.cu`, `.cuh`, `.metal`, `.cl`, `.ocl`) is at least a quarter of its
tokens, as a whole, with its build files (the files its own recipe declares beside the
sources, and the build scripts written in Python in its directories: `setup.py`,
`build.py`, `conanfile.py`; never the repository's top-level build entry); the device
files alone of an extension below a quarter; Python files of which half or more of the
tokens are kernel code for a device, and the small `__init__.py` (under 50 tokens) of a
directory whose other source files are all kept; never a test file. An extension is what
one preparation recipe builds: the paths that recipe declares it builds from, together,
which the caller passes one list for each recipe (`--input PATH[,PATH...]` once for
each recipe; MCP `inputs`, where a flat list is one recipe's). They are read as the job
reads a recipe's inputs (`./csrc/` is `csrc`). Without them no extension is known and
only Python kernel files are kept; the report says so in `carry_notes`, sentences for
the host to pass on, which also name an input that is no path or names nothing and
what lies beside a kept capability and is not kept. The files go into the manifest's
`carry`, each with why under `carry_reasons` (`data_table`, `owner_choice`,
`kept_by_rule`), a capability that is then wholly kept is declared under
`carried_capabilities` (`owner_choice` for a path, `kept_by_rule` for the rule; tests
are still designed for both; a capability a host declared before, such as one carried with
`needed_by_scope` because the selected scope needs it, keeps its entry as it is), and the
report's `carried` gains `share_of_source` and
`by_reason`. With the list or without it, `carry_candidates` says what else could be
kept, each entry with the `paths` to type, its `files`, `tokens`, `kind`, `by_rule`,
`capabilities` and `hint`: `device_kernel` with `by_rule` true is what `auto` would
keep; `compiled`, `processor_kernel` and `hinted` are kept only by the owner's word
(the files of a `hinted` entry, given as paths beside `auto`, are kept as the rule's:
that is how a host confirms a kernel library no table knows). The data tables that
were not carried are in the same list as `data_table` entries, one file each.

The trade is deliberate. "Every function of the original is kept" becomes "the
behavior of the selected capabilities, through their external contract, is
kept": a caller that imported an internal name of the original is not served
by the result.

## Prepare the graph and choose scope

Prepare a reviewed manifest and check mapping as described in
[the structure index guide](structure-index.md). An agent-authored capability
manifest is used as it is, unbound, where no structure index can be built.

```bash
# Build the structure index of the original (nanolize gets the pinned tool and runs it itself).
# Exit status 1 with "status": "unavailable" says that no index could be built, and why; the
# run goes on without it, and the manifest is then planned as it is, without the bind.
nanolize code-index /path/to/original --state-root /path/to/private-state \
  --allow-execution --json

# Plan the first manifest once as a draft, and read "scope_check" in the answer before
# anything is converted: what the kept part of the core still asks of what it leaves out
# (the whole report is written into the state directory: "path" in "scope_check" names the file).
nanolize plan /path/to/original --capabilities /path/to/run/capabilities.json \
  --state-root /path/to/private-state --output /path/to/run/plan-draft.json --json

# Default: the author gets the graph and an external contract, not a detailed library
# (see "Give the author the graph and an external contract").
nanolize contract-propose /path/to/original \
  --manifest /path/to/run/capabilities.json \
  --output /path/to/run/graph-capabilities.json --json

# Bind the converted manifest to the index, once the conversion's test files are committed.
# The bound manifest is the one to plan and to review in the default flow.
nanolize bind-understanding /path/to/original \
  --manifest /path/to/run/graph-capabilities.json \
  --output /path/to/run/bound-capabilities.json \
  --state-root /path/to/private-state --json

# Only to keep the original's structure (every file, class and function): the detailed
# knowledge library instead. The commands below show this manifest; they take
# bound-capabilities.json of the default flow in its place.
nanolize knowledge-build /path/to/original \
  --capabilities /path/to/run/capabilities.json \
  --enrichment /path/to/run/enrichment.json \
  --output /path/to/run/enriched-capabilities.json --json

# Core selected; target half the full original source + configuration tokens. With
# --state-root the scope check of this plan reads the structure index beside the import table.
nanolize plan /path/to/original --capabilities /path/to/run/enriched-capabilities.json \
  --state-root /path/to/private-state \
  --retain 50 --output /path/to/run/plan.json \
  --html /path/to/run/rewrite.html --json

# Full scope except one optional feature; use an ID from the reviewed manifest.
nanolize plan /path/to/original --capabilities /path/to/run/enriched-capabilities.json \
  --scope all --exclude optional-reporting --retain 30 \
  --output /path/to/run/selected-plan.json \
  --html /path/to/run/selected-rewrite.html --json
```

The token target must be greater than zero and at most 100. `--lock` pins a
capability. Required nodes, necessary ancestors and dependencies cannot be
excluded. Removing an optional module also accounts for affected descendants and
dependent optional modules; inspect the displayed resulting scope before Submit.

The viewer has no workflow-mode selector. Capability controls choose scope and
the implementation target is managed automatically (50% by default). Selected nodes remain
highlighted at every target percentage; excluded nodes are gray. Original source
and configuration token counts are evidence, while actual rewritten size is unknown until measured.
Static pages export the selection for replanning:

```bash
nanolize plan /path/to/original --capabilities /path/to/run/enriched-capabilities.json \
  --selection /path/to/run/selection.json \
  --output /path/to/run/reviewed-plan.json --json
```

New selections use schema 3 with exactly `schema_version`, `manifest_sha256`,
`retain_percent`, `locked` and `excluded`. There is no `mode` field or executable
command. The backend recomputes dependency closure and binds the target to the
original inventory. Old schema-1/2 submissions must be reviewed again rather
than silently changing meaning. Existing frozen plans and verification records
keep their historical interpretation. The operation-contract digest is separate
from selection data; a stale page must be refreshed before it can start a job.

## Submit and run

Start the owner-configured review service from a clean, committed original
checkout. Keep execution state outside that repository:

```bash
nanolize review /path/to/original --capabilities /path/to/run/enriched-capabilities.json \
  --retain 50 --base-ref HEAD --state-root /path/to/private-state \
  --installation-checks /path/to/install-checks.json \
  --installation-python /path/to/python --allow-execution --json
```

The service serves its page on this machine only (`127.0.0.1`). The receipt's
`url` is the link to open: it carries the page's key, and the page, its Submit
and its chat are served only for who opened that link, since every process on
the machine reaches a loopback port. `--public` (MCP `public=True`) publishes a
live HTTPS page with Submit and no ChatGPT sign-in instead. Its installed
`cloudflared` transport has no fixed TTL, but requires the service, tunnel and
host to stay online; it is not a permanent address. Configure a public origin
for stable hosting. One new execution is accepted per public review by default;
exact repeats reuse its existing job. Visitors cannot change the
owner-configured repository, runner or checks. Missing public transport reports
a startup error, not an export page.

The command names no time limit: a live job's budget and the limit of one runner
call default by the original's size (4 to 48 hours and 1 to 4; the tiers are
given with the repair loop below), and the review page states them before
Submit. `--job-timeout` and `--runner-timeout` set an owner's own, in seconds.

`--retain` optionally overrides the initial advisory target (default 50%). Choose the feature scope on the page, then click **Submit & start**. The page has no size input or slider. Functional repairs may exceed the target; a measured target miss alone does not trigger another rewrite or block delivery. There is no additional trip
back to chat. The submitted scope and target are immutable for that job; later
page changes do not change a running contract. Execution requires the owner's
existing authorization for the runner and explicit verification commands.

A run that nobody attends submits without the page: `nanolize review-submit
REVIEW_ID --state-root /path/to/private-state --submit-code CODE
--allow-execution --json` (MCP `submit_execution_review` with `submit_code`).
CODE is the review's submit code. Every review makes one when it starts and
keeps only a salted digest of it; `nanolize review` prints it on stderr when
that is a terminal, and the receipt carries it (`submit_code`) only for a
review started with `--unattended` (MCP `unattended=True`), whose record then
says `unattended`. A wrong code starts nothing, and after five wrong codes the
review takes no submission without its page. So a tool call, a local process
or a sandboxed session that was not given the code starts no job; an agent
that runs commands as the owner can still do what the owner can. The command
sends the choice to the running review service,
which takes it the way the page's Submit goes: the same checks, the public
review's one execution, and the job of a selection it already has instead of
a second one, whether the page's Submit or this command started that job (the
page's Submit likewise returns a job this command started). Without further options it submits the review's own selection,
as the page shows it. `--scope core|all` starts from that preset instead;
`--lock` and `--exclude` keep or remove single capabilities on top of the
selection it starts from and never replace it (`--exclude X` on a review of
the core is that core without X, not everything but X); `--retain` sets the
size target. A refusal is reported with its reason
and starts nothing. Use it only where the owner asked for a run without a
person: a submission starts the job and its spending.

On the owner's local page the tree has a chat beside it (`review_chat.py`): a
read-only agent answers questions about the repository, may change the
selection on the page, which applies it under its own rules, and may point the
graph at the capability it is talking about. It starts nothing; the manual's
"Ask the agent" paragraph says who answers and what is kept.

The default runner starts a new coding-agent invocation. Runner aliases point
only inside its authoring workspace: `{worktree}` is the authoring root,
`{job_dir}` is its `.nanolize-rewrite` control directory, and contract/baseline aliases
refer to the sanitized contract. Preparation and verification belong to the
verifier role. A custom runner must not read the original by another route.
An author's process finds the time at which it will be stopped in its environment
(`NANOLIZE_RUNNER_DEADLINE`, an epoch time): a runner that wraps a session of its own
can end it a little earlier and still report its usage, which a stopped process cannot.

Every author's prompt, whatever the runner, names the command that counts the
author's tokens: `PYTHON -P -m nanolize count-tokens .`, run in the workspace,
where `PYTHON` is the path of the interpreter the job itself runs in (an
author's session need not have a `nanolize` program on its `PATH`, nor a
tokenizer in its own environment). The command counts the workspace as the
job's size measurement counts what a candidate adds or changes, reads files
only and needs no network: the tokenizer's vocabulary ships with nanolize. So
no author has to install a tokenizer. The size target of the contract is the
whole candidate's, and a candidate also holds the verifier's own files, of
which the measurement counts those that are source or configuration (an
unchanged `.gitignore`, a settings file a check reads, a `pyproject.toml`
whose pytest settings cannot be separated, the pytest sections restored into
a shared file). The seal counts them once (`verifier_tokens` in the job's
record of the verifier's files) and names the number in the workspace's
`verifier-files.json` (`size`), and the command prints, beside the count,
the target that is left for the workspace: an author compares its count
with that number. Reports, the feedback's `source_budget` and `actual_size`,
the controller and every gate keep the whole candidate's target. A runner that confines its session has
to let it read and run that interpreter and the nanolize package; where it
cannot, the author goes by the size the job reports after each candidate
(`actual_size` in its feedback).

### What a Codex session may read

`codex exec --sandbox workspace-write` limits where a session's commands write
and nothing they read, and an author's workspace lies in its job's directory:
beside the baseline with every expected output, the worktrees with the
original's source and tests and the plan. So nanolize does
not run such a command as it is given. Every `codex exec` it starts in the
`workspace-write` or the `read-only` sandbox mode runs under a Codex permission
profile made for the call: the built-in profile of that mode (`:workspace` or
`:read-only`), with the paths below denied and the session's own workspace
opened again. That holds for the default author and an owner's own Codex
author, the controller, the test designers
and the review page's chat. Denied are:

- the job state: the directory that holds the job's directory, with every job
  beside it; for a job of a review, the controller's whole state and, beside it,
  the `reviews` and `runs` directories, whose records hold the tokens of their
  control channels, the `code-index` directory, whose structure indexes hold
  the names, signatures and docstrings of the whole original, its tests included,
  and the `scope-checks` directory, whose reports name the original's files,
  lines and names.
  A fork (`nanolize job-fork`) is a job here: it is denied the state it lies
  in and the state of the job it was forked from, whose worktrees hold the
  original's tests;
- the original repository, except for the review page's chat, which answers
  questions about it;
- where the coding agents of the account keep what their sessions said and
  read: of Codex's own directory its saved and archived sessions, its history
  and thread history, its databases (which hold what the tools of every
  session printed and where every session worked), its logs and its settings,
  and Claude Code's directory;
- where the account keeps its logins, its keys and what its shells remember,
  as far as they exist (the list every sandbox of nanolize's keeps back,
  `OWNERS` in `nanolize/confinement.py`), where the machine's services listen
  (the scheduler's, for one), the Claude adapters' own directory, the
  directories in which a build of a structure index copies the original, and
  Codex's own login file. What Codex keeps for a session's commands themselves (the
  snapshot of the shell they start in) stays readable.

The command the owner gave stays what the job records and what the argv guard
checks (a runner's arguments may not name those paths); the options that name
the sandbox mode are replaced when the command is started. Only those two modes
are replaced. A command with `--sandbox danger-full-access`, with
`--dangerously-bypass-approvals-and-sandbox`, with a permission profile of the
owner's own (`default_permissions`, `permissions.*`) or with no sandbox option
at all keeps the confinement its owner chose, and nanolize adds none.

Three things follow from how Codex applies a profile (measured on codex-cli
0.166.0):

- A session that may write gets a `TMPDIR` of its own, made for the call beside
  its workspace (an author) or in the call's record (a role) and removed when
  the call ends. Codex lets a session write its `TMPDIR`, and that counts before
  a denied directory above it: with the owner's `TMPDIR` above a job's
  directory, the whole job was readable and writable again.
- Below a denied directory Codex opens a directory again only for writing. So
  the workspace of a read-only session (a controller, the chat) is the one
  place such a session can write. The harness compares a controller's workspace
  before and after its call, as before.
- For the same reason nothing else below a denied directory can be opened for
  reading only. One case is provided for: the test designers
  run the project's tests, so where the interpreter of a check
  lies in an environment inside the original repository (an owner's `.venv` in
  the checkout), that environment stays readable for them and what lies beside
  it in the repository is denied entry by entry. An environment holds whatever
  was installed in it, the target too when it was installed there; the author
  and the controller never get this. An environment inside the job state is not
  provided for: keep it outside, as `prepare_test_environment` and the run
  skill do.

A job proves the boundary before any work depends on it. As the first step of
every launch of a worker, a resume's as the first one's (a session gets the
environment of the worker that starts it, and what it is denied is read from
that environment), it runs
one command in the sandbox its sessions get (`codex sandbox` with the profile's
options; no model is called): the command must not read a file of the job's
directory, must not write beside its workspace and must be able to read and
write the workspace; and Codex's own help must name the option every session
is started with. A job whose Codex fails that is paused like a job whose
runner failed its trial (pause reason `runner_trial_failed`; the event says
what the proof found, and what Codex printed is in the job's private
`codex-boundary.json`). Nothing was run in that launch and no model was called:
update Codex, or resume the job from the environment its sessions ran in before,
or cancel the job and start one whose runners confine their own sessions.
Codex starts each command of a session by running its own program again inside
the sandbox, so a session whose program lies in a path the profile denies runs
no command at all (and still ends well). That is the case when the worker's
`CODEX_HOME` names another directory than the account's and Codex is installed
in the account's Codex directory, which is then closed whole. Nothing is opened
or copied for the program: the proof says why no command ran (reason
`program_closed`; the program's place is also read from the sandbox's own line,
since a `codex` on `PATH` may be a wrapper of the binary that is run again), and
the pause names the kind of place that closes it, without a path, each with
what mends it: the account's Codex directory because `CODEX_HOME` names another
one (start nanolize without it, or install Codex outside that directory); the
job's own state or the original repository (take that directory off `PATH`); a
shared temporary directory; another directory of the account that no session
reads. A call by hand that starts a runner (`job-call` of such a tool,
`job-step`) makes the same proof first, for the caller's environment: in a
record of its own (`codex-boundary.by-hand.json`), with no event, and not for a
request the job has answered already. A proof that fails refuses the call with
the same words.

Every `codex exec` that nanolize starts, in whatever sandbox mode, also takes
nothing its workspace says about agents, because a workspace is a copy of the
repository or of a candidate, and a candidate is written by the party a judge's
session judges: no `AGENTS.md` (`project_doc_max_bytes=0`), no list of skills
(`skills.include_instructions=false`), no execpolicy rules (`--ignore-rules`),
and the workspace an untrusted project, so that a `.codex/config.toml` in it
(MCP servers, hooks, features) is not loaded. Without the last, `codex exec`
records every directory it is started in as trusted, and a later session there
started the MCP server command the workspace named, outside the sandbox.

The built-in command for the roles beside the author (the
test designers and their reviewers, the controller, the review page's chat of
a job whose runner is Codex) starts Codex with `--ignore-user-config`, so that no instruction, MCP server or
hook of the owner's own configuration reaches these sessions. Two settings of
that configuration are kept all the same, because an owner expects every Codex
session of theirs to have them: where the job names no model, and where it
names no reasoning level, nanolize reads `model` and `model_reasoning_effort`
from `$CODEX_HOME/config.toml` (else `~/.codex/config.toml`; what the profile
that file selects sets comes first) and passes them on the command line. A
model the job's own runner pins stays. An owner's own `runner_argv` is given
neither. Before, these sessions ran on
Codex's stock model and level while the author ran on the owner's.

The two values are read only in a process an owner started through nanolize's
commands: the command line and the MCP server mark their environment with
`NANOLIZE_CODEX_DEFAULTS=account` when they start, and a job's worker inherits
the mark. Code that calls nanolize as a library carries no mark and takes no
model and no level from the account for these sessions,
so it builds the same commands and freezes the
same settings on every machine (the test suite relies on this). An owner who
wants Codex's own stock model and level for these sessions sets
`NANOLIZE_CODEX_DEFAULTS=off` before starting nanolize; a value that is already
set stays.

A runner of nanolize's own (the Claude Code adapters) is told what the harness
names as private in the environment of its process (the job state and the
original repository as above), in two variables that every writer sets
together: `NANOLIZE_PRIVATE_PATHS_JSON` holds the paths as one JSON array, in
which a path arrives whole whatever characters it holds, and
`NANOLIZE_PRIVATE_PATHS` holds the same paths separated like `PATH`, as every
earlier nanolize wrote them. A reader takes the array where it is set and the
earlier variable only without it. So an adapter that another installation's
interpreter runs (the interpreter a study's or a job's saved runner command
names, after an upgrade into a new environment) still reads the list it has
always read and hides what it has always hidden, with two exceptions. A path
with the separator in it was never hidden by such an adapter and is not now;
only an adapter of this version hides it. And a path that is no text (bytes
that are not UTF-8) cannot stand in the earlier variable for a role's or a
controller's call, which keeps what it hands over as text: where an earlier
nanolize ended such a call before it began, the session now starts under the
earlier adapter with that path not hidden. Such an earlier adapter also takes
only the variable it knows out of its session's environment and passes the
other on: a session under it can see the names of the private paths in its
environment (`NANOLIZE_PRIVATE_PATHS_JSON`), not what lies at them, except at
a path of those two kinds, whose place it is thereby told. The adapter hides
the paths from its sessions without being told in a settings file. No other
runner's process is told: a job keeps the place of the original out of
everything it hands an author, and a session that nothing confines would read
it there.

What this does not do:

- It is a deny list. A copy of the original somewhere else on the machine (in
  another checkout, installed in some environment, in a package cache) is
  readable, and so are the owner's other files: a login or a key that the
  list above does not name among them. A Codex session's commands have no
  network to send them over, unless the owner's Codex configuration gives its
  sandbox one.
- The paths it denies are named in the command line Codex is started with,
  which a session's commands can read (`/proc`): a session learns where the
  job's state and the original lie, and reads nothing there.
- A sandbox mode is read only where it stands before the prompt
  (`--sandbox <mode>`, `-s`, `--full-auto`, `-c sandbox_mode=...`). A command
  that names one after it, or takes the sandbox away or names a permission
  profile there, is refused when the job is configured: Codex would run it
  that way, with a boundary that is not the session's or with none.
- A program that lies inside a denied path cannot be run by a session. Keep
  the interpreters and tools a session needs outside the original repository
  and the job state.
- It relies on Codex's permission profiles, which Codex documents as a beta
  feature. The proof at a job's start is what tells whether the Codex on a
  machine applies them.
- It is made for POSIX machines only, and only for `codex exec`. Any other
  runner an owner names gets no sandbox from nanolize.
- The review page's chat, a runner trial without a job and the standalone
  repair start their Codex sessions the same way and make no proof first.

### Claude Code adapters (Claude Code only)

nanolize ships three runner commands that run headless Claude Code (`claude -p`),
one for each place a job calls a model. They are for Claude Code only, and
nanolize never chooses one by itself: name them where a runner is named.
`python` is the interpreter nanolize is installed in.

| Calls | Named in | Command |
| --- | --- | --- |
| The author | `--runner` | `["python", "-P", "-m", "nanolize.runners.claude_author", "--settings", "/path/to/claude-settings.json"]` |
| The controller, and the review page's chat | `runner_argv` of `--controller-policy` | `["python", "-P", "-m", "nanolize.runners.claude_controller", "--settings", "/path/to/claude-settings.json", "{result_path}", "{schema_path}"]` |
| Test designers and their reviewers | `runner_argv` of `--check-validation` | `["python", "-P", "-m", "nanolize.runners.claude_role", "--settings", "/path/to/claude-settings.json", "{result_path}", "{schema_path}"]` |

`-P` is required: a runner starts in the session's workspace, and without it
Python would import modules from that directory, where a session writes,
before the adapter's first line runs. So a runner command that starts one of
these adapters without `-P` (or `-I`) is refused where it is given (the review,
the controller policy, the leaf test policy), and an
adapter started without it by hand refuses to run. The role adapter is also the
runner to give the standalone task-effort tool for its examiner, solver and judge
(`--runner-argv` of `nanolize task-effort-measure`, see
[task effort](task-effort.md)). It names no model on its command line (its `-m`
is Python's), so name the model to the tool as well (`--model`): the one the
settings file gives the sessions (`claude-fable-5-2` unless it names another).

Everything of one host or one run is in the settings file, which every call
reads anew; the commands name nothing else. It is a file and not arguments
because an author command that names the original checkout, the job state or a
directory above them is refused, and those are the directories to hide. One
JSON object serves the three adapters; an unknown key is refused by name, and a
path is absolute or starts with `~/`:

```json
{
  "model": "claude-fable-5-2",
  "effort": "high",
  "sandbox": "bwrap",
  "hide": ["/path/to/original", "/path/to/working-root", "~/.cache/pip"],
  "expose": ["/path/to/test-environment"],
  "record_dir": "/path/to/working-root/model-calls",
  "author": {
    "timeout": 14400, "attempts": 3, "retry_pause": 180,
    "tools": "Bash,Read,Edit,Write",
    "prompt_prefix": ["/path/to/working-root/prompt-author.txt"],
    "base_python": "/path/to/python",
    "dependencies": "/path/to/working-root/dependency-links",
    "forbidden_in_dependencies": ["<the target's package name>"]
  },
  "controller": {"timeout": 900, "tools": "Bash,Read", "prompt_prefix": []},
  "role": {"tools": "Bash,Read,Write", "path": ["/path/to/test-environment/bin"]}
}
```

Every key is optional. Without `model` the sessions run `claude-fable-5-2`,
and without `effort` they reason at `high`: the adapters pass the two to the
command line as `--model` and `--effort`. `effort` is one of `low`, `medium`,
`high`, `xhigh` and `max`; any other value is refused, because the command
line only warns about it and runs its own default. Written as `null`, either
key is not passed and the command line's own default applies. Each adapter's
block may hold an `effort` of its own, which applies in place of the file's;
test designers and their reviewers all run
through the role adapter and share its block. A call's record names the model
and the effort that were asked for and the model the session reported.
`prompt_prefix` lists files whose text opens the prompt (nanolize ships none).
`record_dir` receives one directory for each call with its prompt, events and
result; without it a role call's record goes beside the harness's own (in
`claude-session`) and author and controller calls keep none of their own.
A call's `result.json` states the same fields whichever adapter wrote it:
`cost_usd` is the call's total as Claude Code reported it (the sum over the
call's sessions; `null` when no session reported a cost), `cost_complete` says
whether every session reported one (a session stopped at its limit has no
result and so no cost: the total is then a lower bound), and `turns`, `model`
and `usage` stand beside them. The usage of a session that was stopped is
what its messages reported until then and, for the output, the thinking its
stream had estimated (`estimated_thinking_tokens` says how much of the count
that is): a lower bound too, which is what the job's token budget counts. An author or a controller call may take several
sessions and lists each under `sessions`, with its own `cost_usd`. nanolize's
own reports count tokens and use no cost.
`path` lists directories that go first on a session's `PATH`; the file may
hold one for all three adapters and each block one of its own, which comes
before the file's (for the author, after its `.venv/bin`). Give the role
adapter the `bin` directory of the test environment: test
designers run the project's tests, and a bare `python -m
pytest` must find the interpreter the checks use, not the machine's. Each
entry is an existing directory that a sandboxed session finds, so one under a
hidden path has to lie under an exposed one; any other is refused by name.
`tools` holds names out of `Bash`, `Read`, `Edit`, `Write`, `Glob`, `Grep`,
`NotebookEdit` and `TodoWrite`; any other value is refused, so that a session
cannot delegate to another agent (`Task`, `Agent`, or `default`, which is the
command line's whole tool set). What is not a setting: a session is headless,
saves no conversation, takes a strict MCP configuration and no slash commands,
and loads no settings, instructions or hooks at all: not the account's, and
not those its working directory holds (`.claude/`, `CLAUDE.md`, `AGENTS.md`).
A working directory is often a copy of code that the party being judged
wrote, and a hook there would run in place of the command a judge asked for
while the session's events still name that command. The adapters say it to
the command line twice, with an empty list of setting sources and with
`CLAUDE_CODE_SAFE_MODE=1` in the session's environment.

**The sandbox.** Every session of the three adapters runs inside bubblewrap
(`bwrap`) unless the file says `"sandbox": "none"`; the `author`, `controller`
and `role` blocks may each hold a `sandbox` of their own, which overrides the
file's for that adapter. The mounts, in the order in which a later one covers
an earlier one: the machine read-only, the account's home directory with it,
with a fresh `/dev`, an empty `/tmp` and an empty directory in place of every
other temporary one (`/var/tmp`, the account's `TMPDIR`), and no shared
memory of the account's; an empty read-only directory over everything hidden;
a home directory of the session's own, in which Claude Code keeps what it
writes for the session and which goes with the call (it lies on disk, in the
adapters' own directory, so what a session's programs keep there does not
count against the job's memory); each `expose` entry read-only, and one that
lies in the account's home directory also at the same place in the session's
(`"expose": ["~/.gitconfig", "~/.pyenv"]` gives a session the account's Git
identity and its interpreter manager where their programs look for them; an
entry or a workspace that is or holds a temporary directory is refused, since
it would show the real one again);
and last the session's workspace,
writable for an author and a role and read-only for a controller. Nothing of
the account's is mounted for writing. So an
exposed path may lie under a hidden one (a test environment inside a hidden
working root), and a workspace under either. A role session writes its answer
in a directory the adapter makes for the call.

Hidden is every `hide` entry that exists, `record_dir`, the harness's own
record of the call, the adapters' own directory in the temporary directory (a
role's answer, records that are not kept; a hidden file cannot be read), what
the job itself names as private, and what every sandbox keeps back whatever
the file lists:

- The job's state root and the original checkout. A job hands them to each
  runner it starts (the two variables above, in the runner's environment), so
  they are hidden even where the settings file, which an agent often writes,
  forgets them. An adapter that cannot hide what it was told starts no
  session and says why. Three cases: only the earlier variable arrived and
  its list is broken (a path that holds the separator, so that the path that
  was meant is not on it), which a job's worker from before an upgrade
  writes ("... Stop the job and resume it under the upgraded nanolize, which
  names every path whole"); the array is no JSON array of absolute paths,
  which only a hand writes; or a path to hide cannot be looked at. A path
  that lies inside another hidden path is covered by that one's mount and is
  not looked at.
- Claude Code's own directory (`~/.claude`, or `CLAUDE_CONFIG_DIR`) with the
  account's settings, instructions and saved sessions, and `~/.claude.json`.
  Of the login in it a session gets a copy (see "The login" below). A command
  line installed inside that directory is exposed by itself.
- Where an account keeps logins and keys: `~/.ssh`, `~/.gnupg`, `~/.aws`,
  `~/.azure`, `~/.oci`, `~/.kube`, `~/.docker`, `~/.netrc`,
  `~/.git-credentials`, `~/.npmrc`, `~/.pypirc`, `~/.config/gh`,
  `~/.config/gcloud` and the like (`OWNERS` in `nanolize/confinement.py` is
  the list: also browsers' profiles, Jupyter's runtime directory, database
  and cloud clients' files), the histories of shells and interpreters, and
  other agents' directories (`~/.codex` or `CODEX_HOME`, `~/.gemini`,
  `~/.cursor` and the like). The list names what is common; what an account
  keeps elsewhere, its owner adds to `hide`.
- Where services listen through which a program can be started outside the
  sandbox: the account's own (`/run/user/<uid>`, `XDG_RUNTIME_DIR`) and the
  machine's under `/run` (the scheduler and the key service it trusts,
  terminal multiplexers, container engines, the message bus). A job submitted
  to a scheduler from inside would run on a node as the account, outside
  every sandbox.

An `expose` entry that names one of these exactly gives it back (a session
that reaches its model through a cloud login needs that login); an entry that
merely holds one is refused. Add to `hide` what else under the home directory
holds copies of the target (package caches), and expose what a session needs
from `/tmp` or from a hidden directory, such as the environment of the test
command's interpreter and the environment nanolize itself runs in, when it
lies there (a tool environment inside the working root): an author counts its
tokens with that interpreter.

A session's environment is the adapter's with three changes: `HOME` and
`CLAUDE_CONFIG_DIR` name the session's own home directory; the variables that
name places its sandbox does not hold are left out (`XDG_*`, `TMPDIR`,
`SSH_AUTH_SOCK`, `DBUS_SESSION_BUS_ADDRESS`, `CODEX_HOME`), so a session's
temporary files go to its own `/tmp`; and neither variable of the private
paths is passed on. A session's home directory starts empty: a program that finds its
own files through the home directory (an interpreter manager, Git's
identity) finds them only where the owner exposes them, as above.

**The login.** Claude Code keeps a subscription login in
`.credentials.json`: an access token that the service takes for some hours,
and a second token with which the command line gets the next pair. A
sandboxed session gets a copy that holds the access token alone
(`nanolize/runners/_claude_login.py`). The adapter keeps the copy like the
account's file for as long as the session runs, and when the access token is
about to end it has the account's own command line renew the login, outside
the sandbox and the way that command line does it for itself: it is started
once with no setting source and no tool and asked one word of the smallest
model, and renews a login that is due before it sends anything. So code a
session runs reads at most a token that ends within hours, and nothing a
session does can leave the account logged out; a renewal costs one small
request. The adapter writes the copy only through the real directory in the
session's home, never through a link a session put there, and removes the
home with whatever a session left in it. An account that pays by API key has it in the environment, which a
session gets; where a Console login left the key in `.claude.json`, the
adapter puts it into the session's environment as `ANTHROPIC_API_KEY`. A
login that lives elsewhere (a cloud provider's) reaches a session only where
the owner exposes it.

**Processes.** Where the machine lets bubblewrap make one, a session runs in
a process namespace with a `/proc` of its own, and the adapter finds out by
trying, at every call. `own`: it could; a session sees and signals only what
it started, and everything it started ends with it. `shared`: it could not; a
session sees the account's processes with their command lines and can signal
them, as without a sandbox. That is the case inside most containers, where
parts of `/proc` are covered and a new one cannot be mounted. A namespace
under the machine's own `/proc` would keep the signals in, and is not used: a
process then finds another process, or none, under its own number in `/proc`,
and what reads its own entry there fails (psutil does), so tests a session
runs would fail for the sandbox alone. A call's record says which of the two
it was (`processes` in `metadata.json`).

Settings whose mounts would not do what they say are refused: an exposed path
or a workspace that holds a hidden path (its mount would show it again; an
exposed path may not be one the file hides either); a hidden path that holds
the `claude` command (no session could start); and an exposed path that goes
through a symbolic link lying where a session will not find it (under `/tmp`
or a hidden directory: name what the link points to). Hiding the home
directory whole is allowed: a session needs nothing of it. The author
adapter also refuses when a session would not find the interpreter the adapter
runs in (the program at its path and what that links to, the environment's
`pyvenv.cfg`, the standard library): the author's prompt names that
interpreter for counting its tokens, and the count could not run. The refusal
names the directory to add to `expose`. The adapter does not expose it by
itself, because an environment holds whatever was installed in it and only its
owner knows whether a session may read all of that. Expose the environment
whole, or, where it also holds the target, the parts the count needs: its
`bin`, its `pyvenv.cfg` and, of its packages, `nanolize`, `tiktoken` with its
`.dist-info` directory, `tiktoken_ext` and `regex`. Without
`bwrap` on `PATH` an adapter refuses to start (an error event and exit status
2) unless its sandbox setting is `"none"`; that choice is in every call's
record and on the runner's stderr.

#### What the sandbox does not do

- **The rest of the machine is readable.** The home directory is mounted
  read-only, not empty: what is neither hidden by the file nor kept back by
  every sandbox can be read, a copy of the target that some environment has
  installed among it. Nothing of it can be written, so a session cannot leave
  a program on `PATH`, change a shell startup file or Claude Code's settings,
  or write into the environment nanolize runs in.
- **A session reads its access token.** Claude Code needs it for every
  request, so a command of the session can read the copy the session has: a
  token the service takes for some hours, and nothing that renews it. Nothing
  of the account's is writable.
- **The network is open.** A session reaches its model through it, so what a
  session can read it can send, the token above included, and it can reach
  what listens on the machine's loopback address (nanolize's own pages ask
  for a key of their own; see the manual). Each adapter tells its session not
  to use the network (to fetch, download and install nothing); nothing stops
  a session that does. An author needs none to count its tokens: its prompt
  names the command (`python -P -m nanolize count-tokens .` with the job's
  interpreter by its path), and the tokenizer's vocabulary ships with
  nanolize.
- **Other calls' records are hidden only by the job or by `hide`.** An
  adapter covers the record of its own call and `record_dir`, and a job names
  its state root and the original checkout. An adapter started by hand, with
  no job behind it, hides what `hide` lists and nothing more of them.
- **No devices beyond the basic ones and the accelerators.** `/dev` is a fresh
  one. A role's session (a test designer, a reviewer) also gets the machine's
  accelerators there, the device nodes a check's sandbox has (`/dev/nvidia*`,
  `/dev/dri`, `/dev/kfd`), so a designer that runs a draft with the checks'
  command sees the GPU the file's trial sees; an author's and a controller's
  session get none. Where the job's worker runs on a machine without a GPU
  and its checks on a compute node, no session has one, and a designer is
  told whether a GPU can be had where its files run (`test_environment.gpu`).
- **The command line itself is trusted.** A session's events reach the adapter
  through a socket, which no shell command of the session can open by its path,
  and the adapter runs nothing a session wrote and follows no link it left
  (the programs it starts are found before the session's `PATH` exists). What
  the `claude` process itself prints is taken as said. Where the machine lets
  one process of an account trace another (`kernel.yama.ptrace_scope=0`), a
  command of the session can take the command line's output socket from it
  and write events of its own.
- **Sockets that have no path are reachable.** The directories of the
  account's and the machine's service sockets are hidden, and so are the
  temporary directories; a service that listens on an abstract socket or on
  the loopback address is not, because the network is the machine's.
- **Without a process namespace a session reaches the account's processes.**
  Where a call's record says `shared`, a session reads their command lines and
  can signal them, the job's worker among them. A program that keeps starting
  new processes can also get away there: the keeper ends what it finds,
  several times over; a command that starts a new process every few
  milliseconds is faster. The call does not wait for it, and what it prints
  afterwards is not read.
- With `"sandbox": "none"` none of the above is held back: the session runs as
  the account, in its home directory.

What a session started is ended with its call: a keeper process between the
adapter and the session adopts every process the session leaves behind (a
shell command in the background, one that ignores a signal) and ends them when
the session ends, at the call's deadline, and when the adapter itself is
killed. This needs Linux; elsewhere a process that the session's own processes
have already let go of is not found, and nothing is ended when the adapter is
killed.

**The author's environment.** With `base_python` the adapter makes `.venv` in
the authoring workspace (without pip) and puts it first on the session's
`PATH` (never on its own). `dependencies` is a directory of links to installed
packages: the environment imports from it, and the directory and exactly the
targets of its links are mounted read-only (nobody lists them under `expose`).
A dependency directory that holds a name of `forbidden_in_dependencies`,
`sitecustomize.py` or `usercustomize.py` is refused. The workspace is the
session's to write, so the adapter runs no program of it and follows no link
in it: it asks `base_python` what it needs to know, and a `.venv` that is a
link, or has one on the way to its `site-packages`, is refused (remove it; the
next call makes it again). A session that fails is tried again in the same
workspace, `attempts` times in all, `retry_pause` seconds apart.

**Time limits** need no setting. The controller and role adapters read the
call's limit from the request the harness writes beside the result path and
stop their session 45 seconds before it; the author adapter stops its session
300 seconds before the time nanolize gives it in `NANOLIZE_RUNNER_DEADLINE`.
A short limit is not used up by that reserve: it is never more than a fifth of
the limit, so a call given five minutes (a trial of the runner) runs for four.
`timeout` in the `author` or `controller` block can only shorten that (the
harness stops an adapter at its own limit whatever the file says). A call that was stopped still writes its record and
reports what it used; an author call stopped this way ends with exit status
124, as one that nanolize stops.

**What the harness reads.** The author adapter prints each session's result the
way Claude Code reports one (the tokens it used, which the job counts; its
error text when it failed, by which the job tells a runner that could not run,
such as a usage limit or a refused login, from rejected work) and one
`nanolize.usage` aggregate. The controller adapter takes the session's final
message as the answer when it is one JSON object with every key the schema
requires, each of the JSON type the schema gives it, and asks once more when it
is not. The role adapter prints one `nanolize.command` event for every shell
command the session ran, with its exit status as the session's own event
stream shows it; a command started in the background is not one (it answers
before it has run). For every call of another tool whose result came back it
prints one `nanolize.tool` event with the tool's name and whether the call
succeeded, and nothing the tool was given or answered: no reader counts it as
a command, and a task-effort study reads from it that a session which worked
with file tools could work. An aggregate is printed only when every session's count is
whole. When a session was stopped, what is known is reported as single counts
(for the stopped session, what its messages said until then; for an author, a
result line marked `partial`), and the call's own record says that its usage
is not complete; the harness records such a call's usage as partial.

A runner other than the built-in Codex command is tried before any work depends
on it. `nanolize runner-trial` (MCP `try_runners`) takes the runner settings of
`review` (`--runner`, `--strategy`, `--controller-policy`, `--check-validation`)
and needs no repository. It calls the
author's runner, the controller's and the test designers'
once each, the way a job calls them, with a fixed short prompt
in a temporary empty workspace, and checks three things: the session starts and
ends with success, the answer comes back in the required form, and usage is
reported. It prints one record for each runner (with the last lines a failing
runner printed) and exits 0 only when every tried runner passed;
`--allow-execution` is required, because the calls are real. A job started by
`review` makes the same trial as its first step, before anything is prepared,
and each result is an event of the job. A runner that does not pass does not
fail the job: the job is paused (`waits_for: runner_trial_failed`), the pause's
event says which runner failed and how, and the job's private
`runner-trial.json` holds what the runner printed last. Repair the runner or
its settings, then `nanolize job-resume`: the trial is made again and the job
goes on once every runner passes. A runner that only reports no usage fails the
trial as well; it ran jobs before, with its usage recorded as unavailable, and a
job started without the trial runs it that way again (the pause's event says
so). `--no-runner-trial` (MCP
`runner_trial=false`) skips the job's trial, and the Python API
(`ExecutionController`, `execution_server.start_execution_review`) makes none
unless `runner_trial=True`. The built-in Codex command is never tried.

By default `max_attempts=None` (omit `--max-attempts`) means that completed
original-versus-candidate failures keep triggering repair until they pass or, in
a live job, its limit on behavior repairs is reached (`--max-behavior-repairs`,
6 by default; see the owner settings below). Each
repair reruns the whole retained comparison set against the same frozen original,
so a fix cannot silently break a previously passing capability. Failure feedback
identifies the affected capabilities and checks, the error with the frame of the
author's own code, and what the failed assertions compared; test bodies, test
names and expected-output dumps remain verifier-only. Of the original a repair
reads what every author call is lent: the source of the capabilities it works on
([What a repair is told](#what-a-repair-is-told)).
Standalone CLI/MCP verification and report generation also enable this loop by
default. They repair in an isolated candidate branch, preserving the caller's
checkout, original baseline and earlier evidence. Missing frozen or semantic
context blocks repair explicitly rather than weakening the contract. Use
`--no-repair` / `auto_repair=False` only when evidence-only verification or
historical rendering is intended. Baseline capture itself remains capture-only.
See [standalone repair](reliable-workflows.md#standalone-verification-and-report-repair).

Missing resources/configuration, skipped checks, timeouts and other inconclusive
observations do not become code-repair targets or passes. Repair feedback and the
repair summary classify them as unverified without changing the original verifier
or job statuses; a timeout can still leave verification `regressed` and the job
`failed`. If a run has both executed failures and gaps, repair the failures
without discarding the gaps. When only gaps remain, the loop stops; ordinary
delivery and publication gates still apply.

### What a repair is told

The first implementation is written from the contract, the knowledge and the
original files its call is lent, and gets no feedback. After a comparison, a
failed check tells the author its number, which capabilities it belongs to and
the type of each error with the frame of the author's own code that raised it.
It names no knowledge record: the author finds the behavior in the records of
those capabilities and in the original files it is lent. An error a
fixture raised before a test or after it is told the same way, with
`phase: setup` or `phase: teardown`; it is read from the check's case report
only, so a check without one does not tell it. Where a test failed and its
teardown then raised, the error told is the one the test itself showed.
The text of a message is
withheld, and with it every path. What is read from a message is this alone,
each held to the comparison's own evidence or to a closed table. Where a check could
not open a file (`FileNotFoundError`, `NotADirectoryError`,
`IsADirectoryError` raised outside the author's code), the error names it
under `missing_file`, as a path from the top of the repository, when the
original has a data or configuration file there that the candidate lacks or
changed (no test, no Python source, nothing in a build directory, in Git's
or nanolize's own directories, and no file that other tools run or obey,
such as a workflow under `.github`). The candidate writes the message this
is read from, so the field is kept only on the comparison's own evidence. A
path of plain names is kept where the comparison found the candidate's files
to differ from the original's: it can name a data file of the original, or
a file the author wrote, and nothing else. A path with a hidden name (a
template under `.meta`) is kept only where the original holds the file and
the candidate does not (the report's `changes.absent`). A test that runs the
project in a copy it made elsewhere names the file by a path of that copy:
then the one file below a directory that the original holds and the
candidate lacks whose whole path that path ends with is named, by the
original's own path, and none where several fit; a file at the top of the
repository is not named this way. Of the copy's path the result keeps only
digests of what it ends with, no name, and nothing of it is told.
The list holds only files an error may name (no Python source, no test, no
tool's file, none of Git's own). An error also
says who raised it (`origin`: `verifier` for a test file of the check, where
an error that is no failed assertion usually means the candidate handed it a
value of the wrong shape; `candidate`; `library`, a library the candidate
called; `other` for any other place: the check's own program where that is
no test file, a library the check itself called, or a place that could not
be told), and where
the interpreter's own message is one of its fixed sentences about a value of
the wrong kind (`object of type 'NoneType' has no len()`), what that
sentence says in closed fields: `operation` (`len`, `subscript`, `iterate`,
`call`, `attribute`, `operand`, `compare`, `unpack`, `contains`, `context`,
`await`, `hash`, `format`, `integer`, `number`, `string`, `path`), `value`,
the built-in type the operation was applied to, and `other_value`, the type
of the other value the sentence names (the other operand, an index). A type is told only by a name of a
closed table of built-in types; any other class name is left out (a class of
the project that is named like a built-in type is told as that type), and so is
every message that is more or other than such a sentence. The candidate can
raise an error with such a message, so these fields are a hint and can carry
nothing but those words. Where a check has more distinct errors than it
lists (five), the errors are counted and ranked without these fields, so the
list holds the errors it held before them, and an error of it keeps each
field that every error counted under it had with the same value. In the same way an error names
under `missing` what the check uses and the candidate does not have: a module
or a name the check imports, or, for an `AttributeError` that says an object
of a class or the class itself has no such attribute, the member as
`module.Class.name`. The message names the class by its bare name and the
candidate writes it, so a member is named only where the frozen scope
evidence shows that the failed check itself imports a class of that name and
that the original's class binds the member (`class_members`, recorded when
the baseline is captured: what the classes the checks import bind in the
original's source; at most 500 classes, the first by the order of their
dotted names, and 200 members of one, the first in the order of their names,
in which capitals come before underscores and those before small letters,
so that a member of a class or a class beyond these is not named and its
error is told by its type alone), and only for an error that did not come out of the
candidate's own code: an `AttributeError` that a frame of the candidate
raises on its own object, itself or through other code it called, is a bug
of the candidate and is told by its type and its place alone. A missing name
with a private part also marks its error `coupling: private_structure`,
under the same condition: the check reads a name of the original that no
contract states, and what failed is the absent name, not a behavior. A
check the owner wrote (an installation or delivery check) names no member.
Where a check's output holds pip's own lines for requirements it could not
resolve (`Could not find a version that satisfies the requirement ...`,
`No matching distribution found for ...`, `ResolutionImpossible`), the error
has the type `DependencyUnresolved`. Nothing of pip's wording is kept, since
the candidate's build writes that output: `requirement` is what the tree's
own `pyproject.toml` declares under the name pip gives (`declared`:
`build-system` or `project`), read as the candidate's commit held the file,
and `versions` is how many versions pip found. A name the file does not
declare (a dependency's own requirement) leaves the error without one; of
several under one name it is the one pip printed, and none where pip printed
neither. The
error's `origin` says whose requirement it is, not who raised anything, and
it is decided by the requirement, never by the file: a candidate's
`pyproject.toml` is written by its author and integration moves the test
runner's tables in it, so it is never the original's file. When the baseline
is captured, the scope evidence records what the original's `pyproject.toml`
declares to require (`declared_requirements`), table by table and only the
tables that state their requirements completely: `build-system` where the
file holds that list, `project` where it has a `project` table that leaves
no dependencies `dynamic`. Each requirement is recorded as it is shown (120
characters, paths masked) with a digest of the whole requirement in a normal
form: the name as an index compares names, the extras as a set, the version
clauses as a set without white space or surrounding parentheses, the marker
with one kind of quote and one space between its parts. A table holds at
most 500 names and 8 requirements under one name; a table with more, or
with a requirement that starts with no name, is not recorded at all.
`environment`: the original declares the same requirement in the same table
(the same normal form), so the place where the check ran cannot
provide what the original itself requires, which is nothing a candidate did.
`candidate`: the record holds that table and, under that name, nothing, or
only requirements that certainly allow other versions (both state a plain
range of releases and the two ranges differ). `other`: nothing certain is
known. No baseline recorded it; the original states its requirements where
the record does not read (`setup.py`, `setup.cfg`, `dynamic`, a tool's own
table) or its file does not parse; or it states a requirement of that name
in other words that may mean the same (`>=1.20` and `>=1.20.0`). The
check's status and what the delivery makes of a failed installation are
unchanged.

- **What the failed assertions compared**, for a repair call only: an
  implementation, an optimization and a review read the failed checks without
  it. `failed_obligations[].assertions` lists up to five failing cases of the
  check, without their names, each with `compared`: the test
  runner's own comparison line (pytest's `assert '1e+06' == '1e+6'`,
  unittest's `'ab' != 'ac'`, `'ab' == 'ab'` or a worded one such as
  `5 not less than 3`; each side must be one complete value as a repr writes
  it, with nothing beside the two: strings, numbers, constants, `<...>`
  reprs and structures in brackets made of these, also after a class's name
  as in `Decimal('1')` or `Point(x=1)`, and a constant's dotted name as a
  later argument of such a call or after `name=`
  (`tzinfo=datetime.timezone.utc`, `re.IGNORECASE`), so that an expression of the test
  such as `len(result) == 3` and a sentence in brackets tell nothing. Two
  lines are read although their sides are no whole values: one that unittest
  heads itself, `Lists differ: `, `Tuples differ: ` or `Sequences differ: `,
  wherever it holds ` != `, and an `assertEqual` line of two long values
  from which unittest took pieces out, `[1, 2[20 chars]9, 10]`, where what
  is left around at most two such marks on a side is made of the pieces of
  a value. The line is read only up to ` : `,
  where unittest joins the message a test gave its assertion; a line that
  prints a pattern of the test, `"pattern" does not match "message"` and
  `Regex didn't match: ...`, tells nothing. A message that a test writes in
  the shape of such a line on purpose is not kept out)
  and up to six lines of its difference, cut to 300
  and 200 characters, with absolute paths and object addresses masked (a
  hexadecimal number is an address only after `at`, where a repr writes one).
  A test that expects an error whose message matches a pattern
  (`pytest.raises(X, match=...)`) compares no two values: its case states
  `Regex pattern did not match.`, the pattern (`Expected regex: ...`) and the
  message of the candidate's error (`Actual message: ...`), as pytest 7.3 and
  later print them. The pattern is text of the test, so the case is stated
  only where the pattern is plain text: the repr of one string in which
  nothing outside a backslash's escape chooses, groups, lists or repeats (none
  of `| ( ) [ ] { } * + ?`). Such a pattern is a piece of the original's own
  message; one with an alternative, a group, a comment or a flag could carry
  a sentence of its designer's and is not told.
  `omitted_assertions` counts the failing cases beyond those, and
  `assertion_values.use` tells the author how to read them. They are read from
  the candidate's case report. A check that unittest itself runs
  (`python -m unittest`) writes none, and of it a repair is told the types of
  its errors and no compared value. unittest prints what each failed test
  compared, under the test's heading, but that report is free text that the
  test, the code under test and unittest all write into: the message a test
  gives its assertion, what a program printed that the test ran, what a
  buffered run captured, the errors Python chains. No reading of it keeps
  with certainty the rule that nothing a test's designer wrote reaches an
  author as free text, so it is not read for this. The names of the failing
  tests are read from its headings for the run page and the owner's record,
  which no author sees, and a method whose subtests failed counts once among
  the tests that no longer pass, although unittest's last line counts every
  subtest. The values could reach a repair safely by a record of each case
  that the runner itself makes, as pytest's case report is one. A check that
  is no JUnit report may state a case in one line itself (`case_assertions`
  in its result). A scenario check
  does: its recording stays in the job's private state and no author is given
  it as a whole, but for a case that fails on a candidate, one bounded line of
  what was recorded and what was observed reaches the feedback of a repair,
  with the name of the case's scenario function (`case`: no test, and never
  the scenario's file), recorded like every such hand-out. Each of the two is
  cut to 138 characters from its start; two that read the same that far are
  shown from 24 characters before their first difference instead, after their
  first 24 characters, so the repairs of one case may see different parts of
  the recording as the difference moves. As for a program's output, absolute
  paths and object addresses are masked in the whole of each before it is cut
  or a part of it is taken, so no part of a path is shown; where the two then
  read the same, the line says in place of the second that they differ only
  in a part that is masked. Only assertions
  count: no other error's message, not the message a test wrote for its
  assertion, not the lines in which pytest explains where a value came from
  (they quote the test's expressions), and no line of test source. Nothing
  says which of the two values is the expected one (a runner prints them in
  the order the test wrote them), so the line is given as it is. Jest and
  vitest mark the two sides by where each stood in the test's call (their
  own words Expected and Received), and their lines are told as lines that
  begin with `-` and with `+`. So in a job with a check that asks for the
  report of either, the feedback says what the marks are, once and before
  the sentence on the test's order: a line that begins with `-` stands on
  the side of the value the test gave the matcher, one that begins with
  `+` on the side of the value it gave `expect`, which is what the author's
  code returned in most tests and not in all; a line may begin with the
  runner's own word for what it holds (such as `not`, `length`, `precision`,
  `difference`); so each is compared with what the code returns
  (`author.feedback.assertions.marked`). Nothing says whose value each is
  there either, and the sentence on the test's order follows for a
  comparison line that itself holds the two values (vitest's and pytest's;
  Jest's holds none). The note on a message that a file of the candidate
  raised points to that one statement for a report whose lines are marked
  with `+` and `-`. The feedback of any other job reads as it did. (Before,
  a repair read only the sentence on the test's order, beside marked lines
  of which nothing was said.)
- **An error a file of the candidate raised**, in a check of Jest or vitest,
  is told with its message; no other error's message is told as it stands
  (of a refused file a repair reads the transform's first line, of a missing
  module what was asked for: the next two points). A case that compared
  nothing its runner
  states and ended in an error is listed with that error's message
  (`raised` in place of `compared`: its first line and at most six more, each
  cut and printable, without colours, addresses and absolute paths) where the
  frame that raised the error is a file the job knows as the candidate's: a
  source file of a selected capability, which the job's authors write, any
  other file the comparison shows they wrote (it differs from the original's
  or the original does not hold it, and it is no test by the rules that
  refuse a test in a candidate), or a file the plan carries; never a file a
  check names, nor the test file of the case. What a file is called decides
  nothing: a test called `test.js`, a
  file under `__mocks__` and a set-up file that the plan does not carry are
  under no capability and tell no message; a set-up file, a matchers file or
  a helper that the plan carries is a carried file, and what it raises is
  told. A run on react showed the need: seven cases failed in the
  project's own test helper, which throws when the code under test printed a
  warning the test did not expect and whose message is that warning; the
  author was told `Exception` and the helper's line. A report is read as
  vitest's or Jest's where the check's own command asks for that report,
  never by a line in it: no message of a Python check is told. vitest's
  report gives an error's message apart from its stack, and the frame that
  raised is the first of the stack. Jest's report holds one text for both
  (it writes the error itself as an empty object), so there the frame is the
  first line of the text that is written as one. That has a cost, which is
  accepted: a test that puts a frame line of such a file into its own
  error's message has the lines before it told, at most seven lines a case
  and five cases a check, in a repair alone. A further cost is one bounded
  message a case into which a file of the tree may have put what a test
  handed it, or to which a test added words before it threw the candidate's
  error again. `assertion_values.raised` tells the author how to read such an
  entry. Of a failed Jest matcher a repair is told Jest's own line and the
  two values, for a matcher of Jest's own that compares values; a matcher
  the project adds, a snapshot's matcher and a pattern tell nothing. An
  error whose frame is a file the plan carries, which the verifier puts into
  every candidate unchanged, says so (`origin`: `carried`), in every
  ecosystem: its author did not write that file and must not change it, and
  can read it only in a call that is lent it.
- **A file the project's transform refused**, in a check of Jest or vitest
  or in an installation step that builds, is told to a repair as
  `transform_failed`: the file, the first line of what the transform says,
  and, where its sentence names a place the file has, the line, the column
  and the file's own line there. That line is read from the file in the tree
  the check ran in, never from the failure's text (a code frame is a test's
  to write, and a runner prints one of another file); a line beyond the
  file's end is no place and is not told. A job met it in its first comparison: one line of one file
  its authors wrote (a logical assignment to an exported variable) could not
  be turned into the form the tests load; every test that loads the
  reconciler failed on it, seven checks and three hundred cases, and each
  told its author a TypeError of a library at a line of the project's own
  preprocessor. The sentence names the file (Babel's begins with the file's
  path and a colon; vitest's transforms give the place in a frame or as
  esbuild writes it), and it is told only where that file is one the job
  knows as the candidate's, read where a message begins or from the output
  of a run that ended without a report (there only behind an error's name:
  a tool's remark that begins with a file's path is no refusal). One entry a
  file, first among a check's entries. Its cost: a test that throws an error
  whose message starts with a candidate file's path and a colon has that one
  line told, cut at 300 characters; it chooses which known file is named and
  which of its lines is shown, so the controller reads that file and its
  guide sends a repair there: one repair at most for a test-made sentence.
  A file the plan carries is known too, and the line shown of it is a line
  of a file the edition holds unchanged. A bundler's sentence that a name
  "is not exported by" a file is no transform's refusal and is not read. A
  library's error whose frame is a file the plan carries reads `carried`,
  as an error that such a file raised itself does.
- **A module a check could not find**, in a check of Jest or vitest, is told
  under the same limits. A job met it before any test ran: every Jest check
  of two candidates ended at start-up on "Cannot find module
  '../error-codes/codes.json' from 'scripts/jest/preprocessor.js'", and its
  author was told an exception at a line of a file it was not lent. A test
  file that does not load is one case of its own in both runners' reports,
  with that sentence as its failure. Where the file that asked is one the
  job knows as the candidate's and holds what it asked for as a text of its
  own, a repair is told that file and what it asked for (`missing_module`
  with `from` and `module`): both are the tree's own text, and a sentence of
  that form in a test's own message names nothing the file holds. Where any
  other file asked, what it wrote is not told; only, where what it asked
  for is a source file of a selected capability in the original, that
  file's path (`original`), as a module of the original that the checks
  load and the candidate does not hold. The sentence has to begin the
  failure's message. Where the runner itself ended before it wrote a report
  (the job's case: a transform it loads for every test asked for the
  module), Node's own sentence in the check's output, with the files that
  asked below it, is read by the same rule. Anything else stays the type of
  an error and a frame.
- **What the feedback says of itself** follows what it holds. Its first
  limitation is one of four sentences: that it holds diagnostic statuses
  only (`author.limitation.blind`); that it also holds, for failed
  assertions and a program's differing output, what was compared
  (`author.limitation.told`); where it holds an entry of the last three
  kinds (the message of an error a file of the candidate's tree raised, a
  file the project's transform refused, a module a check could not find),
  that it holds what those entries state, which `assertion_values` explains
  (`author.limitation.entries`); or, where it states nothing of a failed
  obligation and a defect of the candidate holds the comparison's own
  sentences, that it holds what the comparison found of the candidate
  itself (`author.limitation.defects`). The sentence on a failed obligation's
  `errors` still says that the text of a message is withheld, which is true
  of `errors`; it is not said in a feedback that holds a defect of the
  candidate and no failed obligation, which has no errors to speak of.
  Where the feedback holds an entry of those three kinds, the next sentence
  says that what a repair is told of a message stands outside `errors`, in
  those entries (`author.feedback.field.errors.apart`). What the origin
  `carried` asks of an author is said once, in the feedback that holds an
  error of that origin (`author.feedback.field.carried`: the error was
  raised in a file the edition carries unchanged, a helper or a set-up
  file, or by a library that file called; the author
  did not write the file and must not change it; it raised because of what
  the author's own code did, returned or printed before; the author reads
  it only where the call is lent it). The prompt names `carried` among the
  origins and leaves the rest to that sentence. A call that is no repair is
  given the feedback without these entries, and its first limitation is the
  first of the four sentences, or the fourth where a defect holds its
  detail. A feedback that holds none of this reads as it did. (Before,
  a feedback whose only entries were a message, a refused file or a missing
  module began "what was compared" or "statuses only", one that held only a
  defect with the comparison's sentences began "statuses only" too, and
  each said that the text of a message is withheld, the first beside an
  entry that held one.)
- **A check that is a program of its own** (`python -c "... assert f(2) == 4"`)
  has no case report, so a failed assertion of it told the repair
  `AssertionError` and nothing else. Where such a program passed on the
  original and failed on a candidate in an assertion, the check is run once
  more there and then (the same tree and sandbox, where the checks run, within
  what the first run left of the check's limit of time) with the comparisons
  of its `assert` statements instrumented, and the line that run reports for
  the assertion that ended it (`assert 9 == 0`) is told like a case's. The
  frozen command is never changed, and the second run is no evidence: the
  check's status, exit code, output and digests are the first run's. Only a
  comparison with one operator is reported, only when the error that ended
  the program is that assertion's, and only of the program a Python
  interpreter is given with `-c`: an assertion in a file it runs is never
  read, and another command's `-c` is no program.
- **Where a program's printed output first differs.** A check that compares
  what such a program prints failed with `output_mismatch` and nothing else.
  Its repair is told `output_difference`: the stream, the number of the first
  line that differs and that line of both outputs, cut and masked like an
  assertion's line and in an order that does not say which is whose. Two long
  lines that first differ beyond the 300 characters a line is cut to are
  shown from 24 characters before that difference, after their first 24
  characters, by the rule of a scenario's values; so the repairs of one check
  may see different parts of a long line as its difference moves. Where the
  two still read the same as shown: `same_text` when they differ in white
  space or in how they end, `not_shown` when they differ only in a part that
  is masked (an absolute path, an object's address). Only for a program given in the check's command that names no test
  and reads no file the verifier keeps for it (no `test_nodes`, no `inputs`):
  never for a scenario, whose output is the verifier's recording, nor for
  what a test runner or a test file prints, and never where an output was
  cut.
- **A group's repair that starts from another candidate** than the job's
  current one is told what that candidate fails, and `started_from` names it.
- **What it costs.** The candidate runs inside the check and produces one of
  the two values, so text of its choosing can reach the next repair, a few
  hundred characters a case. And an author can fit its code to a value instead
  of repairing the rule behind it; the feedback tells it not to, and only
  checks it never sees (a replay of the tests that were left out) can show
  that it did.
- **Records.** Each author call that was told such values leaves a record in
  the job directory (`assertion-values/`), as every call leaves one of the
  original files it was lent (`source-reference/`). The delivery's result says
  how many calls and cases there were and of which checks (`assertion_values`:
  `author_calls`, `cases`, `output_differences`, `checks` by alias), and the
  report says how many cases repairs were told.
- **What the controller reads of it.** Each failed issue of its handoff says
  in counts how much the repair of that check is told (`author_told`:
  `assertion_cases`, `output_difference`, `lent_capabilities`), and holds none
  of the lines: a controller's words reach the authors of every call. Where
  the repair is told an entry, `kinds` counts the entries by kind (`compared`,
  `raised`, `transform_failed`, `missing_module`). Where an entry's cause is
  one file of the candidate (a file the project's transform refused, a file
  that asked for a module it did not find), `files` names it: the kind, the
  path, the line where the transform gave one, and the selected capabilities
  whose files hold it. The transform's message, the file's own line and the
  name of the module stay with the repair. So the controller, which decides
  whether another repair is worth asking and of which capability, reads that
  the cases of several checks fail for one file and whose it is, and its guide
  says that this is no unknown and that the repair is asked for before another
  candidate is selected or delivered. One case is an unknown all the same, and
  the guide says so: where the author of that repair reports that a file the
  edition carries asks for a module that is no part of its contract, the
  edition lacks a file that only the job's owner can add; the controller
  records that and does not ask for the repair again (the author is told to
  report exactly this: `assertion_values.missing_module`). (Before, it read
  one more count and the frame
  in the carried transform, recorded that the file's name could not be had,
  and went on to deliver.)
- **A performance repair**, only in a job with performance acceptance on
  (`--performance`). A repair call on a behavior-accepted candidate whose
  performance comparison failed is a performance repair: the role is
  `repair` as for any repair, the mode is `performance_repair`, and the call
  is counted against `max_repairs`, not as a behavior repair. Its feedback
  holds `performance`: the comparison's `status` and, for each failed
  benchmark, the id (`benchmark`: `perf-N`), the `kind` (`time` or `count`),
  the capability, the designer's one sentence about the work measured
  (`measures`) and what was measured: `slower_percent` with
  `allowed_percent` for a timed benchmark (and `clock`, `wall` or
  `processor`: whether the seconds that passed or the processor time were
  compared), else `result` (`bound_exceeded`
  or `cases_not_executed` for a count, `error` with `error_type` for a
  workload or a count test that raised, `timed_out`). A failed number of a
  command claim has the `kind` `command` and names the claim (`command`),
  the `number` and which way is better (`direction`); its `result` may
  also be `command_failed`, `number_not_found`, `output_truncated`,
  `not_positive`, `over_limit` (the candidate's run was ended for a limit
  of processes or of memory) or `build_failed`, which carries `build`: the
  step that did not pass, the compiler's places in files the author wrote
  (`places`), how many more lie in the benchmark's own files
  (`benchmark_places`) and how many names the linker missed
  (`undefined_references`). Where the claim names `capabilities`, the
  finding is listed for those leaves with `attribution`
  `declared_not_verified`: its owner says they do the timed work, and
  nothing has shown it. A count finding with
  `error` says that the counting test never came to count. Where that test
  could not open a file of the project, the finding names the file under
  `missing_file`, as a path from the top of the repository, by the rule for
  a failed check's `missing_file` above: only a path at which the comparison
  found the candidate's files to differ from the original's. At most twenty
  are listed, the slowest first
  (`omitted_findings` counts the others), with how many performance repairs
  remain after this one (`repairs_left`) and how to read all this
  (`guidance`, `scope`). Never told: a benchmark's file or function, the
  workload's code, an input, the number a count asserts, a time of the
  original. The sentence may be told because, when its file was accepted, it
  was held to what such a sentence may say: bounded plain text that names no
  test, no path and no code. The
  stage's part of the feedback (`repair_strategy`) puts `performance`
  between `retained_behavior` and `source_configuration_tokens`, allows
  local code growth and tells the author to change what causes the
  difference, not to special-case a workload it is not shown and not to give
  up validation, diagnostics or any other behavior for speed. A failed
  benchmark is a failed check of its capability: of the original files the
  repair is lent, those of the failed benchmarks' capabilities come first, and
  the index of the files says to read how the original does the measured
  work. What the repair
  writes is compared with the original like any call's
  (`--original-overlap`). A behavior repair is told count findings as well,
  where the comparison it repairs also showed count criteria failing: the
  count checks ran with the behavior checks, so nothing waits for a
  measurement and the one call repairs both. Its `performance` then holds
  `status` `not_measured` (nothing was timed for this code yet), the
  `findings` of the failed count criteria in the form above (`benchmark`,
  `kind`, the capability, `measures` and the `result`, with `error_type` and
  `missing_file` where it has them), `omitted_findings`, `scope` and a text
  of its own on how to read them (`counted`: a count test also fails where
  the behavior it exercises is broken, so the behavior is repaired first; it
  has no word of `repairs_left` or of how much slower anything ran). A
  request for some capabilities (one scope of a split of the repair) is told
  the findings of exactly the capabilities it names, and one that no request
  names is left to the performance repair. After a comparison that left count
  checks out (a screen), `not_compared` says how many criteria it did not
  run, so the list is not read as complete; it is said also where no finding
  is listed. A count file that cannot be collected on the candidate at all is
  told as `cases_not_executed`, without the type of what stopped it. The call
  stays a behavior repair, with the mode and the counter of one, and the
  original files of these findings' capabilities come first among the ones
  it is lent, with those of its failed checks. What a performance repair is
  never told is not told here either: not the number a count asserts, not
  its file and not its function. An optimize call on code whose comparison
  failed reads the same `performance` as a performance repair: its stage
  instruction says that the call is for the failed benchmarks its findings
  list, and the original files of their capabilities come first among the
  ones it is lent. One that names capabilities is told the failed benchmarks
  of those (and a number that no capability owns) and none of another
  capability's; where every failed benchmark is another capability's it
  reads the status alone and is for size. It stays an optimization, counted as one, so its
  `repairs_left` is every performance repair the owner still allows. Every
  other author call of such a job reads
  `performance.status` and no finding, once a comparison measured the code it
  starts from, and an optimization that follows one undone for performance reads
  the ids of the benchmarks that one had slowed
  (`repair_strategy.reverted_performance`). Every author of such a job also
  reads one more line in its prompt: that the verifier times its
  implementation against the original on workloads of each capability and
  counts the work it does, that a slower one is sent back with what was
  measured, and that it is not shown the workloads.

The loop has no default ceiling on the total of author attempts, but a live job
keeps its limit on behavior repairs (6 by default) and the configured job
time budget and per-runner timeout (by default set from the original's source and configuration tokens:
4 h and 1 h below 50,000 tokens, 12 h and 2 h below 200,000, 24 h and 3 h below 500,000, 48 h and 4 h above)
and cancellation controls.
An explicit `--max-attempts N` (1–20, including the initial implementation) caps
the total attempts and also permits bounded repairs of runner, installation and
token-budget failures. Those failures alone do not drive the default behavior
repair loop. Frozen-input changes stop work, and reaching a time or attempt limit
preserves the failed candidate and diagnostics without claiming success. Old saved
reviews with a missing attempt setting keep their previous one-attempt budget.

A job whose run time or token limit (`--max-total-tokens`) runs out delivers its
accepted candidate when it has one. Without one it is paused, with its
checkpoint, candidates and evidence kept, and delivers nothing that still fails:
`nanolize job-resume --add-seconds N` or `--add-tokens N` continues it from where
it stopped, and `nanolize job-resume --deliver` has it deliver the best candidate
there is with its failures listed. What is added is saved when the resume starts
the job; a resume that is refused leaves the budget as it was. A count limit
(`--max-attempts`, `--max-behavior-repairs`) ends in no such wait: repair stops,
and the saved accepted candidate, else the candidate with the fewest failures,
is restored, verified again and delivered with what it still fails listed.

The owner settings of `review` that shape a run:

- `--pair on|off`: whether a submission is two jobs. Left out, as with `off`, it is one job,
  on a cluster too and whatever the size of its selection. `on` is two, for a controller job:
  a main job that freezes the contract and verifies, and a draft job that writes the
  first implementation meanwhile on a second clone that nanolize makes inside the state root;
  the main job imports it after its seal. Where a compute node can be used, the main job's
  checks run there. Where none of the scheduler's commands is on the server's `PATH`, both
  jobs run on this machine (a
  local pair), with no condition on what a session can see or on the machine's size; a
  scheduler that is installed and cannot be used is refused, as before, and so are checks of
  selected capabilities that declare GPUs on a machine without one. The run page, the
  job id a submission returns and the delivery are the main job's. See "Two jobs" in
  [job-tools.md](job-tools.md).
- `--check-executor FILE` (a JSON file, as for every option here that takes JSON): where checks run. `{"kind": "auto"}` (default) uses a
  Slurm compute node when the scheduler's commands are installed, a partition is
  up, and the job's state, the original, this package and the interpreter are on
  a filesystem a node can see; otherwise checks run on this machine. `local` and
  `slurm` name one of the two; `slurm` stops the job when no node can be used.
  The interpreter of the checks themselves is held to the same rule before a
  job is submitted, as a note and never as a refusal: where the review's checks
  go to a node and a check's command (or a delivery check's, or
  `test_template`'s) names an absolute Python interpreter that resolves, through
  its links, to a file on this machine's own disk, the receipt of the review
  says so under `check_notes` and names the resolved path. A test environment
  on shared storage whose `bin/python` links to such an interpreter starts on
  no node that lacks the same file.
  A job's worker keeps an allowlist of its owner's environment, and the
  scheduler's commands it runs (`sbatch`, `squeue`, `scancel`, `sinfo`) also get
  what the scheduler's client reads to find its controller, `SLURM_CONF` and
  `SLURM_CONF_SERVER`, as the shell that started the review or resumed the job
  had them; no check and no author on this machine is given them, and no other
  `SLURM_*` variable is taken along. (The scheduler passes the `SLURM_*`
  variables of a submission on to its batch, so on a node, where a check sees
  the scheduler's variables of its allocation as it always did, these two may
  be among them with the submitting machine's values.) A client that needs
  more than those two to run at all (an `sbatch` that finds its libraries
  through `LD_LIBRARY_PATH`) is given more by `client_environment`: a list of
  at most 16 names of environment variables, whose values are read where the
  two are read; names only, never a value, and no variable the scheduler's
  client reads as a setting of its own (`SLURM_*`, `SBATCH_*`, `SQUEUE_*` and
  the like, in any case) or one of nanolize's, none that a worker has itself
  (`PATH`, `HOME`, ...: the worker's own value is what its commands have), and
  none that reads as a credential's (a key, a token, a secret, a password):
  what is carried is kept with the job, in the launch script of a worker that a
  scheduler starts. Only the scheduler's commands get them.
  `nanolize doctor --check-executor FILE` (`task_doctor` with
  `check_executor`) asks its one question with exactly that environment and
  names under `missing` the variables of the list that the server's
  environment has not. With `slurm`, `nanolize review` asks the scheduler
  once as a worker will (`sinfo`, nothing is submitted) and refuses to start,
  with the scheduler's answer, when a worker could not use it.
  Under a coding agent the jobs are started by nanolize's server, which has the
  environment that agent gave it, not the session shell's. Codex starts a
  plugin's server with a reduced environment, so the Codex plugin's manifest
  names the two variables for it to pass on (`env_vars` in
  `.codex-plugin/mcp.json`); Claude Code starts the server with its own
  environment. `task_doctor` (`nanolize doctor`) says what the server itself
  finds, in its item `check_scheduler`: which of the scheduler's commands are
  installed, whether the two variables are present, and what `sinfo` answered
  to one question that only lists partitions. Where the server does not reach
  a scheduler that is installed, the item's status is `unavailable` and its
  detail holds the scheduler client's answer: a job's checks then run on this
  machine and `pair="on"` is refused. That status is this item's alone and
  counts for nothing in the result's status or in the exit status of
  `nanolize doctor`, which stay what they are on a machine without a
  scheduler: jobs run on both.
  The place is settled once, by an empty probe batch, before the first check and
  before the baseline's environment is observed; a job that ran its probe on a
  node stays on nodes. The kind of place is part of the environment every
  observation is bound to: the node's architecture, system, Python, CPU model
  and GPU models, and the partition. A batch that lands on another kind of node
  than the job's (the probe's, until the job moved) runs nothing there: it is
  sent again without that node, three times at most, and the job's later
  batches leave such nodes out from the start. These are attempts beside the
  job's own request, never instead of it: one that the scheduler does not take,
  or does not start within `queue_timeout`, ends them. What a batch that reached
  no node of the job's kind does then depends on whether the job has a
  baseline. Until it has one, nothing it keeps was observed on any kind, and
  the probe's kind was the scheduler's choice for one empty batch, not the
  owner's: the batch runs nowhere, the job settles on the kind its submissions
  landed on (the one most of them named; the first on a tie) and its first
  baseline capture begins again there, so no capture runs on one kind only to
  be dropped for having begun on another. A job moves so twice at most; each
  move is an event of the job and an entry of `node_moves` in its
  `check-executor.json` (from, to, the batch, the nodes that answered, when and
  why). After that, and once a baseline exists, the batch goes out as the job's
  own request and runs where that lands. With `keep_alive` (the default) the
  allocation the batch got first waits meanwhile and takes it (after a move:
  the first batch of the capture that begins again), so nothing has to start
  again; with `keep_alive` 0 the job's own request has to start again, and the
  job stops when it does not. The job's next observation says that the
  environment changed when a batch ran on another kind after all (a baseline
  captured across two kinds is not kept; a controller job whose first capture
  ended so captures again by itself, twice at most, before it pauses with
  `original_changed`), and the job, on that kind from then on, forgets which
  nodes it left out. `exclude`, `nodelist` or `constraint` keep a job on one
  kind from its probe on. A job whose node can no longer be used is
  paused and says so, and says which it was, each in words of its own: no
  submission of a batch got an answer from the scheduler, the scheduler
  refused a batch, a batch did not start within the time it may wait in the
  queue, the scheduler stopped answering, the scheduler job that ran a batch
  ended under it, a batch ended on its node without a result, the scheduler
  ended a batch for its memory (below), it ran out
  of the time it had asked for, or the scheduler showed several jobs of one
  batch's name (before, each of these read as a
  node that could not be used within the owner's queue limit). A measurement
  for `gpu_partition` that cannot run pauses nothing: whatever kept it from
  a GPU (a refusal, the queue, a measurement that needs longer than that
  partition lets a job run and so was not sent), the claims its files
  measure are recorded as not measured and the job goes on. A failure of
  the submission in words nanolize does not know is told as what the command
  said, in every kind of job, and is called neither a refusal nor anything
  else. Where the scheduler's client marks its error lines, those are what
  is quoted and what is read for a refusal, not a site's notice before them.
  Its owner resumes it
  once batches run again, or moves its
  checks to this machine with `nanolize job-resume --checks-local`, where the
  original's baseline is captured again before anything is compared (a
  controller job; a fixed job's baseline is sealed, so it waits or starts
  again). From the seal of its contract on, nothing moves by itself. Before
  the seal (the freeze) a job has no checkpoint, so nothing can pause it and
  nothing it keeps was compared with anything yet. A job under `auto` whose
  node cannot be used under a baseline capture of its freeze (the scheduler
  refused the batch, did not start it in its time in the queue, or ended it
  without an answer, as it does when the node fails and when the owner
  cancels a waiting batch with the scheduler's own command) therefore makes
  the move itself: it
  cancels what it has with the scheduler, waits up to 90 seconds until the
  scheduler shows none of it any more, runs its checks on this machine from
  then on and begins that capture again here, so no baseline holds what two
  places observed. An event (code `checks_moved_here`) and
  `check-executor.json` (`moved_from`, and the reason) say so. A job whose
  owner named `slurm` is not moved and fails there, as does one whose checks
  need a GPU this machine has not, or whose batches the scheduler did not
  confirm gone; each is told which, and nothing continues it. A batch that
  the scheduler ended for its memory (its processes held more than it had
  asked for) is no node that cannot be used: the job sends it once more with
  half the checks at once and the same memory, says so (the event
  `batch_halved_for_memory`: the memory, and both numbers of checks at once),
  and goes on with what that batch answers, in its freeze and after it. Its
  later batches of that kind (batches of checks, or knockout matrices) go
  out with no more than that number at once from the start
  (`fewer_at_once` in `check-executor.json`), and say nothing of it; a
  job that moves its checks to this machine after that takes the number
  with it and runs no more at once here. Only
  where that one is ended for its memory too, or where the batch ran its
  checks one at a time, does the job stop, with a cause of its own
  (`out_of_memory`) and both numbers in what it says (or that its checks
  ran one at a time). A job whose second request ended another way (it did
  not start within its time in the queue, its node failed) stops for that
  end, and says that memory had ended the batch before. In its freeze a job
  whose batch was ended for its memory, either way, fails and is never
  moved to this machine, whatever its setting (what
  held more than a batch was given on a node would hold as much here, beside
  the job's own worker); after the seal it waits for its owner like any
  whose node could not be used. Either is told what to change for the next
  job, more memory for a batch (`memory_mb`) or fewer checks at once
  (`workers`, and the policy's `max_workers` for the knockouts), and a job
  that waits is not offered the move of its checks to this machine. Fewer
  at once help only in as much memory: without `memory_mb` a job asks by
  the most it runs at once (`memory_mb`, below), so a next job whose batch
  had asked for more than 32768 names `memory_mb` beside the lower number.
  The main job of
  a pair is never moved either, whatever its setting (its draft job's authors
  work on this machine), and it does not fail: it is paused for its owner
  with the freeze steps that ended kept, also when the node cannot be used
  under a trial of its test design, and a resume takes the step again. A node writes a batch's answer into the
  job's directory, and a network filesystem may show the job's machine a file a
  node created only up to a minute later: once the scheduler says a batch has
  ended, the job looks for its answer for 75 seconds, by listing the batch's
  folder, before it takes the node to have written none.
  A submission the scheduler does not answer decides nothing: `sbatch` took
  longer than the 30 seconds a scheduler command may take, its answer was lost
  on the way (a socket that timed out, a controller that could not be reached),
  or it named no job id, and the scheduler may have taken the batch all the
  same. Every batch has a name of its own (`nanolize-checks-` and its
  folder's), so the job asks the scheduler for a job of that name, for two
  minutes. The job it shows is the batch, which waits and runs as after an
  answer. An answer of the node in the batch's own folder is the batch's
  result too, whatever the scheduler shows by then (nothing, because it has
  dropped a job that ended; silence; several jobs): it is read, the name is
  cancelled so that an allocation that would stay closes, and nothing is
  submitted again. Where it shows none, the name is cancelled and the request goes out
  again as another batch, under another name, ten seconds later and then
  thirty: three submissions in all, and only after the third does the job
  stop as for a node that cannot be used. The request is never alive twice:
  before the next one goes out the scheduler said that it has no job of the
  earlier name and took the cancel by it. Where it did not answer that
  question for five minutes, showed several jobs of the name or did not take
  the cancel, a job of that name may be running (a cancel ends a running job
  over some seconds): nothing is sent again, and the batch ends there. A
  batch closed that way is cancelled by its name once more when the job next
  sends one or is resumed, and an allocation that starts without its request
  ends at once. (Before, one such `sbatch` paused the main job of a pair,
  whose step of four and a half hours was then taken again; the scheduler had
  accepted the submission, and that allocation idled for fifteen minutes.)
  The job sends nothing else while this goes on, so it says so in events that
  leave its status and phase as they are: `batch_unanswered` (which batch,
  what the command said, the name the scheduler is asked for and for how
  long), then `batch_found` (the scheduler's job of that name is the batch,
  and the job goes on with it; the same event says, naming no scheduler job,
  that the batch ran and its result is read, where the scheduler showed no
  single job of the name and the answer lay in the batch's folder) or
  `batch_resubmitted` (the scheduler has no
  such job: the name was cancelled and the batch goes out again under
  another, as which submission of the three). A scheduler command whose
  client fails before it asks the scheduler anything is another case: the
  client could not read the cluster's configuration ("ClusterName needs to
  be specified", "Unable to process configuration file"), so nothing was
  sent, the scheduler took nothing and refused nothing, and there is no batch
  to look for. The same command is started again after 20, 60 and 180
  seconds, with an event each time (`batch_client_failed`); after the fourth
  failure the batch could not be submitted, and the error says that the
  client never asked. (Before, one such moment ended a job in its freeze for
  good, and moved a job under `auto` that met it at its first question to
  this machine for every check.) A batch of checks that declare
  GPUs and did not get them (the scheduler refused the request, or did not
  start it within the time it may wait in the queue) does not stop the job:
  its checks are recorded as not run (`no_gpu_within_wait_limit`: no criterion
  on the original, unverified on a candidate, a pair that is not assessed in
  the knockout matrix, which is sent again without them; an owner's delivery
  check that neither passes nor fails nor ends the run of the others, which
  the delivery lists as not run, a gap no tool closes and no repair is asked
  for, as for a check its owner excluded; a test file of the replay that is
  not run while the other files are), the event
  `batch_gpus_not_had` says what the batch asked for and which check declares
  the most. Checks go in batches by the number of GPUs they declare, so one
  that asks for more than a node has costs its neighbours nothing. What a
  job's batches that need GPUs wait in vain adds up, in one launch, to what
  one batch after the probe may wait (ten times `queue_timeout`); a batch that
  asks after that is given up when the queue does not start it within a minute,
  until one of them runs or the job is resumed. A comparison does not send a
  check whose run on the original got no GPU. Only a refusal for want of the
  resource counts ("Requested node configuration is not available", a generic
  resource the partition does not have): any other refusal stops the job as
  it did. Where the checks that got no GPU leave a baseline without a check
  that passed, or without an output check that passed, the capture is not
  kept and the job waits for its owner as it did before. A
  refusal the scheduler states (an invalid account, partition or QOS, a
  limit) is its answer: nothing is asked again, except once for the batch's
  own time where the longer time of an allocation that stays is what it
  refused. Where the message that refuses the longer time also holds words
  that leave the submission open (a site's notice beside it), the batch is
  looked for by its name first, and the next submission asks for the
  batch's own time. What leaves a submission open is a list of the scheduler's words
  for a message that did not get through or that it could not take for the
  moment (and nanolize's own time limit for
  the command); the owner's own names in the request are not read as such
  words where a refusal quotes them. A failure that is on neither list is
  raised at once like a refusal. A scheduler that leaves questions about a batch unanswered
  (`squeue`) is waited for five minutes, by time and not for a number of
  polls. A resumed job cancels what its earlier launch left with the
  scheduler before it sends anything, from a checkpoint and in its freeze
  alike. Options: `workers` (checks at once, each in a
  private copy of the tree; with more than one, a baseline's checks that are compared by their
  cases or their exit status, and its scenario files, run in such copies beside each other, each
  with its repeats and at least twice, and one that passed the same every time in a copy its
  checks left unchanged is settled there, `ran_in` copy and `parallel_safe`; a check that failed,
  varied or ran in a copy that was changed runs in the tree as with one worker, where the
  snapshot after the baseline finds a check that changes the project, and any other output check
  always runs in the tree and is only probed in a copy. Where the baseline has a leaf test
  policy, a check's first run in its copy may take longer than its `light_seconds` and the
  check be light all the same: beside others a
  check that starts processes of its own took five times its time alone, and the first sixteen
  checks of a batch, started at once on a node that had not read the project's files, each
  took 46 s more than in their repeats. Such a check keeps its copy's result and its mark, and
  whether it is light is asked in the cheapest way that answers it: a repeat in the copy that
  ran within the limit shows it (the check then gets the repeats a light check gets, and
  nothing of it runs in the tree); a check that is over the limit in every run of its copy
  runs once more alone, in a private copy with nothing beside it, when the others have ended
  (never in the tree: a candidate runs such a check in a copy only, so what the check leaves
  where it runs would lie in the original's tree and in no candidate's), unless an earlier baseline
  of the job found it heavy alone (a job remembers what a check took alone:
  `check-times-alone.json` in its directory). The
  result names what answered it, `weighed`: `seconds` and `run`, `fastest_repeat_in_copy` or
  `alone_in_copy`; whether the check's knockout is tried is read from that. Its
  `duration_seconds` stays its first run's, from which a batch's time, the knockout matrix's
  expectation and a candidate's timeout are counted. Where the run alone does not pass, or
  shows something else than the first copy showed, the copies settle nothing and the tree is
  asked, in order, as of any check that failed or varied in its copy. The trial of designed files runs in copies by a stricter rule: each
  file with its repeats under other hash seeds in one copy, which is compared whole after it
  (every tracked and every untracked, non-ignored file, listed with the tree's own repository
  named outright, never by what the copy says of its repository), and a file that did not
  pass, repeat the same, stay light or leave its copy as it was runs again in the trial's
  tree, in order, as with one worker; a copy that cannot be made anew after a file changed
  it is not used again. Whether a file is light is not its first run's to say alone: a
  trial's first files start on a node that may not have read the project's files, where a
  first run took 19 to 54 s longer than its repeats. A file whose first run passed and was
  over the limit is run once more where it ran, its copy or the trial's tree, under another
  seed; where that run is within the limit the file is light, gets the repeats a light file
  gets, and its result names the fastest of them (`weighed`, with `run`
  `fastest_repeat_in_copy` or `fastest_repeat_in_tree`) beside its first run's time; where
  it is over the limit too, the file is not light as before. That run is asked for its time
  alone: a file whose next run ended within the limit and did not pass is refused for not
  repeating, and is not told that it is heavy, which no run showed. So a file that is tried alone
  (a batch of one file, one check worker, a file of a compiled language, which never goes
  into a copy) is not refused for the start of the node its batch got. A baseline's check
  that runs in the tree is not asked twice: over the limit there it is heavy after one run. A batch sent to a node asks for the time of a pass through the copies
  only where there can be one:
  more than one worker by this option, or by `cpus` where it is not set. A
  known limit: a copy counts as changed by its monitored files (source, tests, dependencies)
  and the check's frozen inputs alone, so with more than one worker a job's own baseline
  settles in a copy a check that leaves a file of another kind (a note, a log, a data file)
  and no longer notices that file, which with one worker it finds in the job's tree after the
  batch where Git does not ignore the file; nor does a comparison see what a check that passed in a copy left there. And a
  `cp -a` copy is no faithful place to observe a check (what Git shows there, and bytecode
  caches made for the original tree): a
  check that fails or varies in a copy for that runs in the tree as with one worker, which
  costs a baseline time and the check's `parallel_safe` mark, not a wrong record; the other
  way round is not caught: a check that passes and repeats the same in its copy is settled
  as a pass also where it would not pass in the job's tree),
  `partition`, `account`, `qos`, `constraint` (node
  features, for a partition of mixed nodes), `exclude` (node names and ranges as
  the scheduler lists them, such as `node01,node[03-08]`: the nodes no batch goes
  to, for a partition whose kinds of node no feature tells apart; a baseline
  captured on nodes of two CPU models is not kept) and `nodelist` (one node
  name: the node every batch runs on; not a list, since the scheduler puts a job
  on every node of a node list and a batch is one node), `gpu_partition` and
  `gpu_qos` (a partition of its own for the batches that need GPUs, and its
  QOS, the job's `qos` without it: a batch of the job's checks that declare
  `gpus`, a knockout matrix or a trial that holds such a check, and the batch
  that measures benchmark files of device `gpu` are submitted there with the
  job's account and memory and without `constraint` and `nodelist`, which
  describe nodes of the job's own partition. Every other batch goes to
  `partition`: the probe, the batches of checks that declare no GPU and a
  measurement of processor files. Checks are sent by need: a baseline, a
  comparison, a trial and a run of the owner's checks go out as one batch for
  each run of checks that follow each other and are alike in whether they
  declare GPUs, in the order the checks were given, each asking for what its
  own checks declare, so a check that needs no GPU never waits for the GPUs
  of another, and a job in which a few checks need a GPU is not a job of a
  GPU partition. An allocation of that partition takes the batches that go
  there, and no other allocation takes one. The kind of node is kept apart
  for the batches of checks that declare GPUs, with a partition of their own
  or without: they are held to the kind the first one that ran said it was,
  `gpu_node` in `check-executor.json`, never to the probe's, and what an
  observation says of where the checks run is the job's own partition and
  the probe's node, as it was. The probe asks for what a batch of checks
  without GPUs asks for. A batch of that partition asks for no longer than
  it lets a job run, also where the owner's `time_minutes` says more, and
  one that itself needs longer is not sent at all: it is unavailable at once.
  `batch_queued` names the partition the batch was sent to. `gpu_qos`
  without `gpu_partition` is refused. Without `gpu_partition` there is one
  partition, which every batch goes to, each asking for what its checks
  declare: a batch of checks that declare none asks for none, unless the
  owner's `gpus` says that every batch asks for some (a partition of GPU
  nodes that takes no job without a GPU; the trial before a job asks the
  scheduler that once, `gpu_less_batch`). Two things about a request for GPUs
  are the site's, and the owner says them, since nothing asks the scheduler
  what it takes or tries another request by itself. `gpu_request` is the form
  a batch writes it in: `gpus` (`--gpus=N`, the default), `gpus-per-node`
  (`--gpus-per-node=N`) or `gres` (`--gres=gpu:N`), which ask for the same
  devices of a batch's one node; a site may refuse the first and name the
  others. `gpu_minimum` is the fewest GPUs a batch that needs any asks for:
  where every QOS of the partition gives a job whole nodes, a request for
  fewer is refused as against policy, so such a batch asks for the larger of
  what its checks declare and this number, while a check goes on declaring
  the fewest its command runs with (the number a designed file may ask for,
  and the one a message names). Checks that declare no more than it are sent
  in one batch, since each would ask for the same; a batch that needs no GPU
  asks for none. A refusal of the form or of the number is no want of GPUs:
  the job stops for its owner with the scheduler's words, how the request was
  written and the two settings' names. With `gpu_partition` or without, a measurement of benchmark
  files of device `gpu` asks the scheduler for one GPU, whatever `gpus` asks
  for the job's checks, and runs in no allocation that was given more, so
  every performance measurement on a GPU is made with exactly one
  (`gpu_minimum`, where the site gives no job fewer: the node then shows the
  benchmark that many devices). A
  measurement of processor files asks for a GPU where the job is on nodes
  with GPUs: the larger of the owner's `gpus` and one, where the job has one
  partition and any check of the job declares a GPU (in its manifest or among
  the owner's delivery checks), since a partition of GPU nodes, where an owner's `gpus` or checks
  that declare GPUs put the job, may refuse a job that asks for none. One is
  all such a partition needs to be asked for, whatever the most demanding
  check declares, and an allocation of the job's checks that has a GPU may
  take the measurement. The command of a benchmark file declares no GPU
  itself; its benchmark is kept off the devices by its environment. An
  allocation that was started for a measurement and holds GPUs does not stay
  for the job's next batch, whatever `keep_alive` says: it is ended as soon
  as the measurement has answered, because the next measurement is a
  designer round or a candidate away and the GPUs would idle until then;
  only where the measurement's time did not reach every file, which are then
  sent again at once, does it stay, for a minute at most. An allocation of
  the job's checks that took a measurement as its next batch stays as it
  was. Under scope `leaves` no file names a device, a measurement asks
  for the owner's `gpus` alone, and its allocation stays for `keep_alive`,
  all as before),
  `cpus` (without it a
  batch asks for as many CPUs as its checks run at once, and the knockout
  matrix and the checks of the baseline it follows for as many as the matrix
  knocks leaves out at once, the policy's `max_workers`; on the node the
  matrix runs as many leaves at once as the allocation has CPUs, never more
  than `max_workers`), `memory_mb` (the memory a batch asks for, as it is,
  whatever the job runs at once; without it one number for every batch of the
  job, its probe's too: 32768, that is 32 GB, and 4096 for each check where
  the job runs more than eight at once, at most 65536, which is what a job in
  parallel mode asks for its sixteen. An owner who sets more than sixteen at
  once by hand names the memory too where the checks need it. What a job
  runs at once is the most its settings name for any of its batches: its
  `workers`; the policy's `max_workers`, for the knockout matrix and the
  checks of the baseline it follows, as far as the owner's `cpus` let the
  matrix go; and in a job in parallel mode with `widen`, the owner's `cpus`
  where it names no `workers`, since a node then runs as many checks at once
  as it was allocated. In a job without the mode the owner's `cpus` alone
  raise nothing, being a build's processors as well. An allocation that
  stays takes a next batch only where it was given the memory that batch
  asks for. A request
  that names no memory is given the
  partition's default, which may be far more than checks need, and a request
  for that much waits in the queue where a smaller one starts), `gpus`,
  `time_minutes` (a batch asks for at most four hours without it),
  `queue_timeout` (the probe's wait in the queue, 120 s; later batches wait ten
  times as long, and the job does nothing else meanwhile, except that in a job in
  parallel mode with `widen` the designers of a round that still write go on while a
  trial of the round waits. The two waits are
  one setting: a value chosen for a slow probe on a busy cluster, such as
  1800, lets each later batch wait five hours, so choose it by the longest
  wait a later batch is worth, a tenth of that. A job says what becomes of
  a batch that waits in the queue, in events that leave its status and phase
  as they are. `batch_queued`, once the batch has been in the queue for 20
  seconds, or for `queue_timeout` where that is shorter (it then says
  `batch_waits_long` at the same moment), names the scheduler's job, the batch
  (how many checks, the
  knockout matrix, the probe), the minutes, CPUs, memory, GPUs and partition
  it asked for and how long it may wait. `batch_started` says about how long
  after its submission such a batch was seen started: that is what the job
  saw by asking the scheduler every two seconds, not the scheduler's own
  figure. `batch_waits_long`, once for a batch, says that it has waited
  longer than `queue_timeout` and that a later batch may wait up to ten
  times as long by design. A batch that started before it was said to wait
  says nothing, and neither does one that an allocation which stayed took
  without the queue, so a queue that starts batches at once adds nothing to
  the job's record. `batch_sent_again` says that a batch that had asked by
  an expectation ran out of the time it was given and is sent once more for
  the most it may take. It names the minutes the batch was given to run in:
  its claim where a baseline measured every check of it, the time of its
  allocation where it asked by a guess (see below), and no number where an
  allocation that had run earlier batches took it and ended for its time,
  since the job does not know what that one had left. `batch_halved_for_memory`
  says that the scheduler ended a batch for its memory and that the batch is
  sent once more with half the checks at once and the same memory. A job's first baseline
  asks by itself for the
  time its checks' timeouts add up to, twice that for an allocation that
  stays, and a scheduler may start a long request much later than a short
  one. Once a baseline of a controller job measured the checks, the batches of
  its captures and comparisons ask by that: twice what they are expected to
  take and ten minutes, never more than their timeouts add up to; a batch the
  scheduler ends for that time is sent once more for the timeouts' sum, and
  waits in the queue again like any batch, so an estimate that fell short
  costs time. A check no baseline measured (a freshly designed test in the
  trial of a design, every check of a fixed job) is not counted with its
  timeout: it counts with what it took when it passed in an earlier batch of
  the job on a node, or else with what the checks the job has timed typically
  took (their median), with ten seconds at least and never with more than its
  timeout, which still ends the check when it runs. Counted with their
  timeouts, 41 designed tests that ran five minutes claimed 27 hours: the
  trial asked for four hours, and no allocation that waited for the job's
  next batch could take it. Such an expectation is a guess: it decides what
  the batch asks for and whether an allocation that waits takes it, and the
  batch is not ended at it. A batch that runs longer than was guessed runs
  on for what its allocation has, never longer than its timeouts add up to;
  only when the scheduler ends the allocation under it is it sent once more
  for the timeouts' sum. What a job's batches took is kept in its directory
  (`check-times.json`), so a worker that resumes the job knows it as the one
  before did. Only a job that has timed no check yet asks for
  the timeouts' sum, as do delivery checks and performance measurements. A
  knockout matrix asks by measurement
  in every job (what the checks it runs took in the baseline it follows), and
  when that time cut it short it runs once more for what is left of its budget,
  if that is more than it had; the second run only adds to the first.
  `time_minutes` set to what the checks really take can shorten the
  first wait too, and a batch that runs out of it counts as a node that cannot be
  used), `keep_alive` (300 s: the job that ran a batch stays on its
  node that long for the job's next batches, so consecutive batches wait in the
  queue once; it asks for twice its first batch's time, within what its
  partition allows, and for the batch's own when that is refused; a batch that needs
  more time or GPUs than it has gets an allocation of its own; 0 gives every
  batch a job of its own; an allocation that was started for a performance
  measurement and holds GPUs does not stay, whatever this says, see
  `gpu_partition`) and `python`. A job whose `gpus` asks for them for every
  batch never runs its checks on a machine without one: it is paused instead,
  whatever kept its checks from a node. A check may declare the `gpus` it needs; a batch
  asks the scheduler for them. Where the job's checks run on a machine without
  a GPU, the job is paused as its freeze starts, before it created or spent
  anything (so is one whose installation checks or preparation recipes, which
  always run on this machine, declare GPUs it has not): `nanolize job-resume
  --exclude-unrunnable` runs it without those checks (none is a failure: a
  behavior check runs on neither side and is listed under `not_criteria`, a
  delivery check is not run, an installation check leaves installation
  `not_run`, a gap, and a preparation recipe is skipped), and a
  plain resume looks again once a GPU or a compute node can be used. Leaf knockouts run where the checks run, the whole matrix as one batch (on this machine when the node has no git), and so does each measurement of performance acceptance, with all its arms in one batch. Preparation recipes run on
  this machine. `NANOLIZE_CHECK_EXECUTOR=local` keeps every check of a process
  here, and under `auto` a job kept under the temporary directory always runs
  its checks here (so a test run never sends batches to a scheduler).
- Original files an author may read (no option: `--source-reference` of
  earlier versions is refused with the reason). Every author call, the first
  implementation as well as a repair, an optimization and a review, in the
  job's own workspace, an implementation workspace or as a member of a group,
  is lent the original production files of the capabilities it is for (a
  scope's or a request's; the whole selection where it names none), of the
  capabilities those declare as dependencies and of the ancestors of both in
  the capability graph: under `.nanolize-rewrite/reference/`, read-only and
  only while the author runs, with an index beside them
  (`.nanolize-rewrite/reference.json`: the capabilities, the files, what a
  limit cut, how to use them, the objects whose docstring a check runs
  (`docstring_examples`), and the docstrings and string constants that the
  original's own code reads when it runs (`docstrings_read_at_run_time`,
  with the lent files that read them)).
  The author's policy says what they are for: to read where the contract and
  the knowledge leave a behavior, an exact output or an interface open; not
  to be copied (but for those two texts), imported or run. Only what the
  size measurement counts is
  ever lent (no test, document or launcher file), and never a test module
  that a check runs by name, a path of the sealed protected list, a link, or
  a file that agents or other tools obey. A repair that names no capability
  is lent the whole selection with the files of its failed capabilities
  first. At most 400 files and 32 MB a call; what a limit cut is recorded.
  With a capability's source come the resource files beside it: files the
  size measurement counts as configuration (a manual page, a template, a data
  file) in the directory of one of its source files, or below it in folders
  that hold no source of their own; the index lists them apart (`resources`).
  At most 100 of them a call, the first by path: one that stands behind them
  is lent to no call, and a plan's scope check lists it
  (`unreachable_resources`, with `beside`).
  No capability's `paths` can name such a file, and a check may compare it
  byte for byte: the index tells the author to put one that the project does no
  more with than read, print or install it as it is (its implementation, a file the
  job keeps, or a check, whose failure then names it as `missing_file`) into
  its workspace at its path with
  the original's content, unchanged (no candidate holds it otherwise), and to
  write itself one that is compiled, imported or run as part of the
  implementation or that builds the project (the comparison with the original
  reads source files only, so nothing would show a copy of it). Never lent this way: a file at the top of the repository and
  a file under a directory whose name starts with a dot. One kind of file of
  the sealed protected list is lent all the same, and to every call: the
  verifier's build configuration of a project of another ecosystem than Python
  (a Node project's `package.json` and `tsconfig*.json`; not its lock file and
  not its test runner's own configuration). No author writes it and every
  author has to know what it says (the module type, the entry points, the
  compiler's options, the dependencies); the index lists it apart
  (`build_configuration`), and it is handed out only with the bytes the plan
  measured. A group of
  capabilities that is too large for one call is written in parts, one call
  each, and the parts are its original files, divided (`scopes.partition`).
  The files are divided in the order they import each other, a file after the
  files of the group it imports (the plan's `file_imports`), and files that
  import each other in a circle stay in one part where one part can hold them,
  so the call for a part finds what its files import already written where the
  scopes are written by layer; a job in parallel mode writes them in one group or
  two (by layer where its `layers` keeps the layers), and a part that is written
  beside the parts it imports from reads the
  original's version of their files (`unseen`, below). A scope
  holds at most 72,000 tokens of original source. A plan that says how it is
  cut (its `scopes`: the rule's number, the limit, and what its C and C++
  files include, read by the one rule for an include) puts a file into the
  earliest part with room that is written after the parts it imports from
  already, and joins a scope of less than a quarter of the limit to another:
  one of its layer or a later one that nothing waits behind, else an earlier
  scope it builds on or an earlier part of its group. Such a scope may be a
  part of a group with other capabilities whole. A job's later plans state
  the rule and the limit of its first, and a job whose plan states a rule
  this version does not cut by (or a `scopes` without a rule) is refused
  before it takes a step (`execution._require_known_cut`). Such a plan
  reaches a version through the owner's resume that takes a job onto other
  code (`--adopt-runtime`): that resume is refused with nothing of the job
  changed, so the version that made the plan still resumes it, and
  `job_state` answers for such a job as for any other, with the refusal's
  words where its next step would stand wherever that step is read from
  the plan's scopes (a controller job that still writes its first
  implementation, or repairs by scope; `next`: `stop` `UnknownRule` and a
  `reason`). A job
  whose plan carries no
  `file_imports` (it was started by an earlier version) keeps the earlier
  division, in path order and at 45,000 tokens a scope.
  Each such call is lent the whole group's files, since a part is written
  against the others, and the index of the call that writes the part's first
  draft says which of them are its own (`part`: the part's number, how many
  parts there are and its `files`): what those implement is that call's to
  write, the rest another call's. The parts are source files: a resource file
  beside the group is in no part's list, and each part is told that the call
  whose code reads or installs it provides it where the workspace does not
  hold it yet. In a job whose manifest is bound to a
  structure index the index of the lent files also names the original files
  that the lent code of the call's own capabilities refers to and the call
  is not lent (`not_lent`, with the line of each reference and whether the
  job keeps the file) and the names of that code that other kept
  capabilities use (`relied_on`); both are only said, and no further file is
  lent ([what a job says from the index](structure-index.md#what-a-job-says-from-the-index)).
  In a job in parallel mode, which writes all its scopes in one group or
  in two (by layer with `layers`), a first draft that first drafts of
  other scopes are written beside is told in
  its index which lent files meet unseen (`unseen`): the files of its
  scope that files of those scopes import or include, and the files that
  its own import or include of those scopes, whatever its workspace holds
  of them, and of scopes its workspace holds nothing of,
  each author reading the original's version of the other's.
  Each call leaves a
  record in the job directory (`source-reference/`): the capabilities, the
  files with their digests, what a limit cut, how many of the files the
  session opened (`opened`) and how much of the workspace's drafts repeated
  the original when the call ended. `opened` counts the lent files that the
  session's commands and reading tools named to something that shows what a
  file holds: the file's path, a pattern or a directory over it (every file
  under a directory that a search, a copy or a script is given), or a bare
  name after a `cd` into the lent directory. A command that only lists or
  sizes (`ls`, `find` without `-exec`, `wc`, `du`) names none. The two
  built-in runners count it from their own events, and an owner's runner
  leaves it unknown. It is what the session named, not a measurement of what
  it read: too high where a script walks the directory and reads little, too
  low where a file is read by a way that names nothing (a script written
  with a writing tool, a path put together from variables). The delivery's result and report
  say what was lent, call by call (the result's `source_reference`: the
  capabilities and the number of distinct files over all calls, and each call
  with its workspace, mode, scope and counts; ids and counts, no path). The
  main job of a pair that took its draft job's code says the same of that
  job's author calls beside its own (`draft_import`: the draft job, its
  candidate, `author_calls`, `capabilities`, `files` and `calls`), since they
  wrote the delivered code first; the key is there for a draft that was
  imported and for one that was refused with its files kept as the next
  call's drafts, and absent where the import took no draft. The result of a
  job on a bound manifest also says which of its two sources of the
  original's references the job could read (`structure_sources`) and, when
  there are any, the scopes of one dependency layer whose original files
  refer to each other (`scope_references`: scope ids, the layer and counts).
  A result says whether its job had a structure index at all
  (`structure_index`: `bound`, `unbound` or `none`, with the code of a reason;
  absent for a job whose review made no scope check;
  [what a job says from the index](structure-index.md#what-a-job-says-from-the-index)).
- `--carry PATH` (repeatable; also the manifest's `carry` list): original files
  the verifier puts into every candidate unchanged. No author writes them and
  neither side of the size comparison counts them. The data of the review and
  public views names them (the manifest's `carry`, and each one's hash and size
  beside the measured files), bound to that list: a file is carried only when
  the manifest carries it. The pages count such a file as no tokens; they do
  not list the carried files. The same data says how much is carried
  (`carried_files`): the number of files, their bytes and, on the review
  service's page and a run's public page, the tokens the size comparison
  therefore leaves out, counted in the carried files that are text
  (`counted_files`). A carried file goes with its capability: a file that only
  capabilities the selection leaves out own is not carried into that
  selection's candidates and is not delivered (a plan names such files under
  `selection.carry_left_out`; the manifest's own list, and the digest a
  selection is bound to, stay as reviewed). So does a carried file that no
  capability owns as source (an OpenCL kernel, a Cython file, a data file) when
  every capability whose paths hold it is left out; one under no capability's
  paths is carried whatever is selected. The tree of a scope baseline and
  the reduced tree of a trial leave such a file out too, as every candidate
  does: a check that reads it (a table a kept script loads) fails there and
  names the file and its capability, before an author is asked to repair what
  no author can. Such a file is reason enough for the tree, also where the
  capability it leaves with has no source of its own. A plan that was saved before carried
  files followed the selection names no such file: it is recomputed as it was
  saved and its job carries the manifest's whole list, as when it was frozen.
  A capability is carried as a whole when it has a carried file and every
  other source file of it holds nothing (an empty `__init__.py`). The
  review's receipt says how much that is for the selection the review opens
  with (`carried`: `tokens`, `counted_files`, `share_of_source`, `by_reason`
  by the reason of each file: its declared capability's, its own under the
  manifest's `carry_reasons`, else `file_choice` (a file its owner's own list
  names and nothing says more of). A job that keeps files at the end of its
  freeze because nothing here can verify them writes its reason for each
  there (`no_valid_test`, an environment or hardware reason, `needed_by_kept`
  with the cause under `carry_causes`), also where the capability around them
  cannot be declared because it shares a file with code an author writes.
  `by_rule`, `by_choice` and `without_valid_test` also name a capability that
  is kept in part; `for_scope` (where there is any) names the capabilities a
  host carried with `needed_by_scope`: not selected for rewriting, and needed by
  code or a check of what the scope selects, which are neither the owner's named
  paths nor a want of a test; `left_out` where the selection
  leaves carried files out, with their tokens; and `repository_floor_percent`
  and `repository_percent_at_target`: what a delivery reports as
  `repository_size` when nothing is written, and when the rewritten part is
  exactly at the job's target), and the page's data has the same under
  `carried_files.selected`, with each carried file's tokens (`by_file`), each
  declared capability's reason (`reasons`) and each file's own reason
  (`carried.files`) for a page that counts another selection. A review that starts reads the
  tree once by the rule of `carry=auto` (the recipes' declared inputs; at most
  60 seconds) and lists what else could be kept, each group with the paths to
  give under `carry=`, before anything is submitted and also where no `carry=`
  was written: in its receipt (`carry_candidates`) and in the plan its page
  shows. Where the rule gave no answer the review starts all the same, with an
  empty list and `carry_candidates_unavailable` (`time_limit` or `not_read`).
  A view that is published (a public review's gateway, a snapshot) keeps
  `carried_files.selected`, `by_file` and `reasons`, the candidates and the
  capabilities the host left out before the review (`dropped_capabilities`),
  held to its own lists: capability ids, reason codes, numbers and paths of
  the repository, and no note. A delivery's result says why its carried files
  are kept (`carried_files.by_reason`) and names under `carry_candidates` the
  compiled and kernel code of the edition that was not carried, as a
  conversion's report lists it; one event (`carry_candidates`) says so, and
  `carry_candidates_unavailable` says why where the list could not be made. A job whose original holds a
  file that cannot be measured is refused when submitted, naming the files.
  An image, a font, a design file (`.ai`, `.eps`, `.psd`), media or a compiled
  object that is not text is no such file: unchanged it is on neither side of
  the comparison, and it needs no carrying.
- The manifest's `"untested_capabilities"` (the entry option `untested=`): `"keep"`,
  `"rewrite"` or `"drop"`, and `"keep"` where the manifest says nothing. It is what
  becomes of a selected capability that cannot be verified on this machine: kept as
  the original's code, outside the size ratio; rewritten with no test that would
  notice a mistake; or not in this edition. Every cause has a reason and a group
  (`capabilities.REASONS`). What the test environment is to blame for (`environment`:
  a module that does not import, a check that fails or runs no case on the original)
  is always kept, with the advice to repair the environment and run again, unless the
  word is `rewrite`; `hardware` and `no_valid_test` follow the word. A host applies it
  before the review to what its trial shows (the manifest's `carry` and
  `carried_capabilities`, or the selection and `dropped_capabilities`: a review opens
  with the listed capabilities unticked, and a plan refuses an entry whose capability
  is required, is declared carried or owns a file under `carry`), and a job
  applies it once more, before its seal, to what its freeze finds (the job tool
  `settle_untested`). A path under the
  owner's `carry=` is never dropped and never rewritten, a required capability is
  never dropped, and neither is one that something which stays needs (a declared
  dependency, an import, a check of a capability that stays): it stays as the
  original's files (`needed_by_kept`). A host also writes `needed_by_scope` (group
  `chosen`, no test designed) for a capability its scope check's `closing` names and
  that it keeps as the original's instead of selecting it for rewriting. Such a
  capability, while wholly carried, is no leaf that needs a check or a valid test: the
  readiness audit and the leaf coverage list it as exempted (`capabilities.carried_for_scope`),
  and its retained checks still run on every candidate; an output check mapped to it alone
  is no behavior contract of the rewrite. A plan refuses `needed_by_scope` for a required
  capability, and for one that shares a file with a selected capability not itself
  declared carried (carrying it would freeze code the selection rewrites: keep it selected). Kept and dropped capabilities are no gaps of a
  delivery. A manifest of an earlier version that says `"carry"` reads as `"keep"`.
- `--original-overlap on|auto|off|JSON` (default `on`; a JSON file names what
  differs from the defaults, such as
  `{"mode": "on", "max_percent": 40, "max_function_percent": 60, "function_lines": 8, "max_rewrites": 0, "exempt": ["pkg/defaults.py"]}`,
  and is `on` unless it has a `mode`): an author may read the original's
  files, and may know the project by heart besides: it can write the original
  down again, and every check then passes on code nobody rewrote. The
  verifier therefore compares what authors write with the
  original, function by function: the lines of each function body with the
  original's function of the same name at the same path and with every source
  line of the original, whichever finds more, so moving, renaming or inlining
  code changes little (without whitespace, in any order; signatures,
  decorators, imports, comments, docstrings, lines of fewer than eight
  characters and lines that only store a parameter under its name are not
  compared). A file's statements outside its functions are compared the same
  way. One kind of statement is left out of them: a plain assignment at a
  generated file's top level that binds a name to a string literal whose
  value is that of a constant the job's baseline names under
  `docstrings_read_at_run_time` and that a kept capability reads (the author
  is told to copy it unchanged; see "Docstrings the program itself reads").
  The value decides, not the name or the file, since a rewrite need not keep
  the original's layout; a literal of any other value is compared.
  That is a Python file that parses. Any other source file (TypeScript,
  JavaScript, C, C++ or shell, for example, and a Python file that does not
  parse) is compared as one whole: every line of eight characters or more
  (white space not counted) but
  those that begin with `import`, `from`, `#include`, `class`, `def`,
  `async def`, `@` or `//`, so the lines of signatures, type declarations and
  block comments are compared, and none of its functions is counted or listed.
  The author's note, the controller's guide and the tool's description say so.
  - `on`: every author call, the first included, is told in its prompt that
    its files are compared and what the limits are. After each call the
    controller reads the share of that call's files and of all drafts, and the
    author reads it with the functions that repeat the original most and the
    share of comments and docstrings.
  - `auto`: every author call's drafts are measured and nothing is said until,
    as a whole, they repeat the original by more than `max_percent`; one
    function alone turns nothing on. From then on the job is as under `on`.
  - `off`: nothing is compared for the agents.

  By default no save is refused for it (`max_rewrites` 0): every call's drafts
  and every save are measured, the numbers are kept for the owner (each call's
  share in the record of what it was lent, the delivered candidate's in the
  code-quality record and the report), and the limits are the marks a report
  flags. An author is told what its job does with them: here, that files
  above a limit are reported to the owner with the delivery, to write its own
  implementation the first time, and neither to measure the share itself nor
  to go over code that works to lower it (an author that reads of a refusal
  its job never makes spends its call on a number). With `max_rewrites` 1 or
  more its authors are told that such files are sent back, and
  a save of an author's drafts is refused (`reproduces_original`) when the
  files written since the last saved candidate as a whole repeat the original
  by more than `max_percent`, or hold a function of `function_lines` compared
  lines or more that repeats it by more than `max_function_percent`. The
  drafts stay, and the author is told which files it is about and which
  functions to write again (a file that is not Python has none to name). Each
  file that by itself is over a limit is sent back at most `max_rewrites` times: after
  that it becomes part of a candidate whatever it measures, and the delivery's
  code-quality record keeps the numbers for the owner. The rewrite is an
  author call like any other and uses one of the owner's attempts. Nothing is
  refused when the owner's attempts, tokens or time leave no author call for
  it: a job with one attempt delivers what it has. In a job with performance
  acceptance the drafts of the last performance repair the owner allows are
  not sent back either: their rewrite would be one more such repair (in a
  controller job an optimization or another call may still follow, and it
  starts from those drafts). Nor are the drafts of the last behavior repair
  that `--max-behavior-repairs` allows. A merge is judged the same
  way by the drafts it leaves in place (the files it copies were saved
  before). A save or a merge that
  still holds the refused files unchanged, with no author call in between, is
  refused again; restoring a saved candidate is not. When the author call
  after a refusal ends without anything to save and the owner's attempts allow
  no other, a fixed job that has no verified candidate yet takes the drafts
  that were sent back as they are and verifies them like any candidate, so a
  refusal does not leave such a job without a delivery. A job that already has
  a verified candidate delivers that one, as after any refused output, and a
  job that ran out of time or tokens waits for its owner, as it always did.
  A limit that is `null` refuses nothing, and files with fewer than thirty
  compared lines are never judged. `exempt` lists generated files that are not
  compared; configuration files never are, and of a data table only its
  functions. Only whole percentages, counts and the author's own paths and
  function names leave the verifier. A fixed job has the same refusal: its
  author is told the numbers with it. An implementation workspace's drafts are
  judged by themselves when the workspace is saved.
- `--performance on|off|JSON` (default `off`; MCP and Python `performance`:
  `true`, `false` or an object; a JSON file names what differs from the
  defaults, such as `{"tolerance_percent": 30, "max_repairs": 1}`, and is
  `on` unless its `enabled` is false): performance acceptance. The job holds
  the rewritten project to the original's performance as well as to its
  behavior, with the priority behavior, then performance, then size, in
  what the project itself declares about its performance.
  `tolerance_percent` (20; 1 to 500) is how much slower than the original a
  candidate may be on a timed benchmark, `repetitions` (5; 3 to 15) the
  rounds of one measurement and `max_repairs` (2; 0 to 10) the author calls
  spent on performance repair. `scope` says what is measured: `declared`
  (the default) is what the project itself declares about its performance,
  the list `claims`; `leaves` is every selected leaf that owns source of
  its own in a language a benchmark is designed for, what a job measured
  before there was a scope, and the claims are then checked and not kept.
  `max_benchmarks` (20; 1 to 200) is how many
  timed benchmarks a job accepts under `declared`, and `max_claims` (10, or
  `max_benchmarks` where that is less; 1 to `max_benchmarks`) how many
  claims the list may hold. Any other key is refused.

  A claim is `{"id", "source": {"file", "line", "quote"}, "kind", "measures",
  "run", "capability", "device", "claimed_gpus", "command"}`: an id that is unique in
  the list (`a-z`, `0-9`, `-`, at most 40 characters); where it stands, as a
  path inside the repository, a line and the quoted words (ten letters or
  digits at least, or two when the quote is all the words of its line;
  500 characters at most); `kind`
  `statement` (what the README or the documentation claims) or `benchmark`
  (a task of the project's own benchmark code); `measures`, one sentence of
  at most 300 characters on the work that is measured; `run`, optional, at
  most 500 characters on how the project itself runs it; `capability`, the
  id of the leaf that owns the code of the operation that is timed (the
  trainer, the model, the loader; not the script that times it and not a
  helper below it; see below for what is measured); `device`,
  `cpu` or `gpu`; `claimed_gpus`, optional, the number of GPUs the
  project's statement names (the job measures with one); and `command`,
  optional, the id of a command claim of the manifest
  (`performance_commands`) that measures the claim: no benchmark is
  designed for such a claim, whatever its capability is in the job, and it
  ends as that command's numbers do. A claim is one
  workload of the project, not one place that times it: the same operation
  in a README sentence, a benchmark task, an example and a test, with other
  sizes and parameters, or on two devices, is one claim; a statement goes
  into the claim of the benchmark task that measures it, unless the
  documents give it a way of measuring of its own; and where the project's
  benchmark code has more than five tasks there is one claim for each
  capability it measures, which names two or three of the tasks, not one
  for each task. Benchmark code is what a benchmark runner or a command of
  the project runs in order to measure (an asv suite, the functions that
  take pytest-benchmark's fixture, a script the documents or a workflow
  run), wherever it lies; a timing helper inside an ordinary test, the
  timing statements of an example and a sentence that only tells how a
  figure is measured are no claims. A list with more claims than
  `max_claims` is refused, with the advice to merge the claims of one
  workload; a higher `max_claims` is for a user who asked for more claims
  than that, and a setting that is off is not held to the number (no list
  holds more than 200). The texts are kept on one line. `on`, `true` and an
  object without `claims` mean no claim: such a job writes no benchmark,
  measures nothing and says that the project declares no performance.

  A job with performance acceptance on also measures the project's own
  benchmark commands, where the manifest declares some (command claims,
  `performance_commands`, at most 8; `performance_commands.py`). They need no
  test designer and are under either scope; a manifest that declares one is
  never "no performance declared". A command claim is `{"id", "measures",
  "argv", "scripts", "numbers", "memory", "repeats", "gpus", "timeout"}` and
  may name a check's `env`, `env_allowlist`, `network`, `sandbox` and `stdin`:
  `argv` is the project's command; `scripts` (1 to 32 relative paths) are the
  files of the original that are the benchmark, and both sides run the
  original's version of them, whatever a candidate holds at those paths;
  `numbers` (at most 8) are `{"name", "regex" or "json", "direction",
  "tolerance_percent", "max_spread_percent"}`: a number is found by a regular
  expression with exactly one group (its last match in the standard output,
  else in the standard error; the expression is run on one line at a time,
  from the last line back, on the last 2000 characters of a longer line and
  for five seconds at most, so it does not span lines) or by a path of keys
  and indexes (`runs[0].tokens_per_second`) into the JSON the command prints
  (the whole output, or its last line that is a JSON object or array); a run
  that prints more than 4 MiB is read for no number (`output_truncated`), and
  a figure of the candidate that is not positive is no measurement
  (`not_positive`, a failure of that criterion); `direction` is
  `higher` or `lower`, the better figure; `tolerance_percent` is how much
  worse a candidate may be (the owner's `tolerance_percent` where it is left
  out) and `max_spread_percent` how much the original's repeats may differ
  (half the tolerance where it is left out). `memory`, optional, is a
  peak-memory figure taken the same way (`{"regex" or "json",
  "tolerance_percent", "max_spread_percent"}`), a number of its own for which
  lower is better. `repeats` (3; 2 to 10) is how often each side runs the
  command, `gpus` (1; 0 to 64) the GPUs it runs with, on one node, and
  `timeout` (600 seconds; at most 3600) what one run may take. Weights and
  data come from the manifest's `asset_directories`, and each side writes
  cache directories of its own. When the contract is frozen the original is
  run `repeats` times where the comparisons will run, and a number is a
  criterion only when the relative spread of its repeats, (largest -
  smallest) / median, is within its `max_spread_percent`; one that is not is
  reported as not stable enough to be a criterion, with the spread that was
  measured. No leaf is slowed for a command claim. A comparison runs the
  original and the candidate in turns, `repeats` times each, in one batch on
  one machine, and holds the candidate's median against the original's median
  of that batch, in the number's direction. A number the candidate's output
  does not hold, and a command that fails, fail that criterion, and the
  comparison's record keeps the tail of the output. A command claim is
  measured also for a candidate whose full behavior comparison showed no
  failure and left gaps; the record and every view of it then say that the
  behavior was not fully verified, and the designed benchmarks wait for the
  acceptance. Such a record is information: its status is `inconclusive`
  whatever its numbers showed, so it is never an acceptance of the
  candidate's performance (`performance_acceptance` stays `not_established`,
  the gap `performance_not_measured` stands and says what was measured),
  no repair is asked for it, and its gap is one no tool closes, so it holds
  no delivery back by itself. The trial before a job is submitted
  (`check_trial`) runs every command claim of the manifest once, with its
  build, where the job's measurements will run: on the original and, where
  the plan's selection removes source and the trial made that tree, in the
  reduced tree in a candidate's place, with the original's scripts and the
  claim's files written into it. It is the batch a comparison sends, with
  one run of each side and each side for itself (a side that does not build
  or run does not end the other), and it has the claims' own limits (the
  steps' limits of each build, one run's limit on each side, and five
  minutes for the exports): none of the trial's run time, which is the
  checks'. The trial's record says it under `performance_commands`
  (`performance_commands.tried`): for each claim and each side whether it
  `passed` (built, ran, every number found), `failed` with the reason
  (`build_failed`, `command_failed`, `timed_out`, `not_started`,
  `over_limit` with the `limit` it passed, `number_not_found`,
  `output_truncated`) and the tail of the output, or
  was `not_tried` (of a tree that could not be exported: `export_unavailable`
  and, under `error`, the error's kind and words, one line of at most 300
  characters); what the build showed, the run's time, the numbers; and
  for a claim whose original passed what the job will spend on it,
  `freeze_seconds` (the original's build and `repeats` runs) and
  `comparison_seconds` (the build of both sides and `repeats` runs of
  each, by the reduced tree's times where it was tried). The review's
  receipt carries it in brief (`trial.performance_commands`: the outcomes,
  the reasons and the times, no output). So a pattern that finds no
  number, a build that does not pass and a benchmark target that can be
  configured on the original and in no candidate are found before the
  Submit; before, nothing ran a command claim until the job's freeze.
  `performance_commands.run_once` runs one claim once in a tree, for a
  caller that has no plan.

  The original's side is an export of the commit from the trial's copy of
  the checkout, as a job's is one from the original's repository. The copy
  has the Git objects a check may read, of the commit's files those the copy
  holds byte for byte: a file that a checkout writes otherwise than the
  repository keeps it (`text eol=crlf` in `.gitattributes`, a filter) is none
  of them, and the commit could not be exported from that store, so no
  command claim of such a project was tried (`export_unavailable`). When the
  trial's items have run, and before its command claims are measured, the
  copy is given the objects of that one commit whole
  (`check_trial._whole_objects`: packed by Git inside the checkout's
  repository, written into the copy's store, nothing of the history and
  nothing into the checkout). A batch of command claims whose tree cannot be
  exported says what kept it (`export_error` beside its `reason`), in a job
  too: the freeze's row of the claim and a comparison's row keep the words
  (`error`, beside `reason` and `uncompared`).

  A command that is a program the project builds says how it is built
  (all optional; a claim without these fields is measured as it always
  was, and its contract row, its batch's request and its record have none
  of the keys). `build` is one to four steps `{"argv", "timeout", "env",
  "network"}` (a step's `timeout` is 600 seconds unless named), or the word
  `"prepare"`, which takes the job's preparation recipes as the steps
  (`{worktree}` in them is the side's tree; a job without recipes leaves
  such a claim `build_not_configured`). The steps run in order, once, in the
  tree of each side, as checks of the verifier's with the claim's
  environment and the step's own over it: after the tree is exported and
  the original's `scripts` and the claim's `files` are written into it
  (before the tree's commit), and before the first run, on the machine and
  in the batch that measures. So a candidate's side always compiles the
  original's benchmark source, also where the script lies outside the
  selection and the candidate holds nothing at its path. A step keeps the
  network where it runs confined unless it says `"network": false`, as a
  preparation recipe does; a run has none unless the claim says so. Two
  claims of a batch with the same steps are built once in a tree. A
  batch asks for the builds' time beside the runs': the steps' limits for
  a side that was not timed (the original at the freeze, a candidate
  always), and for the original once its build was timed (`build_seconds`
  of the contract row) twice that and a minute, never more than the limits;
  no run's `timeout` counts for a build. `files` are at most 8 files
  `{"path", "content"}` of the verifier's own (64 KiB each), written into
  every side's tree before the build: a build shell for an edition in which
  the project's own benchmark target cannot be configured. A path of the
  original is refused (such a file is a script), the claims of one
  manifest give one path one content, and the contract keeps each file's
  digest: a file that is not the one the contract froze ends the
  comparison (`contract_files_changed`). `{env:NAME}` in an argument of
  `argv` or of a step is replaced, when the process is started, by the
  value of NAME in the claim's `env` (a step's own first), and `{cpus}` by
  the processors the process has (a run's: the claim's `cpus` where it
  names them; a build step's: all the batch has, since a step is not
  confined); the manifest, the contract's check and a
  verification bundle keep the placeholders, and a declaration that names
  a NAME its `env` has not is refused. A bundle states each step as it
  states the claim's command: a program by its name or a path of the
  repository, the values of a step's `env` withheld. `capabilities` names
  the leaves that do the work the command times; the manifest refuses an id
  that is no leaf of it, and the contract row, each benchmark of the claim
  and the record's `commands` row carry the list. A build that does not
  pass is no failed measurement of a number. At the freeze the claim is
  `not_measured` with `build_failed_on_original` and keeps what the build
  showed (`built`: its status `failed`, `timed_out` or `not_started`, the
  step, its exit code, what the steps took, the compiler's places) and the
  tail of the step's output. In a comparison every criterion of the claim
  ends `error` with `build_failed` and keeps the same (`build`); where the
  original's build does not pass in that batch nothing is decided
  (`original_build_failed`). The places are the compiler's error lines
  read as a failed preparation recipe's are (`file:line: error`, `fatal
  error`): the file, a line of it and the compiler's word, never the
  message. `performance_commands.author_places` gives what an author may
  be told of them: the places in files it wrote, with the bytes the
  candidate was built from, and how many more lie in the benchmark's own
  files, which are counted and not named.

  A number may be one the verifier measures itself: `{"name", "measured",
  "tolerance_percent", "max_spread_percent"}` with `measured` one of
  `wall_seconds` (from the start of the command to the end of the last
  process of the run, taken around the run alone), `cpu_seconds` (the
  processor time of every process of the run, also one that nobody waited
  for) and `peak_rss_mib` (the largest resident set of one of them); lower
  is better, and such a number names neither `regex` nor `json`. The
  launcher of such a run waits for every process of it, under the same
  looks, where the command's own process has ended and others are left: a
  tool that leaves its work to a process of its own and ends at once is
  not measured by its first process. The step's time bounds the wait:
  processes that are still there when it is over are ended, and the run
  says `limit_exceeded` with the limit `seconds` (the claim: `over_limit`),
  never a figure. A run that asks for them
  (`_run_process`: the private key `_usage`, the result's `usage`) is
  started through the verifier's launcher (`step_launcher.py`, below),
  which takes the three: what the system counts for a process is counted
  from the process that started it, so a command the verifier started
  itself never read a smaller resident set than the verifier's own. A
  command started from the launcher starts from the launcher's few
  megabytes. So a measured number is there for every
  run that passed, whatever the run printed, and it is frozen, compared
  and recorded as a number that was read from the output is.

  The trees a claim is built in are the batch's own for the built claims
  (`measure_here`: `clean`) and are lent nothing, on either side: an
  export may be asked for without what it is lent
  (`leaf_test_validity.export(..., lend=False)`), so neither the files the
  baseline recorded of the original's preparation nor the native binaries
  a checkout holds by name are in them. The claims without a build are
  measured in trees that are lent what main lends, the original's at the
  freeze too. The original is built first; the paths its build created in
  its tree (two listings of the tree: what the second holds and the first
  did not) are the build's products, and the files and links a
  candidate's tree holds at those paths are removed before its build. A
  file the tree held before the build is no product, however the build
  wrote into it (a stamped header, a lock file): it stays as the candidate
  has it. Before that, once for the candidate's tree, every file that is a
  compiled product by its first bytes (`compiled_kind`: ELF, an `ar`
  archive, Mach-O, PE and COFF, WebAssembly, a class file, a jar, Python
  byte code, a precompiled header of GCC or Clang, LLVM bitcode) is
  removed unless the original's tree, as it was exported, held the same
  bytes at that path (`_held`, `_swept`: a bounded read of each file's
  start, no link followed, ended by the batch's own deadline, which then
  measures nothing of the claim). The candidate's build says how many
  files went and of which kinds (`products_removed`,
  `products_removed_kinds`), and names up to
  `performance_commands.MAX_REMOVED_LISTED` of them with why each went
  (`products_removed_files`: `at_a_path_the_build_creates`,
  `compiled_file`). A candidate that cheats nothing can lose a file so (a
  header the original's build generates and the candidate keeps as source,
  a compiled file it brings as data at another path), and its build or
  run then fails only where it is measured. So a criterion of the claim
  that did not pass keeps the files (`removed_files`, `removed_count`:
  `_taken_out`), the comparison's tool puts on it the ones the candidate's
  author wrote (`removed_told`: `job_tools.verify._built_told`, by
  `performance_commands.author_removed`), and the author's finding names
  them, each field checked (`removed_before_build`, `removed_more`:
  `performance_evidence._removed_told`); the tool's answer names no file.
  A row whose original's build created nothing
  the claim runs in its tree says `build_left_nothing`, at the freeze and
  in the trial before Submit: such a build writes outside its tree, where
  no side's tree is its own. A comparison measures the command claims in
  trees without the contract's designed performance files
  (`performance.compare` hands the batch their paths as
  `original["without"]`, and `measure_here` removes them from every arm
  before its commit): the freeze measured each claim before any designer
  had run, and a project's own benchmark command that takes every file of
  a directory would else meet them on the original's side alone.
  What is read of a failed step's output is bounded
  (`performance_commands.diagnosis`): the first 4 MiB of the output and
  the last 4 MiB (`_run_process` keeps the end of a stream for a run that
  asks for it), at most 5000 error lines and five seconds, what was found
  of a name remembered; a reading that was ended says `places_cut`. For the
  owner the record keeps, beside the end of the output, the lines that hold
  an error (`error_lines`: the first with the three lines behind it, then
  the others, twenty at most): a parallel build prints thousands of
  characters behind the compiler's error. Beside
  the places it counts the lines in which a linker says that a name is not
  defined (`undefined_references`: the count, never the name), since a
  linker names no line of a file and the usual failure of a candidate that
  dropped what only the benchmark calls is one. An author is told the
  count with the places. What those fields say is a prompt entry of its
  own (`author.feedback.performance.build`), given wherever a listed
  finding is of a build that did not pass, a designed benchmark's of a
  compiled language too; how a command's finding is read is another
  (`author.feedback.performance.commands`), given only where a finding is
  of a command claim, and the guidance of every other call names no
  result of a command. A build that several claims of a
  batch share is built once in a tree and counts once in what the batch
  asks a node for (`performance_commands.batch_seconds`: by the steps
  without their names). A file of the verifier's own may not be named `.`,
  and writing one refuses a path that names or leaves the tree before
  anything is written.

  Three things make such numbers steadier. `cpus` (1 to 1024, optional)
  confines every run of the claim, on every side, to the same processors:
  N of those the measuring process may use, set as the affinity
  of the process that is started (`verification._run_process`: the thread
  that starts it is confined for the start, so the process and whatever it
  starts never run elsewhere; the verifier's thread gets its processors
  back). They are the measurement's own for as long as its runs last
  (`performance_commands.processors`): the lowest N that no other
  measurement of the account holds on the machine, each held by a lock
  on a file of its number in a directory of the account's in the system's
  temporary directory, which the kernel gives back when the holder ends.
  Before, two measurements that shared an allocation (the two jobs of a
  local pair, a trial beside a job) each took the first N and ran on the
  same processors at half their speed. Where too few are free a
  measurement waits, holding none, for as long as its batch can spare
  beside its runs (at most two minutes). One that still has too few then
  holds the free ones as its own and takes what is missing from the
  others, first those no measurement shares yet (it ran on the first N
  before, which were the ones another measurement held, while free ones
  idled, and the holder was not told); its runs' records then say
  `cpus_shared`, and so does the claim's row of the comparison. On each
  processor it takes so it leaves a mark beside the lock's file
  (`N.shared`, locked shared while it runs there, one byte longer for
  each such measurement), which a holder's runs read when they are over
  (`performance_commands.contended`): the runs of both say
  `cpus_contended`, and so do their rows. A processor whose holder ended
  while such a measurement still runs on it is not free, and the next
  holder of a processor clears its mark. A criterion that reads `slower`
  while a run of its claim says `cpus_contended` decides nothing
  (`too_noisy`, with `cpus_contended`: `_disturbed`); every other outcome
  stands, and so does a criterion of runs that only may have been shared
  (a place without locks). A batch of a scheduler has processors of
  its own and finds them free. A batch that measures command claims asks
  the scheduler for no fewer processors than the most one of them declares
  (`SlurmExecutor._cpus`), and `{cpus}` is then that number; a run's record
  says to how many processors it was confined (`cpus`) and, where the
  place had fewer than the claim names, how many it asked for
  (`cpus_asked`; `cpus_had` on the claim's row). A build step is not
  confined, and its `{cpus}` is what the batch has. A claim with a `build`
  is compared in three arms: the batch
  exports the original twice and builds it in both trees, the three
  programs run in turns (another one first in every repeat), and the
  candidate's median is held against the better of the two builds'
  (`held_against`: `original` or `original_again`). What the worse of the
  two builds' medians is worse than the better by is `noise_percent`,
  whichever was built first; where it exceeds the
  number's tolerance the allowed difference is `performance.WIDEN` times
  the noise, rounded up, and the benchmark says `widened`, as a designed
  benchmark file's does; an allowed difference above
  `performance.MAX_ALLOWED_PERCENT` decides nothing (`too_noisy`), as do
  repeats of either build that are not steady, and a
  second build that fails or prints no number leaves the criterion
  `original_failed`. (Held against the first build, with the noise read
  from the first to the second, a first build that was the slower one
  gave a candidate a slower original and a wider allowance at once.) A
  claim without a build, and every freeze, has the
  arms it had. From five repeats on, the spread of a number's repeats is
  taken without the one farthest from their median (the median is of all
  of them, and the record says `spread_without_farthest`): at the freeze,
  where it decides whether the number is a criterion, and in a comparison,
  where it decides whether the original was steady. Fewer than five
  repeats are read as before. A batch asks for the time of three arms for
  such a claim (the original's build and runs twice), and the trial before
  a job says the same of what a comparison will take; the trial itself
  builds the original once.

  Every build step and every run of a command claim, and the run of a
  designed benchmark file, is a step under limits
  (`verification.limited`, `_run_process`); a check without `_limits` is
  started as it always was and nothing of it is counted. Such a step is
  started through a launcher (`step_launcher.py`): the verifier's own
  interpreter, isolated from the tree and from the step's environment,
  with the launcher's text, which it reads from a descriptor (the command
  line holds none of it). What the launcher found goes to the verifier
  as one record over a pair of sockets. The step's command runs as the
  same account, so the record is guarded three ways: a socket cannot be
  opened through `/proc` as a pipe can; the launcher makes itself
  unreadable to the account's other processes before it starts the
  command (`PR_SET_DUMPABLE`: its descriptors and its memory); and the
  verifier takes one whole record (its last line `done`, every fact once)
  only of a launcher that it saw end by itself, with the exit status that
  record says (`_launcher_said`, `_own_exit`). A step whose launcher left
  no such record did not pass, whatever was read and whatever status the
  launcher ended with. The launcher starts the command as its child
  and makes itself the process that the step's orphans are handed to, so
  every process of the step is its descendant whatever that process did
  to its session, its parent or its environment. It looks at them every
  two seconds, and once more when the command has ended with processes
  left: their number, each thread counted, and the memory they hold, as
  a batch's control group counts what they map (what is resident and no
  page of a file; a page several of them share once: each process's own
  figures first, and only where their sum passes the allowance each
  process's proportional share; a process whose share cannot be read
  counts with its own figures, which is nothing for one that has ended
  and was not waited for yet). More than three quarters of
  its limit of processes (4096 unless the claim's `limits` says), or more
  memory than nine tenths of what the measuring process may use
  (`pair.memory_gb`: the least of the machine's memory, of the limits of
  the control group the process is in and of every group above it, in
  either version, and of what a scheduler gave the batch the process runs
  in) or than the claim's `limits` says, ends the step:
  every process of it is stopped and killed, and its result says
  `limit_exceeded` with the `limit` it passed (`kind` `processes`,
  `memory` or `seconds`, what was `allowed` and what was `seen`). When
  any such step ends, the launcher waits a short while for processes that
  still hold the step's output (a run whose figures are asked for: for
  every process of it, above) and ends whatever is left; a step that left
  nothing is ended without a look at the machine's processes. A step that
  runs out of its time is ended by its launcher too, which the verifier
  asks for the end before it removes the step's process group; where the
  command itself had ended by then and only what it left was still there,
  the launcher says so, and a step without figures ends as its command
  did, as a plain check does. A file in the memory file system
  (`/dev/shm`) that a step wrote and does not map is not counted. Of a
  step that did not pass, the result names what is new there and the
  account's (`memory_files_left`); where the verifier ended the step (its
  time, a limit, an interruption), the files among them that the step's
  processes held open or mapped when the launcher ended them are removed
  (`memory_files_removed`), since such a step never reached a clean-up of
  its own. Beside the
  launcher the command is started behind a limit of processes: the
  account's processes on the machine now and four times the step's own
  number more, 512 at least (the form `compiled.common.limited` starts a
  program with, whatever shell `/bin/sh` is). That limit is the
  account's, since the kernel has no other for a process that may not
  make a control group, so it leaves room for what other jobs of the
  account start meanwhile; it is what stops a program that only starts
  processes, before a look could count them. No limit of the kernel's
  holds the memory: a program that takes it faster than the look meets
  the batch's own limit first. Where a launcher was killed outright, the
  verifier ends what it can still find of the step: the processes of the
  launcher's session, those that carry the step's word in their
  environment, and their descendants, looked for before the launcher's
  group is removed. A run that was ended so leaves the claim
  `not_measured` with `over_limit` at the freeze and fails the criterion
  as `error` with `over_limit` in a comparison; a build step ended so is a
  build that did not pass, with the status `over_limit`. No control group
  is made: where this was written none could be, so that way is not
  taken and was never tried.

  The list is written by the host agent, not by the job. The candidates for
  it come from `nanolize discover-performance-claims` (MCP
  `discover_performance_claims`; `performance_discovery.py`), which reads
  the files Git tracks and imports and executes nothing: lines of README
  files and of documentation that compare speeds, name a measure
  (throughput, latency, overhead, a benchmark) or give a number with a unit;
  files and directories whose names say benchmark, perf, speed or timing
  or start with profile; the configuration of asv; functions named `benchmark_*` or
  `bench_*`; classes of asv's form; uses of pytest-benchmark, timeit and
  pyperf; and the lines of CI and task configuration that name one of
  these. Python is the one language that is parsed. The source files of
  other languages (C and C++, Rust, Go, Java, Kotlin, C#, JavaScript and
  TypeScript, shell) are read line by line against a table of idioms
  (`benchmark_idioms.json`: for each way of writing a benchmark the files it
  stands in, byte strings of which a file must hold one before its lines
  are read, the pattern of a line, the reason, and the group that is the
  task's name): the macros of Google Benchmark and of Catch2, nanobench,
  `QBENCHMARK`, `#[bench]`, criterion, divan, iai-callgrind,
  `func BenchmarkXxx(b *testing.B)` and `b.Run`, JMH's `@Benchmark`,
  BenchmarkDotNet's `[Benchmark]`, and the `bench(...)` of vitest, tinybench,
  mitata and Deno. Where the name stands below the line (the function
  under an annotation), it is looked for in the next lines, as far as the
  idiom reaches and no further than the next such annotation. Two idioms
  are hints for projects that write their own timing loops, both for C
  and C++: a function named `bench*`, and a line of a program's usage text,
  or one that reads its arguments, with a mode or an option such as `perf`
  or `--bench`, or with a short option whose words say benchmark (at most
  three lines of a file, and the reason says how many there are). The build
  is read the same way for what it names: a target, a test, an option and a
  directory of CMake (also in the files of the build that Git tracks below
  `build/`, where nothing else is read), a script of `package.json` (the
  file is read as JSON where it parses, whatever its layout), a benchmark
  target and a benchmark framework of Cargo, a Gradle and a Maven build
  (one line of a `pom.xml`), and one line of each shell script: the first
  that starts a program, a script or a tool's task named for measuring
  (`./bin/llama-bench`, `python scripts/bench.py`, `make bench`), with the
  file of the automation that runs the script. These files are opened
  after the documents, the
  configuration and the Python files: first those whose path is named for
  measuring and the scripts that the automation names, then those of and
  below the tests, then the rest. "perf" is a word for measuring only where
  no other word starts with it (not in perform or perfect); a workflow's
  `runs-on` line is no task; a file of the build is no document, whatever
  its suffix; and in a directory named for measuring, pages and tables of
  data (`.html`, `.csv`, `.json`: results or inputs) are counted apart from
  the code in the directory's one line. Each candidate has its file, its
  line, its kind, a
  reason and the line's text or the function's name; one that a file's
  content gave says its `idiom`, and its `task` where the line names it, and
  the summary counts the files read by language. The list is bounded
  (files read, a
  file's size, candidates of a file and of a kind, the time, which is asked
  before a file is opened and while one is read by its lines) and says what
  it cut; under the bound of a kind what the table of idioms gave takes the
  places that the names, the documents, Python's forms and the task
  configuration leave, and a warning of its own says how many of it are not
  listed; no link is followed, and a name that would lead out of the
  repository is not opened. A reason also says where a candidate stands: a
  line under a heading on performance, a line in a block of code or of
  example output (a README's progress lines; the document's form, Markdown
  or reStructuredText, says which marks it has, so a line of tildes under a
  heading is no fence), benchmark code in an example, or in a test file.
  "In a test file" is said only of a timing helper inside an ordinary
  test: a directory named for measuring says what is below it, a file of
  or below the tests that a document or the automation names in a line
  that speaks of measuring is "named in" that file (a path is read from the
  document's own directory first, so a sub-project's README names the files
  of its own tree), and nothing is said of
  one that holds pytest-benchmark's fixture or marker or that is a script
  named for measuring. Where a file has more candidates than are listed for
  one file, the lines under its headings on performance are listed first,
  then its other sentences, last those of code and example output. Where
  the bound of a kind cuts, one warning names the file the list ends in,
  how many of its candidates are listed and the files after it, and the
  documents whose path is named for measuring stand before the others as
  near to the root. Documentation that is written as docstrings is not
  looked at. Its warnings also say where a file that gave a
  candidate differs from the commit (what is read is the working tree, and
  a claim is held against the commit), where Git tracks nothing below the
  directory, and where Git could not be asked. With `--output FILE` (MCP
  `output`) the whole list is written to a new `.json` file outside the
  whole repository that holds the directory, or under its `.nanolize`
  directory, and the answer holds the
  counts, the warnings and the file's path in place of the candidates.

  When the review starts, every claim is held against what is reviewed
  (`performance_claims.require`), and those that do not hold are refused
  in one refusal, each fault on a line with the claim's id (ten of them,
  and how many more); none is dropped or corrected. Its file must be a regular
  file of the reviewed commit (read from Git's objects, so a link leads
  nowhere) of at most 2 MiB, whose content the clone holds (nothing is
  fetched for a partial clone, and the refusal says so), and hold the quoted
  words within five lines of
  the claim's line, both read with runs of whitespace as one space. The
  words are looked for as the file has them and then in the file without
  what marks a link or an emphasis in Markdown and reStructuredText (a
  link's target and its brackets; stars, underscores and backquotes at the
  edges of words):
  a quote may leave those marks out, all of them, and is itself taken as it
  was given, so a link target the file does not have is not found. It must
  stand where whole words are, not inside one; a quote of fewer than ten
  letters or digits must be all the words of its line or lines (a list's
  mark or number, a table's bars and a heading's signs are no words). The
  refusal says which of these it is: the words are not in the file, they
  stand inside a longer word, they start at other lines, the quote is
  short. Its capability must be an id of the plan (the refusal names the
  plan's ids), and a `command` it names must be the id of a command claim
  the manifest declares (the refusal names those); no more is
  asked of it when the review starts. A claim that names a command is
  measured by that command. Any other claim is measured only where its
  capability is a selected leaf that owns source of its own in a language
  a benchmark is designed for: a
  benchmark becomes a criterion by slowing what a leaf alone owns. A
  claim on a branch that only groups leaves, on a capability the selection
  leaves out or on a leaf without such source is not moved to a leaf under
  it; it is reported as not measured, with the reason (for example
  `capability_not_selected`, `capability_groups_others`,
  `language_without_designed_benchmark`). How each claim will be measured
  is said before a job is submitted (`performance_claims.ways`, which asks
  `leaf_test_design.claim_targets` as the job's freeze step will): the
  answer of the tool that starts the review lists, for the selection the
  review opens with, each claim's `way` (`designed` with the `language`,
  `command` with the `command`, `none` with the `reason` and its
  `reason_class`) and one sentence (`performance_claims` of the receipt),
  and the page ends each claim's line with that sentence. A submission
  plans the selection it is given, which need not be the one the review
  opened with: its answer has the same rows for that selection, the job
  keeps them (`performance-ways.json`) and holds every claim's way to
  them, and where they differ from the receipt's one of the job's first
  events says so (`performance_ways_differ`). What the job itself does to
  a claim's capability afterwards (it leaves it out because nothing can
  verify it here, it keeps it as the original's) changes the claim's
  reason and never its way: such a claim is owed. Two answers rest on
  more than the owner's word. `kept_as_original` is said of a capability
  the job keeps whole only where the plan shows that its code reaches
  nothing an author writes (`leaf_test_design.kept_reach`): the manifest
  declares no such dependency of it (its own `depends_on` and that of the
  groups above it) and a source that reads its files shows none, the
  plan's import table for Python, TypeScript and JavaScript files or the
  bound structure index's references for a capability it holds one of;
  where neither can say, the capability is asked as any other leaf. And
  a capability that would excuse a claim is held against the claim's own
  source file where the plan knows it (a file of a capability, or one
  whose imports the table lists): a claim whose file belongs to or
  imports another capability's written code, and not the one it names,
  reads `capability_questioned` and is owed; where the plan knows nothing
  of the file the row says that the capability is the owner's word
  (`capability_checked` false). What a benchmark calls beyond what its
  file imports is not read. The selection
  page lists the claims among its
  planning notes, each with its quoted words, file and line, what is
  measured and the device, beside an estimate of how often a benchmark file
  is run; with no claim it says that nothing will be measured. The page
  does not edit the list: the owner tells the agent that started the
  review, which starts it again with another one. Under `off`, and
  when the option is not given, nothing of it is done and nothing is
  reported: the job's configuration has no key for it, no agent reads a
  sentence about it, and no record, result or page holds a field. The option
  is the review's: every job of the review has it, and a selection cannot
  change it.

  It needs what writes and what starts the benchmarks. The review is refused
  when leaf test validation or its design is off (`--check-validation` with
  `design` true, the default): the benchmarks are written by the test
  designers. A job is refused when it is submitted, whatever its manifest,
  while the designers have no runner (the job's runner is not codex and
  `check_validation` names no `runner_argv`) and, unless it has benchmark
  targets and all of them are leaves of C/C++, Rust or Go, while nothing
  says how to run one designed file (the selection retains no pytest check
  and `check_validation` has no `test_template`) or while that command does
  not start a Python interpreter (`python -m pytest ...`), as for scenario
  files. The benchmark files of such leaves are built and run by their
  language's toolkit, which needs no such command.
  Started all the same, such a job would end with nothing measured.
  Both are asked only where a benchmark is to be written: the command
  where a benchmark file is started through it (a Python leaf's, and a
  JavaScript or TypeScript leaf's that is not asked with a command of its
  own), and its Python interpreter for a Python leaf alone; a benchmark of
  a C/C++, Rust or Go leaf is built and run by its language's toolkit. A
  review whose
  project declares no performance starts wherever one without the option
  does, with the design off as well: no benchmark is written for it. And a
  job is submitted, whatever its designers lack, when it asks them for no
  benchmark: its project declares no performance, or none of its claims
  names a capability that can carry a benchmark in the selection (a claim
  that needs a GPU counts as one that can: whether a GPU can be had is
  known only when the job runs). Nothing the designers could be given
  would make such a job measure anything; it reports each claim as not
  measured with its reason. A review with claims still needs the design
  on, since which of them can be measured is known only with the
  selection. Under scope `leaves` both are asked of every job, the command
  with the same exception for a job whose targets are all compiled leaves.

  What is designed, how it is measured and what that leaves open is under
  "Performance benchmarks" above. What the job does with it:

  - Each candidate's verification gains one step, `compare_performance`,
    after the installation check. Only a
    candidate whose behavior is accepted is measured. The count checks have
    no step of their own: every full behavior comparison runs them, and
    `compare_performance` reads what they showed from the full comparison
    of the same code.
  - A behavior-accepted candidate on which a criterion failed gets a
    performance repair before any optimization: a `repair` call whose author
    is told what was measured ("A performance repair" under
    [What a repair is told](#what-a-repair-is-told)). A performance repair
    is scheduled only after `compare_performance` measured such a candidate.
    Before that, a behavior repair whose comparison showed count criteria
    failing is told those too and stays a behavior repair.
  - Three kinds of author call after the first implementation are counted
    apart: behavior and delivery repairs (`repair_attempts`, at most
    `--max-behavior-repairs`, 6 by default), performance repairs
    (`performance_repair_attempts`, at
    most `max_repairs`) and optimizations (`optimization_attempts`, at most
    `--max-optimization-attempts`, 2 by default). An explicit
    `--max-attempts` counts all of them. Each repair request of a
    `run_workspace_agents` batch is one repair of its kind (two workspaces
    that each repair are two); a group given to `run_parallel_agents` is
    one, however many authors it has.
  - Two more restores of the remembered accepted candidate. An optimization
    on which a benchmark does worse than on the remembered candidate is
    undone: one that fails where the remembered candidate did not, or a
    failing one that is slower still by more than its allowed difference
    (so "it failed already" does not let an optimization slow a slower
    candidate further). A benchmark for which the remembered candidate's
    comparison has no number (a count, an error, or one it left
    inconclusive) is not compared this way: no optimization is undone for
    it, also where the code really got slower on it. The next optimization is
    told which benchmarks, by id
    (`repair_strategy.reverted_performance`). A performance repair that
    breaks behavior is undone and stays counted: behavior is never given up
    for speed. The remembered candidate is chosen by performance before
    size: one whose comparison passed replaces one whose comparison did not,
    whatever their sizes, and an accepted performance repair becomes the
    remembered candidate as an accepted optimization does, so the undoing of
    a later repair returns to the candidate before it, also when that
    repair did worse on one benchmark while it repaired another: nothing
    undoes a repair for what it traded.
  - When the repairs are spent and criteria still fail, that is no stop and
    no failure. The job goes on as one without the option would: its
    controller may still call for the optimizations the owner allowed (each undone
    by the rule above when it makes a benchmark worse), and the delivery says
    that the performance was not preserved.

  A delivery whose comparison passed has no gap of performance. One whose
  criteria failed has the gap `performance_not_preserved`. One whose comparison
  did not pass and in which no criterion failed has the gap
  `performance_not_measured` where
  something should have been measured (a claim the design or a trial left
  without a criterion, one whose criterion the comparison did not decide, a
  job that measures its leaves), and no gap where every claim is not
  applicable (its capability is not in the edition, or is kept as the
  original's) or cannot be measured as the plan showed before the job was
  submitted (`performance_evidence.gap`; `docs/job-tools.md` has the table).
  A controller job's acceptance report lists the gap
  with its detail, and a fixed job's summary says it in words. Its `status`
  says how the comparison ended: `failed` (criteria ran slower than allowed, exceeded a
  bound, raised or timed out), `inconclusive` (the measurement decided
  nothing about a criterion: noise, the job's time, an export, a count check
  that no behavior comparison of the code ran),
  `no_criteria` (the design produced none) or `not_measured`, with the
  reason. Neither gap is ever a failure. A delivery whose only shortfall it is
  ends `completed_with_gaps`, not `delivered_with_failures` and not `failed`,
  and with `--publish-remote` the branch is not pushed
  (`blocked_performance`). The result of a job with the option holds
  `performance`, numbers and status words only: that status, which gap of
  performance the delivery has (`gap`: its name, or null for none), the tolerance
  and the rounds; how many benchmarks the contract has, how many are
  criteria and why the others are none; the leaves with and without a
  criterion; the repairs used and allowed; the optimizations undone for
  performance; and, when the delivered candidate was measured, how many
  criteria passed, ran slower, raised, timed out or stayed inconclusive, for
  how many the allowed difference was widened, for how many the processor
  time decided and not the seconds that passed, the largest difference, where
  it was measured and each selected capability's criteria by how they ended.
  `rewrite_progress` gains `performance_acceptance` (`passed`;
  `not_preserved`, the comparison failed; `not_established`, it decided
  nothing or there is none; `not_applicable`, the same where nothing of
  what the project declares was owed a measurement, so that the delivery
  has no gap of performance (a word of the job that measures, never of the
  draft job of a pair); or `not_declared`, the project declares no
  performance),
  `performance_repair_attempts` and `max_performance_repairs`.

  In a controller job this order is the repair policy's advice and one more
  paragraph of the controller's guide. As with behavior over size, no tool
  refuses an optimize call on a candidate whose benchmarks fail; a
  performance repair beyond `max_repairs` is refused. Only a job with the
  option has the tool `compare_performance`: the controller of any other job
  is not shown it and may not call it.

  It costs model calls and machine time. At freeze the designers of the
  selected leaves are also asked for performance files, one session more for
  each leaf that has its valid tests, and the review page's estimate before
  Submit says for how many leaves. At freeze and for every behavior-accepted
  candidate each benchmark file runs in three arms for every round, and once
  more over for a file with a benchmark that looked slower. Each count file
  is one more check of the baseline's capture and of every behavior
  comparison. The time a job
  keeps back to verify and deliver its final candidate includes the
  measurement: one and a half times what its latest one took and, until it
  has measured a candidate, one and a half times what validating the
  benchmarks took at freeze.
- `--known-unstable-check NAME` (repeatable; `nanolize job-unstable` while a job
  exists): a check that both failed and passed on the same candidate is then
  listed instead of blocking acceptance. Undeclared, such a check is the gap
  `unstable_observations`, which running it again does not clear. In a job
  nobody attends (`controller_policy` `owner_attends` false) no owner will
  declare it, so the gap is not closable there and holds no delivery back: the
  controller's guide has the agent give the check at most one more repair,
  whose instructions say that it is intermittent, and then restore the best
  candidate and deliver it itself (`deliver` with its default `require`).
  Only the guide asks for this: no tool counts that repair, the advice goes on
  naming a behavior repair while the check fails, a delivery that requires
  `best_reachable` (a delegation's) is held by the failed comparison, and what
  ends the repairs in the code is the limit on behavior repairs. Where the newest full comparison of the delivered
  code passed, the delivery lists the gap (`completed_with_gaps` when nothing
  failed); where the check failed in it, the delivery is
  `delivered_with_failures` and lists the check.
  A check the original itself fails, or
  does not run the same way twice, needs no declaration: it never was an oracle,
  so it is no criterion for any candidate. The comparison and the delivery's
  result list it under `not_criteria` with why, a candidate is accepted on the
  other checks, and a capability left without any criterion stays unverified.
  One thing more is asked of the original where its candidates will run in
  another tree, which is the freeze of a job that keeps the original in a
  worktree of its own (every job but a fixed one): each passing output check
  that is no scenario check runs once more in a private copy of the tree at
  another path, also with one check worker. A check that prints something
  else there is asked again before anything is said of it: with several
  workers once more in a copy, alone (the first run was made beside the other
  checks' runs, and what differed may be what they share: a port, a cache),
  and then once more in the tree. One that alone prints what the tree
  printed is left alone; one whose new run in the tree no longer prints what
  its first run printed varies from run to run (`unstable_baseline_output`:
  an output that holds the time); only one that still differs alone, while
  the tree prints what it printed first, is reported as
  `tree_dependent_output` (its output names the tree it runs in, or differs
  with the place), with the streams that differed (stdout, stderr). An
  output that depends on what a later check of the batch leaves in the tree
  comes out the same way as one that holds the time: the tree's further run
  finds what the first runs did not, and the check is
  `unstable_baseline_output`, although on main, where a candidate's checks
  run in the same order in a fresh worktree, it compared. A
  candidate runs in another tree, so a comparison leaves such a check
  unverified with that reason, never regressed, where its output differs from
  the original's by nothing but the tree. What that is depends on what the
  original itself showed, in a copy whose path is exactly as long as the path
  of the tree the job's candidate is compared in (its candidate worktree; the
  copy's directory is named to fit). Where the copy's output reads as the
  tree's once the tree's path stands where the copy's stood (the path the run
  was made in, as given and as resolved, and addresses; the exact path, not
  whatever reads as one, so `-I<tree>/include`, a tree under a directory with
  a space and a path in a URL are covered, and a change inside any other path
  stays a difference), a candidate's output is read the same way: the
  original's tree is put where the candidate printed its own, and the
  original's output is left as it was printed. A value on the line beside the
  path, another file's name, a line more or less, a made-up word where the
  path belongs remain and are a regression, and only what does not remain is
  unverified. Where the original's own outputs differ by more (the tree's
  base name, a listing in directory order, and, since the copy is as long as
  a candidate's tree, a column padded to a least width, a line wrapped at 80
  columns or a list that a pretty printer breaks), nothing a candidate prints
  in those streams could be held against it: the stream decides, the check is
  unverified whatever it prints there, and no repair is asked. So it is where
  no copy of that length could be made (the directory the copies lie in has a
  longer path already), and in any tree whose path has another length than
  the look was made for: the scope baseline's tree, a fork's worktree until
  the fork has captured for itself. The mark on the check's result says how
  the look was made (`look`: the length of the copy's path and of the
  candidate's, and whether the one was as long as the other), and the
  capture's event counts the two cases apart: the checks whose outputs really
  differ by more than the path, and those that could not be looked at, of
  which nothing on those streams is compared in that job until its temporary
  directory has a shorter path or its own directory a longer one. An
  unverified check is listed under `not_criteria` and judged by its exit
  code and its cases, which are compared as any check's, and a stream the
  original printed the same in both trees is always compared. The stream
  decides as well where an output was not kept whole: it was cut, or the
  record is a portable bundle, which holds digests and the streams alone and
  whose baseline is always read as one made elsewhere. What a repair is told
  of such a check's first difference is shown with `<tree>` where each side
  printed its own tree, so no author is shown the path of the original's
  worktree, and the author's text says what the token stands for; the
  comparison itself never reads it. Nothing is
  normalised: the digests are those of what the check printed, and an output
  that is the original's byte for byte passes.
  Where no copy could be made (a file the account cannot read, no room) or
  the check ended otherwise in its copy than in the tree, the question is
  not asked, the check's result says so (`tree_not_asked`) and the job says
  it in an event. A fixed job asks none of this: its one
  worktree holds the original and then the candidate, so the path is the same
  on both sides, no copy is made for it and such a check is the oracle it
  always was. Nor does a capture by hand (`nanolize baseline`,
  `scope-baseline`): its checkout is edited and verified in place. And a
  comparison made in the tree its baseline was captured in reads no such mark
  at all: there another path is the program's doing.
  The delivery report is held to the rule by which the job accepts a candidate
  on its comparison, asked of the same record: it is made for a job that
  accepted its candidate beside such a check, shows the check with the result
  it had (never as a pass) and says that it is no criterion and why. A report
  that states behavior acceptance of a comparison its job would not accept is
  refused: no check that is a criterion, a criterion that did not pass or was
  not observed on the original, a frozen input that changed, a failed
  installation. That the original fails a check, or could not run it here, is
  read from the check's run on the original alone; that the original did not
  pass it the same way twice is read from the baseline's record of its
  stability, from the baseline's issues that name the check and from the
  comparison's `not_criteria` list, in which a record that dropped the
  stability keeps it; that its output differs with the tree is read the same
  way, from the baseline's mark on the check's result, the baseline's issue
  and that list. That rule is asked of a record that carries what the
  job judged by: its plan, and each retained check's runs on the original and
  on the candidate. A page that is already public carries neither (the report
  site's page and a public preview hold only what is published) and can be
  previewed again: it is held to the statuses it publishes, every retained
  check passed, with the checks it marks as no criterion set aside as the job
  set them aside. The mark counts only beside a status a comparison leaves
  such a check in: `preexisting_failure` or `fixed_baseline_failure` for a
  check the original itself fails, `unverified` for one it did not pass the
  same way twice, could not run here, or is judged by its exit status alone.
  Beside any other status the check is read as one without a mark, so a check
  that regressed, failed or did not run refuses a page that states behavior
  acceptance, marked or not. On a page the mark on the check is what is read,
  by this rule and by what is published of it again; a list of what is no
  criterion is the comparison's and is not read on a page. A private record
  that lacks its plan or a run is read like such a page, by its statuses
  alone. And a record is published as accepted only when the page it becomes
  would be: what is published can be previewed again, with the marks it was
  accepted by.
  The baseline's record of a check that was repeated keeps every repeated run
  (`stability.repeats`, in order; `stability.repeat` is the last one): how it
  ended, the digests of its output and, where it showed something else than
  the first run, what differed (`differs`: `status`, `exit_code`, `cases`
  and, for an output check, `stdout` and `stderr`) and up to 20 cases whose
  status was another one (`changed_cases`; `omitted_changed_cases` counts
  the rest). A check that ran pass, fail, pass therefore shows the run that
  failed, although its last run is the same as its first. Where the repeated
  runs took other hash seeds (the trial of designed files),
  `stability.hash_seeds` lists the seed of each; a record without it
  repeated the first run under its seed.
  A job whose every retained check the original fails still stops before
  authoring.
- `--max-behavior-repairs N|off` (default 6; 0 to 20; `off` sets no limit, as
  does `max_behavior_repairs="off"` in the MCP tool, whose null is the default,
  and `None` in Python): how many behavior repairs a job
  may spend. Each job of a pair counts its own (a draft job that repairs, in
  parallel mode, spends its own, and the main job has the whole limit after
  the import), so such a run may make twice as many; of the owner's limits
  only the token limit (`--max-total-tokens`) counts the two jobs together.
  Counted are the author calls of the repair role that are no
  performance repair, for failed behavior checks and for the owner's delivery
  checks (the job's `repair_attempts`): a `run_agent` repair call is one, each
  repair request of a `run_workspace_agents` batch is one and a group given to
  `run_parallel_agents` is one; a request of role `implement`, an optimization
  and a performance repair are not counted. At the limit a further such call
  is refused with the numbers (a batch that needs more than are left is
  refused whole), and repair stops (`repair_limit_reached`): as on any stop, an
  unaccepted candidate gives way to the saved accepted candidate, else to the
  candidate with the fewest failures, which is restored, verified again and
  delivered, as `delivered_with_failures` with the failed checks listed when
  it still fails. `--max-attempts`, the stall rule, the controller's rounds,
  the job's time limit and the performance repairs' `max_repairs` hold beside
  it. The job's configuration keeps the key only when its owner names another
  number than the default; a job that does not name it, as one made before the
  setting, has the default. Two limits: a fixed job made before the setting
  that is resumed inside a repair it had already adopted runs that one repair
  although it is over the limit, and the decision on its candidate stops
  repair; and the run page shows the stop and its reason, but neither the
  limit nor how many repairs are left (a controller's context has both, as
  `job.max_behavior_repairs` and `budget.behavior_repairs_left`); the run page
  does not list count checks apart either, and the one-line entry of the
  skill has no option for this limit (a job started there has the default). Two more,
  about when a failed comparison is written off at the limit (see
  job-tools.md, Acceptance): a saved candidate whose newest full comparison
  was made under another contract (a diagnostic selection, or before an
  authorization added checks) may show fewer failing items than the current
  one and then keeps the failure closable, so a delegation's delivery is held
  until the agent restores and compares that candidate or delivers with
  `require: any`; and a workspace batch or a group that ended without
  returning and does not say what its authors left (one that raised before an
  author started, one whose worker was lost) holds such a delivery the same
  way until the job makes another candidate.
- `--max-total-tokens N`: once the job's authors and controller report having
  used this many tokens, no further author is called and the controller is not
  asked again. An accepted candidate is delivered; without one the job is paused
  (see above) until its owner adds tokens or asks for the best candidate.

For Python packages, supply explicit build/install/business smoke commands as
shown in [the manual's installation section](manual.md#8-verify-a-fresh-installation).
Each attempt uses a fresh environment and binds its evidence to the candidate.
A failed installation blocks publication and participates in repair when an
explicit attempt cap permits additional delivery-repair attempts.
Missing installation configuration leaves delivery `completed_with_gaps` and the
candidate branch local, even when `--publish-remote` is configured. Dependency and
build-file changes remain visible for review; installed behavior checks cannot
establish compatibility in every environment. Other languages need explicit
owner-supplied build/runtime checks; the Python adapter does not infer them.

No result is pushed by default. `--publish-remote origin` authorizes publication
to that existing remote only as allowed by the task and after successful delivery
checks, including installation and the token target. nanolize never merges branches.
An unmet target preserves candidate work and evidence; it does not trigger more
feature removal. Use job status, cancel, resume and cleanup commands to inspect
or continue matching checkpoints.

## Interpret the report

- **Scope:** identify every selected and explicitly removed capability. The graph
  is a reviewed description, not proof of complete repository understanding.
- **Behavior:** show original comparisons that passed, failed, were skipped or
  could not run, including public-interface changes and environment assumptions.
- **Installation:** identify whether a fresh installed candidate was checked and
  which artifact/revision that evidence belongs to.
- **Performance:** only for a job with performance acceptance on. Show how many
  designed benchmarks were criteria and how many selected leaves have none, how
  the criteria came out against the original on the delivered candidate, for
  how many the allowed difference was widened for noise, where it was measured
  and how many performance repairs were used. A passed comparison covers those
  workloads, in that batch, on that machine. `performance_not_preserved` and
  `performance_not_measured` are gaps, never failures, and a delivery none
  of whose claims was owed a measurement has neither: the report says that
  each claim is listed with its reason. The report of a job without the option says nothing
  about performance, which is no claim that it was preserved.
- **Size:** show source tokens, configuration tokens, their sum, the frozen
  tokenizer, target percentage and actual candidate result. LOC is informational;
  incomplete token inventories cannot satisfy the budget.
- **Input separation:** record what the author was given (the contract, the
  knowledge package and, call by call, the original source files it was lent,
  how many a limit cut and how many its session opened; "not available" where
  the runner cannot say) and distinguish
  that workflow property from any separately configured OS isolation. The report
  says once, for the whole delivery, that the author could read the source of
  every checked capability: a passing check shows that behavior was kept, not
  that it was written without sight of the original. It shows how much of the
  delivered code repeats the original, with 40% of the whole and 60% of a
  function of 8 compared lines or more as marking thresholds. Record the
  private knowledge package identity and unresolved contracts without publishing
  its private contents.

Token counts are a measurement, not a quality score or a measured agent-task cost. Deleting tests, minifying
formatting, encoding source as data or delegating to an installed original package
does not establish a smaller independent implementation. Preserve provenance,
resource and installation checks so a smaller checkout cannot quietly run the
original implementation elsewhere.
