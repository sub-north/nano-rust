# Plan capabilities with the structure index

The structure index records, for the source files its tool parses, their symbols with
their lines and the edges between them: imports, calls, instantiations, references, inheritance and
decorators, each with the way it was resolved. nanolize builds it with a pinned
release of codegraph, which it downloads and runs itself: you run no command for it,
and a `codegraph` of your own is never used. The index is structure, not
capabilities. It proposes no groups; you write the capability manifest, and binding
then attaches to that manifest what the index knows about the capabilities' files.
Building parses the source without importing or running it; neither step calls a
model, and nothing in the index is taken as an instruction.

## Build the index

1. Select a committed, stable original revision in an independent worktree. Prepare
   any characterization or retained-scope adapted checks before committing it.
   Leave the caller's other changes untouched.
2. Call `build_code_index(path, state_root, allow_execution=True)`. That one call
   gets the pinned tool into nanolize's own tools directory when it is not there
   yet (one archive, checked against a hash fixed in nanolize's code, then unpacked;
   no installer runs), copies the repository at its commit to a local disk, builds
   the index of the copy and keeps it in the state root (`<state_root>/code-index/`),
   which no session of a job can read. Nothing is written into the repository or the
   home directory except nanolize's own cache. If your client gives up on the call
   before it answers, call it again: the work goes on in the server, and the next
   call waits for it. `nanolize code-index` does the same from a shell that may
   write `~/.cache` and use the network; in a conversation whose shell is sandboxed
   it cannot, so call the tool there. The command ends with exit status 1 where the
   tool answers `status="unavailable"`: that is the answer of step 3 and no failure
   of the command. `prepare_codegraph(allow_execution=True)`
   (`nanolize codegraph-prepare`) only installs, for a machine that will lose its
   network later.
3. When the answer is `status="unavailable"`, plan from static evidence and say
   that no structure index was used, with the answer's `reason`. One reason is worth
   a second call first: after `source_not_clean`, where `detail` names a file your own
   run left in the checkout (a cache, a report of a test run), remove that file and
   call again, as the answer's `next_step` says; any other file is the user's. One
   kind of difference has to be cleared before you go on at all: `source_reason`
   `source_untracked` for a file of the user's (no test, in no commit, ignored by no
   rule). No job starts beside such a file, with an index or without, so the user
   commits it, removes it or has Git ignore it, and you call again. Pass on what else
   an answer says: the `warnings` of a ready one and the `detail` of an unavailable
   one. Never get or run
   the tool another way: no `codegraph` of the `PATH`, no package manager, none of
   the tool's own subcommands. Its installer (the `install` subcommand) edits
   agents' configuration, and its server, daemon and watch modes keep processes
   running; nanolize calls none of them, and neither do you.
4. Read the receipt of a `ready` answer before you write the manifest:
   `registrations` lists the modules that run registration-like calls when they are
   imported, and `not_indexed` the files of the checkout the index holds no node for
   (documents, data, configuration, languages the tool does not parse).

## Write the manifest

Inspect project promises, implementations, callers, entrypoints, configurations,
shared resources and tests, and author the manifest as
[capability planning](capabilities.md) describes. This is the host agent's work
within the task, not an extra human approval gate.

- Define user-facing functional capabilities and groups yourself. Directories,
  files and symbols are evidence, not capabilities and not individual pruning
  switches.
- Explicitly supply source `paths`, required core, `depends_on` and checks. Map
  every production source file before execution. Unmapped source remains
  protected, and shared physical files count once. Rewritten behavior stays
  required even when the new implementation merges or replaces shared files.
- Do not make a module of `registrations` optional before you have asked who looks
  up by name what it registers: kept code finds a registered name only while the
  registering module is still imported.
- That the index shows no relation between two capabilities proves no
  independence. The index does not see configuration files, names fetched from a
  registry by a string, code imported through a project's own import hooks or the
  link between Python and a compiled extension, and it holds no node for the files
  of `not_indexed`.
- Map checks from original tests and actual workflows. Executable argv lists come
  only from the manifest you author, never from names or text found in the index.
  Prepare mixed-check adaptations before original capture; retain their original
  checks separately with `role=adapted`, `adapts` and explicit `test_nodes`.
- Include installation, resource loading, runtime registration and entrypoint
  checks where relevant. Empty checks allow planning but block baseline capture
  and Submit execution.

## Check the scope before you convert

Plan the manifest once as a draft, with the scope you mean to submit:
`plan_capabilities(path, manifest_path=..., plan_output=..., state_root=...)`
(`nanolize plan PATH --capabilities FILE --output FILE --state-root DIR`). With
`state_root` the plan's scope check reads the stored index; without one, or with no
index, it is made from nanolize's own import table alone (`index` then says `none`,
and `without_index` names the classes that are missing or have less). The answer
carries the check as `scope_check`, and with `state_root` the whole report is
written into that state directory (`scope_check.path` names the file, under
`scope-checks/`), where the sessions of a job cannot read it; without one it is written
nowhere, and `scope_check.not_written` says so. It says what the kept part
of the selection still asks of what the selection leaves out:

- `kept_uses_removed`: a kept file uses a file that only removed capabilities own.
  Keep that capability, declare the dependency or move the file (`closing` beside the
  classes names every capability to keep at once, as the `locked` of a plan). It is the one
  class a Submit can be refused for, beside a manifest that could be bound and is
  not (`bind_missing`). A finding marked `guarded` is left as it is: its import
  stands under `if TYPE_CHECKING:` or in a `try` that catches the failed import,
  and no Submit is refused for it.
- `init_imports_removed_module` with `runs_at_import`: a kept package's
  `__init__.py` imports a removed module whole. `runs_at_import` lists what a
  removed module executes when it is imported, for every kept file that imports
  one, whole, by a star or by names (`form`). Where kept code or kept tests look
  up what those calls register, keep the module's capability or declare the
  dependency.
- `undeclared_dependencies`: kept capabilities that reference each other without
  `depends_on`. An author is lent the files of declared dependencies only, and a
  dependency is part of every selection that keeps its source: declare one where
  the source's author has to read the target's files, not for a pair marked
  `init_only` (a re-export in an `__init__.py`) and not both ways for a pair
  marked `mutual`.
- `unreachable_resources`: configuration and data files no route brings into a
  candidate. Add the ones kept code or kept tests name (`named_by`) to the
  manifest's `carry`.
- `init_reexports_removed` lists the names a kept package's `__init__.py` takes
  from a removed module: they leave the package with their capability, and
  `runs_at_import` says what the module runs when it is imported. `hints` are
  for information: references matched by a name or a guessed type; some are
  wrong, and they never decide anything.

Correct the manifest now: nothing is converted, bound or reviewed yet. Plan again,
again with `state_root`, after the bind, and report the classes and counts of that
second check with the plan.

## Bind the manifest

Convert the manifest to an external contract and commit the recovered test files
first (`propose_contract`): the conversion still changes the manifest, and a bind
made before it would no longer fit. Then call `bind_understanding(path,
manifest_path, output_path, state_root)` / `nanolize bind-understanding`, before
the plan that is reviewed (`plan_capabilities`, again with `state_root`).

- The bound manifest is the same manifest (capabilities, carried files, interfaces
  and checks untouched) plus one block: for each capability its files, how many of
  them the index covers and their symbols; for each ordered pair of capabilities
  the relations between their files, as counts by kind.
- Only fact relations enter the manifest: edges the tool resolved through an import
  or a file path (an include of C or C++ only where it names a file beside the
  including one, or the one file whose path ends with it and is no standard
  header's). Everything it inferred from a qualified name, a matching name or
  an object's type is a hint. Hints, the file and line of every relation, the
  declared dependencies that no relation supports and the related pairs that
  declare none are written to a private binding report beside the index. Read it;
  never hand it on.
- A relation is one observation, not a decision: it establishes no complete runtime
  dependency closure, no meaningful test coverage, no importance and no permission
  to delete. `depends_on` stays what you declare.
- The index is current while every file it lists that is no test has the content
  it was built from: a commit of test files alone leaves it current. When source changed,
  build the index again and bind again. Never edit a bound manifest: when its
  capabilities or their paths have to change, change the manifest you bound and
  bind it again, to a new output name.
- An answer `status="unbound"` is not a failure. A bound manifest's source check
  refuses a folder in which a submodule is checked out, with files a filter rewrites or with
  untracked files; go on with the unbound manifest and say so. Every reason lets
  you go on so but `source_untracked`: no job starts beside a file that is no test,
  is in no commit and that no rule ignores, bound or unbound, so that file is
  cleared first and the manifest bound again. A file your own run left you remove;
  any other is the user's to commit, remove or have Git ignore (the three ways the
  answer's `next_step` names). Nor does an answer let you go on whose
  `next_step` says that a review of the checkout is refused for the same reason
  (`source_incomplete`: a link that leaves the repository, a tracked file that is gone,
  more files than a snapshot holds; `source_submodule`; `source_not_committed`; a link
  that leads nowhere): the user is told what `detail` names.

Plan, review and submit the bound manifest. Present its HTML relationship Graph and
left-to-right Tree toggle even for a percentage-only request. See the
[structure index guide](../../../docs/structure-index.md).

The private knowledge of a job takes the bound manifest's fact relations as typed
structural evidence, without copying original symbols, paths or implementations
into the authoring package. It does not invent missing interfaces or defaults. Use
`build_agent_knowledge` or `knowledge-build` with declarative enrichment to supply
reviewed behavior; the human graph remains a projection for scope selection. Bind
that knowledge to both source and capability semantics, and rebuild after
meaningful changes. See [the knowledge workflow](../../../docs/agent-knowledge.md).

## Independently rewrite and verify

The usable core and its dependencies start selected; the editable All features preset selects everything. The user may explicitly exclude optional
functionality; the size target only sets the final implementation target
relative to the entire original source and configuration token inventory. It never chooses a smaller
scope automatically. An owner-configured live review serves its Submit page on
this machine alone by default (`public=False`, `127.0.0.1`); with `public=True`
it publishes a public Submit page without ChatGPT sign-in. Explicit static
exports remain export-only. The public service only accepts selection within its
fixed contract.

The understanding/verifier role may read the original implementation. A fresh
author receives the selected functional contract and its private knowledge
package in an empty implementation workspace. Do not pass source-reading history, original tests, the index, its
binding report or implementation excerpts taken from them to that author. Follow
[graph-guided rewriting](graph-rewrite.md).

Freeze usable original checks before implementation, and keep the source binding,
selected scope, tests and baseline fixed through all repairs. Live jobs and
standalone verification/report entrypoints default to repairing completed
behavioral failures and rerunning all retained checks within their time and
optional attempt limits. Explicit `auto_repair=False` disables standalone repair;
missing semantic or frozen context blocks repair rather than inventing authority. Unrun or inconclusive checks stay unverified.
Do not change frozen expectations, retire more features or recapture candidate
outputs to manufacture a pass. Report measured source size, selected behavior,
installation evidence and missing coverage separately from graph completeness.

For core selection, `required` means a permanent foundation, never a temporary full-scope request. Review composite entrypoints by user workflow (for example, inference versus training CLI), preserving real dependencies without forcing unrelated commands to remain. `--scope all` explicitly retains the full feature set; changing the code target never changes scope. Only retained behavior is accepted and repaired.
