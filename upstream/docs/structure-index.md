# The structure index

nanolize builds a structure index of the original repository: which files hold
which symbols, at which lines, and what imports, calls, instantiates, references
and extends what. The index is built by a pinned release of
[codegraph](https://github.com/colbymchenry/codegraph), which nanolize downloads
and runs itself. Nobody types a command of that tool: not the user, and not the
agent that hosts a run.

The index is structure, not capabilities. The host agent still writes the
capability manifest from the repository's promises, its source, callers and
tests. Binding then attaches to that manifest what the index knows about the
capabilities' files, and the selection page draws it. nanolize owns scope
selection, combined source/configuration token budgets, rewriting by a fresh
author, frozen original checks, installation checks and repair; none of them
takes an instruction from the index.

In a run, the entry option `index=on|off|require` (default `on`) decides whether
stage 01 builds and binds an index. A run that cannot have one goes on without
it and says so: the host agent in its stage summary and in its final summary,
the scope check of every plan and of the review's receipt (`index`,
`without_index`), the selection page, and the job itself in what it delivers:
`structure_index` in the result of its delivery and one sentence of its report
site ([What the pages show](#what-the-pages-show)); `index=require` stops stage 01
instead, and `index=off` builds none. One cause is not gone on from: a file in the
folder that is no test, is in no commit and that no rule ignores is cleared
first, because no job starts beside it ([Bind a manifest](#bind-a-manifest)).
Before a job is submitted,
[the scope check](#the-scope-check) compares the selection with the import
table and the index.

## Prepare the pinned tool

The structure index is built by codegraph, a separate program that nanolize neither
ships nor imports. Installing nanolize installs nothing of it. nanolize installs
one release for itself, codegraph 1.6.4, the first time an index is built (an
index of that release names extraction version 29 as what built it). You can do
it beforehand, for a machine that will be without network later:

```bash
nanolize codegraph-prepare --allow-execution --json
```

(MCP: `prepare_codegraph(allow_execution=True)`. A run needs no call of it:
`build_code_index` installs the bundle when it is missing.)

What is installed is one archive: the platform package of that release, which
holds the tool and a Node.js of its own. There is one for each of `linux-x64`,
`linux-arm64`, `darwin-x64` and `darwin-arm64`; the package names and the
registry's sha512 of each archive are `nanolize.codegraph_tool.PACKAGES`. The
archive (about 66 MB) is fetched from the npm registry with Python's own HTTP
client, so neither npm nor a Node.js of the machine is needed, and its sha512 is
compared with the pinned one before anything is unpacked. It is unpacked member
by member into `~/.cache/nanolize/tools/codegraph-<version>-<platform>` (an
absolute `XDG_CACHE_HOME` is followed): about 310 MB in 1,641 files. Every run of
the account shares it, and a home directory that two kinds of machine share holds
a bundle for each. A later call finds the installation and returns the same
receipt with `installed_now: false`. One whose record names another archive, or
that lost its command, its `node`, its program or its `package.json`, is
replaced; other files are not looked at again (a bundle damaged elsewhere shows
when an index is built, as `bundle_does_not_start` or `index_failed`: remove its
directory and call again).

What a build starts is whatever lies in the bundle's directory, so that
directory and the tools directory must be the account's own, and nobody else may
be able to write them. nanolize makes them so when it creates them, whatever the
account's file mask is. One that is there already and belongs to another
account, or that its group or others can write (a cache that a group shares, a
directory made by hand under a mask that leaves it open), is refused with
`tools_directory_not_private`: nothing is installed into it, and a bundle that
lies there is neither read nor started nor replaced. The directories above the
tools directory are not looked at, and nanolize creates those with the account's
own mask.

| Argument | Meaning |
| --- | --- |
| `--allow-execution` (`allow_execution=True`) | Required: the command uses the network and writes about 310 MB under the cache directory. |
| `--archive FILE` | The platform package's archive as a file on this machine, for a machine that does not reach the registry. It is checked against the same sha512 as a download, so it can only be the pinned archive. There is no such argument of the MCP tool. |
| `--timeout S` (`timeout`) | Seconds for the wait for the lock, the download and the unpacking together: 600 by default, 3600 at most. |

Two settings belong to the owner of the machine and are read from the
environment of the process that installs (the shell of the command; for a tool
call, the environment the MCP server was started with). A host agent cannot pass
them as arguments:

- `NPM_CONFIG_REGISTRY`: a mirror of the npm registry (an `http` or `https`
  address). The archive is fetched from the same path below it. A login in the
  address (`https://name:password@mirror/`) is sent to that host as HTTP basic
  authentication, not to a host it redirects to, and is never part of an
  address in a receipt or an answer.
- `NANOLIZE_CODEGRAPH_ARCHIVE`: the archive as a local file, as `--archive FILE`.

Neither is trusted: whatever they deliver must have the pinned sha512. The proxy
variables of the environment (`HTTPS_PROXY` and the like) are honoured.

A ready receipt (exit status 0) holds `version`, `extraction_version`,
`platform`, `directory`, `integrity` (the sha512 that was checked), `source`
(where the archive came from, without any login of a mirror's address), `files`,
`bytes` and `tree_sha256`. That last one is a digest of what was unpacked, kept
for whoever looks into a bundle that misbehaves: it is a record for diagnosis,
and no later call compares the bundle with it. The directory keeps
the same receipt as `nanolize-tool.json`. It names no program to run: nobody but
`build_code_index` starts the bundle.

A bundle that cannot be installed is an answer, not a failure of nanolize: the
receipt says `status: unavailable` with a `reason`, and a run goes on without
the structure index and says so. The command then ends with exit status 1,
because what it was asked for is not there; over MCP the answer is an ordinary
result, no tool error. Only a call without `--allow-execution` or with
a malformed argument is refused (exit status 2; a tool error over MCP). If the
client of a tool call gives up before the answer, call again: the installation
goes on in the server, and the next call waits for it and returns its result.

| Reason | What happened |
| --- | --- |
| `platform_unsupported` | No bundle is pinned for this system and processor (Windows, other processors). |
| `download_failed` | The registry, the mirror or the proxy did not deliver the archive: no network, an address that does not answer, an HTTP error, a download that ended before the length its answer announced (`detail` has both numbers), a local archive that cannot be read, a mirror setting that is no `http(s)` address. `detail` holds the error's words. A machine without a route to the registry gets this answer within seconds. A name lookup that hangs is the resolver's to end: neither the 15 seconds of a connection nor `--timeout` bound it. |
| `download_timed_out` | The connection or a read did not answer for 15 seconds, or the download and the unpacking outlasted `--timeout`. |
| `integrity_mismatch` | What arrived is not the pinned archive (another release, a local file that was cut, a download that was cut where its answer announced no length, a page of a proxy, a release that was replaced in the registry). Nothing was unpacked. |
| `archive_unsafe` | The archive holds something that is no plain file or directory below `package/` (a link, a device, an absolute or `..` name, a name twice), more than 10,000 files or more than 1 GB, or cannot be read as an archive. Nothing of it stays. |
| `bundle_incomplete` | The unpacked package is not the platform package, or lacks its command, its `node` or its program. |
| `version_mismatch` | The unpacked package says another version than the pinned one. |
| `lock_unavailable` | The cache (for an installation) or the state directory (for a build) is on a filesystem without file locks, or another call held the lock for the whole timeout. |
| `tools_directory_unwritable` | The cache directory cannot be created or written (a full quota, a read-only home directory). |
| `tools_directory_in_repository` | The cache directory lies inside a Git checkout, and nothing is installed into a repository. Point `XDG_CACHE_HOME` outside it. |
| `tools_directory_in_agent_directory` | The cache directory lies inside a directory that every sandbox hides: an agent's configuration directory (`~/.claude`, `CLAUDE_CONFIG_DIR`, `~/.codex`, `CODEX_HOME`) or a place of the account's logins. A bundle there could not be run confined. Point `XDG_CACHE_HOME` outside it. |
| `tools_directory_not_private` | The tools directory, or the bundle's directory in it, belongs to another account, or its group or others can write it. `detail` says what to do and then names the directory, with its mode where it is your own. If it is yours, close it (`chmod go-w` on that directory) or remove it, and call again; if it is not, or it lies on a file system that shows every directory as writable by all, point `XDG_CACHE_HOME` at a directory of your own. |

What the command never does:

- It never starts the bundle, not even for its version: the version is read from
  the package's `package.json`. No installer of the package runs, and the bundle's
  `install`, `upgrade`, `serve`, `daemon` and `telemetry` subcommands are never
  called by anything in nanolize; no command line with them can be built
  (`tests/test_codegraph_tool.py` holds that).
- It never uses a `codegraph` command of your own, on the `PATH` or elsewhere: an
  index differs from one tool version to the next, and an installation of your
  own may have a daemon, hooks and telemetry configured.
- It writes nothing outside the tools directory: nothing on the `PATH`, in a
  repository or in an assistant's directory.
- It takes no version, package name, address or directory from its caller.

`nanolize reset` works on one repository and leaves the tools directory alone. A
version that no call used for thirty days is removed when another one is
prepared, and so are the Graphify environments that earlier releases of nanolize
kept in the same directory (`graphify-<version>`); `rm -rf
~/.cache/nanolize/tools` removes them all. What a killed installation left
beside them (`.codegraph-staging-*`) is removed by a later call once it is an
hour old.

Two lock files can lie in the tools directory. `codegraph.lock` is the one an
installation holds, and a build while it looks for the bundle. `graphify.lock`
is the lock of the earlier releases that installed Graphify there: a release
that still uses Graphify may run beside this one, so this one takes that lock,
without waiting for it, at the moment it removes one of those environments and
at no other time. Where another process holds it, the environment stays for a
later call.

Known limits of the installation:

- A home directory that is itself a Git checkout (dotfiles kept in Git) makes
  every installation `tools_directory_in_repository`, also where that repository
  ignores the cache. Point `XDG_CACHE_HOME` outside it.
- A reused bundle is known by its receipt and four of its files. Its other files
  are not compared with anything (see `tree_sha256` above).

The four archives are pinned alike, by the registry's digests. The bundle of this
pin was started on all four platforms, and on real projects on one of them:

| Platform | Was the pinned bundle run there? |
| --- | --- |
| `linux-arm64` | Yes: the installation, and builds of the index on real projects. |
| `linux-x64` | By the manually started check of the pinned tool: a job of the repository's CI that somebody starts by hand (`.github/workflows/codegraph-check.yml`). It downloads the pinned archive and runs the check script below; no commit starts it. It was started once for this pin, on a hosted machine, and passed. No real project was indexed there. |
| `darwin-arm64`, `darwin-x64` | By the same check, once on each for this pin, on hosted machines; both passed. macOS has no sandbox for the tool, so it ran with the prepared environment alone (the receipt says `environment`). No real project was indexed on macOS. |

So run the check script before the first use of a platform on which the bundle
was not run, as well as before the pin moves to a new release, on each platform
whose archive is listed: `python scripts/verify_codegraph_integration.py --output
/path/to/new-directory` (with `--archive FILE` on a machine that does not reach
the registry) builds the index of
`examples/structure_index/project` with the real tool and must print `"status":
"passed"`: the index equals the recorded one (`examples/structure_index/index.jsonl`),
two builds are equal, the build with the tool's fallback parser is equal, the
repository and the home directory are untouched, and a changed source file makes
the stored index stale. To move the pin, then change `VERSION`, `EXTRACTION_VERSION` and
`PACKAGES` in `src/nanolize/codegraph_tool.py` and the numbers in this page,
record the index again when it changed, and run `tests/test_codegraph_tool.py`,
which holds this page to the constants.

## Build the index

```bash
nanolize code-index /path/to/repository --state-root /path/to/state --allow-execution --json
```

(MCP: `build_code_index(path, state_root, allow_execution=True)`; the run skill
calls it once, in stage 01.) One call does everything, and nanolize runs the
tool itself. **Nobody types a codegraph command**: not the host agent, not you,
and no page of this documentation shows one.

| Argument | Meaning |
| --- | --- |
| `path` | The checkout. Its files that are no tests must be the commit's, byte for byte, as for a manifest's source. |
| `--state-root DIR` (`state_root`) | The run's state directory, outside the repository: the one the run page and the review are given. |
| `--allow-execution` (`allow_execution=True`) | Required: a program that is not nanolize's is run, and the bundle is installed first when it is missing. |
| `--timeout S` (`timeout`) | Seconds for the whole call: 600 by default, 3600 at most. A real call takes seconds: about 3 s for a project of 78 indexed files, about 15 s for one of 700. |

What the call does, in order:

1. It binds the source as a manifest's source is bound (the files that are no
   tests, by their bytes) and reads the commit and its tree. An index of that
   tree that is already in the store is returned at once (`reused: true`), and
   nothing is started. A second call for the same tree waits for the first and
   returns its index; if the client of a tool call gives up before the answer,
   call again.
2. It makes a copy of the **commit** on a local disk. The tool fails on a network
   filesystem and writes its database beside the files it reads, so it is never
   pointed at your repository. The base directory is the first of the job's own
   directory for temporary trees, the temporary directory of the environment,
   `/tmp` and `/var/tmp` that is a writable directory, is not on a network
   filesystem (nfs, lustre, gpfs, cifs and the like; where the machine does not
   say, as on macOS, the directory counts as usable) and has room for twice the
   commit's files plus 200 MB (the whole commit's, also where a directory of a
   larger repository was asked for: the copy holds the commit). The scratch
   directory is made in `nanolize-code-index-<user number>/` there, a directory
   of the account that no other account can list or write, and so deep in it
   that nothing the copy's Git commands look into lies in a directory others
   write. A directory of that name that belongs to another account, that others
   can enter or that cannot be written is never used, and the next candidate is
   taken. (Another account can put one into a shared temporary directory first.
   Its owner alone can remove it there; `TMPDIR` set to a directory of your own
   is what helps.) The copy is a Git clone that borrows the repository's
   objects and is set to the commit, with the commit's files written into it as
   they are stored: nothing is checked out, so no filter, hook or template of the
   account runs, and the copy's own attributes come before the commit's, so no
   rule of the project makes Git read a committed byte as changed. A submodule
   of the commit is the empty directory it is in a checkout that did not fetch
   it. A tree
   without its repository is never indexed: the tool then walks it by rules of
   its own and indexes fewer files. Left out of the copy is what would let the
   commit decide what is indexed or where the tool reads: an index and a
   configuration of the tool's own (`.codegraph/`, `codegraph.json` in the
   directory that is indexed, in whatever case and form of its characters a
   file system takes for these names) and links that lead out of the copy; the
   receipt lists them (`not_copied`). Three kinds of commit are not copied at
   all (`copy_failed`). One with a path that names a Git directory (`.GIT`,
   `git~1`). One in which the path of a link is, to a file system that ignores
   case, a leading part of another path or another path itself (the link `A`
   beside `a/key`): there the second would be written through the first, to
   wherever the link leads. That is refused on every machine, also where the
   file system tells the two apart. And one whose files have more than 2 GiB:
   the copy is written from memory.
3. It starts the bundle on the copy with `init --local-only`, through the same
   process runner as a check: a process group of its own, a time limit, and the
   check sandbox where the machine has a usable one (no network, the machine
   read-only, the account's logins and every agent's directory hidden; writable
   are the scratch directory and a temporary directory of the sandbox's own). Where there is no usable sandbox (macOS, some
   containers, `NANOLIZE_CHECK_SANDBOX=none`) the environment alone protects,
   and the receipt says which it was (`confinement`: `sandbox` or
   `environment`). The environment is built by nanolize and holds nothing of
   the caller's but the locale (`LANG`, `LC_ALL`, `LC_CTYPE`):

   | Variable | Value |
   | --- | --- |
   | `PATH` | `/usr/bin:/bin`, and after them the directory of the `git` nanolize itself uses where that is elsewhere |
   | `HOME`, `TMPDIR` | directories inside the scratch directory |
   | `DO_NOT_TRACK=1`, `CODEGRAPH_TELEMETRY=0` | no telemetry |
   | `CODEGRAPH_NO_DOWNLOAD=1` | no download of a bundle: read by the tool's npm launcher, which is not installed, and set all the same |
   | `CODEGRAPH_NO_DAEMON=1` | no background process |
   | `CODEGRAPH_NO_UPDATE_CHECK=1` | no question to the release server |
   | `NO_COLOR=1` | plain output for the log |
   | `GIT_CONFIG_NOSYSTEM=1` | the Git commands the tool starts in the copy read no settings of the machine (its filters and line-ending rules would make committed bytes read as changed) |

   The process runner adds its fixed `PYTHONHASHSEED`, which the tool does not
   read. Standard input is closed.

   A tool that ends because it could not lock its database (`database is
   locked`) is on a file system that is no local disk's to it, whatever the
   machine calls that file system. It is started once more, on a new copy in the
   next base directory that serves, and no more than once. The receipt names the
   directory that was given up (`locked_bases`), and the answer warns.
4. It accepts the index only when the tool's own `status --json --strict` and the
   database's own record agree: the index is complete, built by the pinned
   version with the pinned extraction version, at the copy's commit, with no
   changed path. One thing the strict status objects to is no refusal: a
   language the tool can parse of which no file gave a symbol. It says
   something of the project and nothing against the index, and the receipt
   keeps it (`unparsed_languages`). These two are the only command lines
   nanolize can build.
5. Still on the local disk, it drops the indexes of the tool's database whose
   definition calls a JSON function (the pinned release makes one, for queries of
   its own that nanolize never makes). A reader of nanolize does not trust the
   schema of an index file, and some releases of SQLite then refuse the whole
   file for such an index (by their sources 3.38.0 to 3.40.1, whose built-in
   JSON functions are flagged unsafe; Python reports its SQLite as
   `sqlite3.sqlite_version`): the index was built and could never be bound
   there.
   Then it folds the tool's write-ahead log into the database and switches the
   journal mode, so the database is one complete file that is named by its
   sha256, and it reads the receipt's lists from it. Last it reads that file
   once as the question whether a manifest can be bound reads it, which the
   scope check asks too (the bind's connection, which does not trust the
   schema, the tables a bind reads, the list of files held to its shape, the
   nodes and edges counted): a file that no reader of this machine reads is no
   index, and the build says so itself (`index_unreadable`) instead of
   answering `ready`. The rows of nodes and edges are the bind's to read. An
   index with a row there that a bind does not read is stored: the bind then
   answers `unbound`, and the scope check still reads the index
   ([The scope check](#the-scope-check) says what follows for `bind_missing`).
6. It stores the result under `<state_root>/code-index/<tree id>/` (the tree of
   the commit; for a directory of a larger repository, that directory's tree):
   `codegraph.db`, `receipt.json`, `status.json` (the tool's status) and
   `codegraph.log` (the output of the two starts), written under a temporary
   name that is renamed.
7. It removes the scratch directory whatever happened, after looking into the
   tool's home directory there, which must hold nothing. A file there is
   reported (`home_written` in the receipt, `warnings` in the answer): it would
   be the sign of a release that started to write into the home directory. A
   scratch directory that a killed call left (in the account's
   `nanolize-code-index-<user number>/` of the base directory) is removed by a
   later call once it is a day old.

The store is private. It holds the names, signatures and docstrings of the whole
original, its tests included, so the harness names `<state_root>/code-index`
among a job's private paths: Codex sessions, checks in the sandbox and runner
arguments are kept from it as from the jobs' own state. Readers open the
database read-only and immutable (`nanolize.codegraph_tool.open_index`), which
takes no lock and writes no file beside it, on any filesystem. Such a reader
sees the file alone, so a database beside which a write-ahead log or a journal
still holds changes is refused: the bind and the scope check both open an index
there. A stored index is an entry with the receipt of its build and the database
that receipt's `db_sha256` names. The bind takes the entry whose `source` names
the checkout's files that are no tests, one by one, built by the pinned version
and stored in the form this release stores (the receipt's `schema_version`).
The scope check takes that entry too; for a checkout that no receipt names (a
file Git does not hold lies in it, or a file was added since the build) it reads
the entry whose rows are still of the tree and that covers the most of its
source, and says in `bind_missing` what a bind makes of that checkout.

`receipt.json` holds `schema_version`, the form of the entry (`2`: the database
without the indexes of step 5; `1` was the database as the tool left it);
`version`, `extraction_version`, `integrity` and `platform`
of the bundle; `source` (`git_head`, `tree`, and nanolize's own binding of the
files that are no tests: `files`, `content_sha256`); `db_sha256`; `counts`
(files, nodes, edges, unresolved references); `confinement`, `base_directory`,
`base_filesystem` and `locked_bases`; `not_copied`, `unparsed_languages`, `home_written` and
`quick_check` (the database's own check of itself); `seconds` and `created_at`;
and two lists for the author of the manifest:

- `not_indexed`: the files of the checkout the index has no symbol for
  (documents, data, languages the tool does not parse).
- `registrations`: the calls that register something when a module is imported
  (`file`, `line`, `call`, and `text`, the line as the commit has it). A call
  counts when the module itself makes it, resolved or not, and the called name
  holds `register` in any case or `REGISTRY`. Read them before the manifest is
  written: a module that registers things at import must not become optional
  without asking who looks them up by name.

The answer of the call repeats the paths, the counts and the first entries of
both lists (`registration_count` and `not_indexed_count` say how many there
are).

Whether a stored index still describes a checkout is judged by content, never by
the commit: it is current when it was built by the pinned version from files that
are no tests with exactly the checkout's bytes
(`nanolize.codegraph_tool.index_current`, `stored_index`). A commit that only
adds test files, as the contract conversion makes, leaves the index current for
everything it says of the other files; a call for the new tree builds an index
that holds the new tests too. An entry that another release of nanolize stored
(its receipt names another `schema_version`, or none) is current for no
checkout: a build of that tree stores it again, in place of the old entry, and
a bind that finds nothing else answers `index_unreadable`. A release that
stored the database with every index of the tool left entries that some
machines can never read, and the same file came back from every later build.

An index that cannot be built is an answer, not a failure of nanolize: it says
`status: unavailable` with a `reason` and a `next_step`, and with `log_path`
when the tool ran (`<state_root>/code-index/<tree id>.failed.log`, removed by
the next build that succeeds). The run goes on without the index and says so
([What the pages show](#what-the-pages-show) has where); `index=require` stops
stage 01 instead. (The one exception is in the row of `source_not_clean`
below.) Nothing of a failed build
stays in the store. The reasons of the installation above can be given here too,
when the bundle had to be installed.

The command ends with exit status 0 when the index is there, built or found;
with 1 for the answer `unavailable`, since no index was built: a script that
needs the index stops there, and one that goes on without it has to accept that
status; and with 2 for a call that was refused (no `--allow-execution`, a
malformed argument, a path that does not exist). Over MCP an `unavailable`
answer is an ordinary result, no tool error. (`nanolize bind-understanding` is
different on purpose: it ends with 0 for a bound and for an unbound answer
alike, because both name the manifest to go on with.)

| Reason | What happened |
| --- | --- |
| `source_not_clean` | The checkout is not one a manifest's source is bound to: it is no Git checkout with a commit, a file that is no test differs from the commit or is in no commit, a submodule that is checked out or a file a filter rewrites is among them, or a snapshot could not take every file (more files or bytes than it holds, a link that leaves the repository, a file it cannot read). `source_reason` is the bind's word for what was found (`source_untracked`, `source_modified` and the others of [an unbound answer](#bind-a-manifest)), and `detail` says it, by the file's name where one file is the reason. This is the one reason whose cause the caller's own run may have left, and `next_step` says what follows: a file that the caller's own run left behind (a cache, a report of a test run) is removed and the call made again; any other file is the user's and is neither removed nor committed, and the run goes on without the index. One `source_reason` is the exception, as for a bind: with `source_untracked` (a file that is no test, is in no commit and that no rule ignores) the file is cleared before the run goes on at all, with an index or without, because a job does not start with it in the checkout either. And where a review of the checkout is refused whatever is selected, the run does not go on without the index either, so `next_step` says to tell the user what `detail` names and to call again once it is cleared. That is decided by what was found and not by the name of the reason: `source_incomplete` (a snapshot could not take every file as it is), `source_not_committed` and `source_submodule` always, and `source_symlink` where the link leads nowhere and every selection uses it; `detail` then ends with what the review is refused for. (A ready answer can say the same in its `warnings`: a link among the tests that leads nowhere stops no build, and a review is refused for it.) |
| `source_unreadable` | Nothing was found out about the checkout's files: Git is not on the `PATH`, a Git command did not answer or failed while the files were listed and compared, the file system gave an error, or the checkout moved to another commit meanwhile. `detail` holds the error's words. |
| `no_local_disk` | No candidate is a writable directory on a local filesystem with enough room in which the account's own directory for scratch directories can be used. `detail` lists what was looked at. Set `TMPDIR` to a directory on a local disk. Where `detail` names a `nanolize-code-index-<user number>` that is not the account's own or that others can enter, remove that directory if it is yours; one that another account put into a shared temporary directory only that account can remove, and `TMPDIR` set to a directory of your own is the way around it. |
| `copy_failed` | Git could not make the copy (a repository it cannot clone, a commit whose files cannot be written), the commit is one that is not copied (a path naming a Git directory, a path that leads through a link where case is ignored, files of more than 2 GiB; `detail` names the paths or the size), memory ran out while the commit was read, Git did not answer, or the time ran out before the copy was made. Nothing was indexed. |
| `bundle_does_not_start` | The bundle's program cannot be executed on this machine: a C library older than its Node.js needs, a system with another C library, a wrong kind of machine. Given only where the system's error names the bundle's command or the bundle's own output says so. |
| `index_failed` | The tool ended with an error or wrote no index; it could not lock its database (`database is locked`) on one base directory and again on the next, or there was no next (`detail` names the directories, and so does `locked_bases` of the answer, which any answer after such a start has); the process could not be started for a reason that is not the bundle's (the sandbox's own program, no room: `detail` holds the error's words); the index holds rows that cannot be read; or it could not be made one sound file or stored in the state directory. `detail` holds the end of the tool's output. |
| `index_timed_out` | The tool did not finish, or did not say what it built, within the time limit and was stopped. |
| `index_not_current` | The tool or its database does not call the index complete and up to date: another state than complete, another commit than the copy's, a changed path, a status that cannot be read. |
| `index_unreadable` | The index was built, and a bind on this machine could not read it: the SQLite of the Python that nanolize runs on refuses the file's schema to a reader that does not trust it (`detail` names that SQLite's release), or the file's list of files (or a node's file path) holds a value of another shape than nanolize reads. No reader of nanolize on this machine reads such a file, the scope check included. Building again gives the same file. `detail` is a sentence of nanolize's own: it holds no word of the file's. |
| `index_version_mismatch` | The tool or the database names another version or extraction version than the pinned ones. An index of another version is never accepted. |

The directories nanolize never inspects, measures or commits name `.codegraph`
beside `graphify-out`, so an index that a project's own codegraph left in the
checkout is neither source nor a change.

Known limits of the build:

- The lock file of a build (`.build-<tree id>.lock`) stays in the store, one for
  every tree that was ever built, and the modes of a store that is there already
  are left as they are.
- The tool is started without its own `--yes`: in the pinned release that
  option makes it install Git hooks into the copy where it cannot watch files.
  On a Windows drive under WSL the pinned release names its directory otherwise,
  and the build then answers `index_failed` (no index written): set `TMPDIR` to
  a directory of the Linux side. Both are read from the bundle's program; neither
  was tried.
- A commit that holds the link `A` beside `a/key` gets no index on any machine
  (step 2).

## What the index is, and what it is not

An index is one SQLite file for one tree of the repository. nanolize reads five
of its tables and nothing else:

| Table | What nanolize reads |
| --- | --- |
| `files` | Every indexed file with the SHA-256 of its content, its language and how many symbols it holds. |
| `nodes` | Files, classes, functions, methods and import statements: kind, name, qualified name, file, first and last line, signature. |
| `edges` | `imports`, `calls`, `instantiates`, `references`, `extends` and `decorates` between two nodes, with the line and with how the tool resolved the target. (`contains` edges are ignored.) |
| `unresolved_refs` | Names the tool could not resolve, with the file and the line: mostly builtins and third-party libraries. |
| `project_metadata` | Whether the build completed, which version built it and at which commit. |

The source is parsed; it is never imported or run, and no model takes part. Two
builds of the same commit with the same version of the tool gave the same rows
on the machine they were measured on.

What the index does not hold, and what follows from that:

- **No capabilities.** It has no grouping other than directories. What a
  capability is, what it owns and which ones are the core is decided by the host
  agent and the user.
- **No behavior.** An edge is one observation in the source. It does not show
  that a workflow runs, that a package installs or that two things are
  independent.
- **Blind spots.** Code that a project imports through an import hook of its
  own; about half of the imports written inside a function; configuration files
  (a YAML file is listed by name, with no symbol and no edge); names fetched from
  a registry by a string; the link between Python and a compiled extension;
  `super()` calls and methods called on a module-level object, which are kept as
  unresolved references. Shell scripts, style sheets and documents are not
  parsed at all.
- **Not the only source.** For "does this file import that file", nanolize's
  own import table (the static evidence of `discover_evidence`) stays in charge:
  it also sees imports inside functions. The index adds what that table lacks:
  the symbol and the line of a use, the file that really defines a re-exported
  name, what a module runs when it is imported, and languages other than Python.

So an index that shows no relation between two capabilities is no proof that one
can go without the other. It is necessary evidence, not sufficient evidence; the
frozen original checks decide.

## Fact edges and hint edges

Every edge says how the tool found its target (`resolvedBy` in the edge's
metadata). nanolize sorts the edges by that one field:

| `resolvedBy` | Class | Meaning |
| --- | --- | --- |
| `import`, `file-path` | **fact** | The target was reached through an import statement (a C++ include is one), or through a path written in the source. |
| `qualified-name`, `exact-match`, `instance-method`, `function-ref`, no value, any value this version does not know | **hint** | The target was chosen by a name that matches, or by a guess at the type of an object. It may be the wrong definition. |

Only fact edges enter a manifest, can hold back a submission, or count as a sign
of a dependency. Hint edges are shown to the host agent, marked as what they are,
and decide nothing. The confidence number the tool attaches to an edge is not
used to draw the line: wrong edges remain above any threshold. In the
measurements behind this rule (two Python projects), every sampled cross-file
call the tool had resolved through an import pointed at the right definition,
and every wrong edge that was found was a hint by this table.

Three readings of the index use more than the edge:

- **A whole-module import** is a fact `imports` edge that leads to a file and
  brings that module in whole. An import of names has such an edge too, to the
  module the names come from, beside the edges to their definitions; where a
  definition is not in the index (a name the module only passes on) it is the
  statement's only edge. A Python statement is therefore read from its text:
  `from M import *` is a star import, which brings the whole module in;
  `import M` is whole; and in `from M import names` the edge that the index
  resolved for `M` itself belongs to the names, any other one to a module the
  statement imports by its name (`from . import plugins`). Elsewhere (an
  include, a language whose statements are not read, an edge without the
  resolved name) the import is whole when no fact edge of the statement leads
  to a definition. What the rule cannot tell is a submodule with the very name
  of the module it is imported from (`from plugins import plugins` with
  `plugins/plugins.py`): such an edge counts as one of the names.
- **A module-level call** is an edge that starts at a file rather than at a
  function, or an unresolved call recorded for a file: something the module does
  when it is imported. The receipt of a build lists the registration-like ones
  as `registrations`, for the host agent to read before it writes the manifest:
  a module that registers things at import should not become optional before
  somebody has asked who looks them up by name.
- **An include of C or C++** is a fact only where the language's own rule names
  the file the tool names. The tool matches an include by rules of its own: the
  file at that path from the including file's directory, then from directories
  it takes for include directories, then any file whose path ends with the
  text, then the only file of that base name. It reads no build file and knows
  no standard header, so `<string.h>` led to a project's `x/string.h`, and a
  bare name that two directories hold to either. An `imports` edge between two
  files of C or C++ therefore stays a fact in two cases: a quoted include whose
  path as written, read from the including file's directory, is a file; or, for
  a name that is no header of the C or C++ standard library, a path that is the
  end, at a directory boundary, of the path of exactly one file of the index.
  Every other such edge is a hint (`include-name` in the binding report and in
  the scope check). A true include by a bare name that several directories hold
  is one of them: which file a build takes is its include path's to say, and
  that is not read. For such a name the scope check does not say that kept
  code uses a header the selection leaves out; a candidate that lacks the
  header does not build, and its checks fail there.

## Bind a manifest

Binding is the step that connects the manifest the host agent wrote with the
index. It comes after the manifest was converted to an external contract and the
conversion's recovered test files were committed, and before the plan that is
reviewed: the conversion still changes the manifest, and a block bound earlier
would no longer fit it. (The first manifest is planned once before the
conversion, unbound, for [the scope check](#the-scope-check).)

```bash
nanolize bind-understanding /path/to/original \
  --manifest /path/to/run/graph-capabilities.json \
  --output /path/to/run/bound-capabilities.json \
  --state-root /path/to/private-state --json
```

(MCP: `bind_understanding(path, manifest_path, output_path, state_root)`; the run
skills call it in stage 01, before the plan that is reviewed.) It runs nothing and
needs no `allow_execution`: it reads the index that the build stored under
`<state_root>/code-index/` and writes a new manifest, to a new `.json` file outside
the repository or under its `.nanolize` directory. Existing outputs are never
overwritten. The command exits with status 0 for a bound and for an unbound
answer alike; an error is only a manifest that cannot be bound as it is written
(no valid manifest of the repository, or the case of the knowledge library
below) and an output path that cannot be used.

The bound manifest is the manifest it was given, with its capability
identifiers, carried files, interfaces and checks untouched, plus one block,
`understanding`:

| Field | Content |
| --- | --- |
| `schema_version`, `provider`, `tool` | `2`, `"codegraph"`, and the version of the tool and of its extraction rules that built the index. |
| `review_status`, `behavior_verified` | Always `"owner_reviewed"` and `false`: what is bound is the manifest the host agent reviewed, and no relation verifies behavior. |
| `graph_sha256` | A digest of the index rows the binding used, independent of row order and of time stamps. |
| `source` | The commit, the source files and the digest of their content that the block is bound to, and, where the repository holds Git submodules that are not fetched among the files that are no tests, the commit each is pinned at (`submodules`; the key is absent where there is none). The commit is recorded; it is never compared. The files, their digest and the pins are: a commit that moves only a submodule's pin makes the binding stale. |
| `ownership_sha256` | A digest of which capability owns which files. A manifest whose ownership changed afterwards is refused until it is bound again. |
| `nodes` | For each capability: its files, how many of them the index covers, and their symbols. |
| `relations` | One record for each ordered pair of capabilities with a fact edge between their files: `counts` by kind (only the kinds that occur), `from_init` (how many start in a package's `__init__.py`) and `modules` (how many are whole-module imports). |
| `coverage`, `diagnostics` | How many source files are mapped, unmapped and unindexed; and the notes of the binding. |

What stays out of the manifest is written to a private binding report beside the
index (`<state_root>/code-index/<tree id>/binding-<digest>.json`), for the host
agent to read:

- `sites`: the file and line of every fact edge of every pair;
- `hints`: the pairs that hint edges name, with their places;
- `not_indexed`: the source files of the manifest the index holds nothing for (the
  build's receipt has a list of the same name for every file of the checkout);
- `declared_without_edge`: declared dependencies that no fact edge supports
  (often a registry, a configuration name or an object passed in);
- `undeclared_pairs`: pairs with fact edges where keeping the first capability
  does not keep the second. (The scope check's `undeclared_dependencies` is
  another count: [the scope check](#the-scope-check) says how the two differ.)

An answer `status: bound` names the bound manifest (`manifest_path`) and the
report (`report_path`), repeats the report's `counts` and the first twenty
entries of `undeclared_pairs`, `declared_without_edge`, `hint_only_pairs` (the
pairs that only hint edges name) and `not_indexed`, and says in `next_step` what
to read first.

The manifest holds counts only, for two reasons. A manifest travels whole into
every plan, and a saved plan must equal its recomputation byte for byte, so the
block has to be small and stable: the same manifest and the same index rows
give the same block, also after the index was built again. And what a manifest
relates is copied into the knowledge an author reads, so nothing that may be
wrong belongs there.

Rules that follow:

- **Current is judged by content.** The index is current while every file it
  lists that is no test is the file the checkout has (tracked symbolic links
  are left out of the comparison). For almost every file that is one
  comparison: the index's `content_hash` is the sha256 of the file's bytes,
  which is nanolize's own digest. The tool hashes what it read of a file,
  though, and for two kinds of file that is not the bytes. A file of more than
  1 MiB is not read: it is listed with the hash of a stamp that names its size
  and nothing else, and has no node (a bind counts it among the files the index
  does not cover). A file whose bytes are no UTF-8 (a Latin-1 name in a comment
  of an old source file) is listed with the hash of the text the tool read,
  with a replacement character in the place of such bytes. Either is current
  where it is what the tool writes for the checkout's file: the stamp of the
  size the file has, or the hash of its bytes read the same way. For such a
  file the index says less than a digest of the bytes does: a file of the same
  size with other bytes, or other bytes that read as the same text, would give
  the same index, and counts as current. A stored index is still held to the
  bytes: its receipt names every file by nanolize's own digest, and a bind by
  the state directory takes only the entry whose receipt names the checkout's
  files. A commit of test files alone, such as the conversion's recovered
  tests, leaves the index current. When source changed, build the index again
  and bind again; an index that another version of the tool built is refused.
- **Bind before the review.** Binding changes the manifest's digest. A review
  that is open on the unbound manifest does not become a review of the bound
  one.
- **A refused binding ends no run.** The answer is `status: unbound` with a
  `reason` and a `next_step`, never an error, when the repository is not exactly
  what its commit holds as nanolize reads it (a submodule that is checked out,
  a file that a filter
  or a line-ending rule rewrites on checkout, an untracked file that no rule
  ignores), when there is no current index, or when the manifest has no checks.
  Nothing is written, `detail` says what was found (the file, where one file is
  the reason), and the run goes on with the manifest as it was and says that it
  is unbound. One reason is the exception, an untracked file: no job starts
  beside one either, so the file is dealt with first. The table below has every
  reason.
- **What a bound manifest is held to afterwards.** Every plan of it compares the
  tree it is made on with the files the block is bound to. On a checkout that is
  every file that is no test, as when it was bound: a file that appeared since
  is named, and the plan is refused until the file is committed, removed or
  ignored. In the worktrees a job makes for itself it is the files Git holds
  and the production source: what else the job's own steps leave there (a data
  file a check wrote where it ran, a build product lent to a test design, a
  link) is no change of the source and is left out, so that it does not stop the
  job of a bound manifest where the job of an unbound one goes on. A changed,
  staged or removed file that Git holds, and a new production source file, are
  refused in both; so is a tree that cannot be read whole for another reason
  than the files that were left out.
- **A bound manifest needs checks.** A manifest with the block is executed only
  with explicit checks. A manifest without the block is valid wherever it was
  valid before.
- **Relations are not dependencies.** `depends_on` is what the manifest
  declares. A relation shows that code of one capability names code of another,
  which is a reason to look, not a decision.

The reasons of an unbound answer (`nanolize.understanding.NEXT_STEPS` holds each
with its next step, which the answer repeats). Every one of them but
`source_untracked`, `source_incomplete`, `source_submodule` and
`source_not_committed` lets the run go on unbound, and the next step says
where binding again can help. With an untracked file in the checkout a job
does not start either (it stops when its workspace is made), so that step says
only what to do about the file. What makes a snapshot incomplete refuses the
review of the same checkout, so that step says to have what the detail names
cleared; a submodule that is checked out among the files that are no tests does
the same, and no
review starts without a commit. One more rule goes before the table: where a
review of the checkout is refused whatever is selected for something else that
was found (a link that leads nowhere among the files every selection uses),
the answer keeps its reason, its detail ends with what the review is refused
for, and its next step is the one of `source_incomplete`. (Where the
scope check's switch says `block`, see `bind_missing` in
[the scope check](#the-scope-check).)

| Reason | What the bind found |
| --- | --- |
| `source_not_committed` | The folder is no Git repository with a commit. A review is refused for it as well, so its files are committed first. |
| `source_unreadable` | Git could not list the commit or the staged files: it did not answer, or it failed. |
| `source_incomplete` | nanolize could not take every file of the repository as it is: a tracked file that is missing, a link that leaves the repository or leads into production source, more files or bytes than a snapshot holds. The detail says which. A review of such a checkout is refused too, so it is cleared first. What a snapshot only notes does not count: a Python file that is no production source and does not parse, a link to a directory without production source. Nor does a source file that does not parse: a binding holds it by its bytes, and a review is refused for it only where its selection uses the file. |
| `source_submodule` | The commit holds a Git submodule among the files that are no tests, and it is checked out in this folder: its directory holds another repository's files. nanolize reads no file of a submodule, and a review of such a folder is refused too, so it is cleared first: by working on the input worktree of `open_input_branch`, which holds every submodule empty, or with `git submodule deinit -f <path>` in the folder. A submodule that is not fetched (an empty directory) is no reason: it is noted, none of its files is read, and the binding holds the commit it is pinned at (`source.submodules`), so a commit that moves only that pin makes the binding stale. |
| `source_untracked` | A file that is no test is in no commit, and no rule ignores it. Commit it, remove it or have Git ignore it, then bind again. |
| `source_modified` | A file that is no test differs from the commit: changed, staged, removed, of another file mode, or rewritten when Git checks it out (a filter, large-file storage, a line-ending rule). Commit or discard a change and bind again; a file that Git rewrites never equals its committed bytes, and such a repository runs unbound. |
| `source_symlink` | A tracked symbolic link among the files that are no tests. Only a document that leads to a document of the repository can be bound, and a link to a directory of the repository that holds no production source. A link that leads nowhere is refused here too; where it may be production source by its name or is a dependency file, a review is refused for it as well, and the next step says so. |
| `source_unsupported` | A file of the repository has a name or a place a binding does not accept. |
| `source_empty` | The repository has no production source file. |
| `no_checks` | The manifest has no checks. A bound manifest is executed only with explicit checks, so none is made; the manifest runs unbound, as it would have before. |
| `index_missing` | The state directory holds no structure index. Build it and bind again. |
| `index_unreadable` | The file is no structure index this version can read: a table is missing, a row has another shape, the build's own record is incomplete, changes still wait in a write-ahead log or a journal beside it, or the store holds the index of these files only as the entry of another release of nanolize. Build it again. |
| `index_version_mismatch` | The index was not built by the pinned version of the tool and of its extraction rules. Build it again. |
| `index_not_current` | The index was built from other file contents than the repository has now, was not built to its end, or was built from a tree with uncommitted files. Build it again. |
| `index_empty` | No production source file of the repository has a node in the index: the tool reads none of their languages, or the index is another tree's. Building it again helps only in the second case. |
| `index_too_large` | The index, or the relations it gives between the capabilities, exceed what a bind reads and what a manifest and the knowledge of its job hold. |

A manifest that keeps an owner's knowledge library bound to another block than
the one a bind would write is not unbound but refused, with the instruction to
remove the knowledge, bind, and build the knowledge again.

## The scope check

A plan says which capabilities a job keeps and which files each of them owns.
Whether the kept files can stand without the others is not in it: a kept
function that imports a removed module, a package `__init__.py` that pulls a
removed package in for what it registers when it is imported, a configuration
file that no rule brings into a candidate. A job finds these after its authors
have written, as failed checks that no author can repair. The scope check finds
them from the plan, before a job is submitted. It reports; it never changes a
plan and never chooses a scope.

It reads three sources. A finding about a reference between two files says
whether the import table, the index or both have it (`evidence`):

- **the plan**: who owns which file, the selection, the carried files, the
  declared dependencies and interfaces;
- **nanolize's own import table**: every Python import, also one written inside
  a function, resolved to the file of the imported module. It is made from the
  tree as it is, so it is always current, and it knows nothing below a module;
- **the structure index**, when the state directory holds one that is current
  for the tree: calls, instantiations, inheritance, includes, the file a
  re-exported name is defined in and what a module calls when it is imported,
  each with its line. Only [fact edges](#fact-edges-and-hint-edges) count as
  references; hint edges have a class of their own.

A file is *in a candidate* when a kept capability owns it, when no capability
owns it, or when the manifest carries it. It is *left out* when only removed
capabilities own it and nothing carries it. So a reference between two carried
files is no finding, and a carried file that references a left-out one is.

| Class | What it lists | From | Refuses a Submit under `block` |
| --- | --- | --- | --- |
| `kept_uses_removed` | A file in a candidate that references a left-out file, with the lines: any ordinary file, and a package's `__init__.py` that does more with the other file than import it. A finding whose every site is `guarded` (below) stays listed and refuses nothing. | import table, fact edges | yes |
| `init_imports_removed_module` | A statement in the `__init__.py` of a kept package that imports a left-out module or package whole. A candidate cannot keep the statement. | import table, fact edges | no |
| `init_reexports_removed` | The names a kept package's `__init__.py` re-exports from a left-out module (named imports and star imports). The names leave the package with their capability; `runs_at_import` says what the module runs when it is imported. | import table, fact edges | no |
| `runs_at_import` | For each file in a candidate and each left-out module it imports, whatever the form of the import (`form`: `whole`, `star` or `names`; `from .heads import Head` runs `heads.py` as `from . import heads` does): what that module, and the left-out modules it imports in turn when it is imported, call at module level, with the calls that read as a registration marked. An import under `if TYPE_CHECKING:` starts nothing, a chain does not go on through an import written in a function, and calls under `if __name__ == "__main__":` are left out. The calls are the index's, and so are the imports where it has them; the import table adds the imports it has not (one written in a function). | index | no |
| `undeclared_dependencies` | Pairs of kept capabilities with a reference between their files where the second is not among what the first declares to need (`depends_on` and parents, followed through). `init_only` marks a pair that is nothing but a re-export in an `__init__.py`, `mutual` a pair that is listed both ways (below). | import table, fact edges | no |
| `interface_gaps` | Symbols of a kept capability that other kept capabilities use and that its declared interface does not name. Empty for a manifest that declares no contract. | index | no |
| `hints` | Hint edges from a file in a candidate into a left-out file, marked where a fact names the same pair. For information: some of them are wrong. | index | no |
| `unreachable_resources` | Configuration and data files that no route brings into a candidate: no check freezes them, the manifest does not carry them and no kept capability has source beside them. Each comes with the kept source files and the kept tests that name it, by its name or by its stem (`named_by`). A capability that is kept whole as the original's has no author, so every file that goes with such capabilities alone is listed too, with `kept_with` (beside their source or under their paths, also one the size does not count): nobody is lent it. A file beside source an author writes that no call of the plan's scopes is lent (a call's index names 100 resource files at most, for its capabilities, their dependencies and ancestors together, and loses resource files first where it is lent more than 400 files) is listed with `beside`. The remedy is the manifest's `carry` list. | plan, the kept files' text | no |
| `readiness` | The job readiness audit of the selection, for the main job and for the draft job of a pair. `not_run` beside a plan; a review fills it when it starts, and a Submit with the audits it makes anyway. | the audit | no (the audit refuses by its own rules) |
| `bind_missing` | Whether the manifest could be bound to the index and is not. The bind's own rule is asked, so the class holds where a bind would bind: the store holds an index of these files, the manifest has checks, and the checkout is one a bind accepts. Its `state` says which: `unbound` where it holds; else `bound`, or the reason a bind would give for leaving the manifest unbound, by the bind's own code ([the reasons of an unbound answer](#bind-a-manifest): `index_missing` for a state directory without an index, `index_not_current`, `no_checks`, `source_untracked` and the others). The report keeps the code alone: the bind's `detail` for it is text, which can name a file or, for a tree that could not be read whole, a directory of the machine, and a report is kept in a review's record and in a job's. The bind says the detail itself, in its own answer. Two states are the check's own: `no_index`, where the check had nothing to ask about (a plan made without a state directory, a Submit of a review that had read no index), and `manifest_refused`, where the manifest is one a bind refuses to read. | plan, index, checkout | yes |

**Marks on a finding.** Some findings carry a mark that says what they are
before anyone acts on them:

- `guarded`, on a site of `kept_uses_removed`: `type_checking` for an import
  under `if TYPE_CHECKING:`, which never runs, and `import_error` for an import
  in a `try` whose `except` names `ImportError` or `ModuleNotFoundError` and
  goes on: a clause that raises or exits, anywhere in its block, says that the
  module is needed, and its `try` is no guard, whatever stands around it. A
  site that is no import carries the mark when
  every import of the target in that file is guarded: what it uses is only
  there through a guarded import. A finding whose every site is guarded is
  marked `guarded` itself. Such code is written to stand without the target,
  so the finding is left as it is: it stays listed, it is counted apart
  (`guarded_pairs`; `pairs` and `sites` count the other findings), and no
  Submit is refused for it.
- `init_only` and `mutual`, on a pair of `undeclared_dependencies`. A
  `depends_on` does two things: the author of the first capability is lent the
  files of the second, and the second becomes part of every selection that
  keeps the first, so of every selection when the first is required. It is
  therefore declared where the first's author has to read the second's files,
  and not for a pair marked `init_only` (every reference is an import in a
  package's `__init__.py`: a re-export, whose names leave the package when the
  second is left out) nor in both directions for a pair marked `mutual` (the
  two would become one unit). A pair lists its first three sites, one for each
  line of a file and kind of reference.
- `form`, on an entry of `runs_at_import`: `whole`, `star` or `names`, the
  first of these that one of the file's import statements of that module has.

A finding lists a bounded number of its places (twenty lines of a reference) and
counts them all; `counts` has the numbers of every class, and `remedies` says in
words what to do about each class that holds something. The report is the same
on every reading of the same plan, tree and index: sorted, with no time and no
machine path in it.

**Two numbers that are not one.** `undeclared_dependencies` is not the
`undeclared_pairs` of the bind's report ([Bind a manifest](#bind-a-manifest)), and
the two numbers differ. Both ask whether the first capability of a pair declares
to need the second (`depends_on` and parents, followed through), of different
pairs:

- the bind has no selection: it lists pairs of all capabilities of the manifest,
  and only where the index holds a fact edge between their files. A file that
  several capabilities own makes a pair with each owner the first capability
  does not reach;
- the check lists pairs of the capabilities that the planned selection keeps,
  where a fact edge or a row of the import table leads from a file of the first
  to a file of the second. A reference into a carried file is left out, and a
  file that several capabilities own is covered once the first capability
  reaches one of its owners.

So the check lists more where an import is only in the import table (one the
index did not resolve: on one project the bind listed 8 pairs and the check of a
selection that kept every capability 10, the same 8 and two such imports), and
less where a pair has a capability that the selection leaves out (the check
reports such a reference as `kept_uses_removed` or as one of the `__init__.py`
classes, or not at all when the first capability is the one left out). Neither
number is an error of the other.

**When it is made.** Every plan carries it: `plan_capabilities` and
`nanolize plan` return it beside the plan under `scope_check`, with
`state_root` / `--state-root` naming the state directory whose index is read. A
run reads it twice in stage 01:

1. right after the host agent wrote its first manifest, on a plan of that draft,
   before the contract conversion. A draft that was not converted is planned
   like any other manifest. This is the cheap moment to correct a boundary:
   nothing is converted, bound or reviewed yet;
2. after the conversion and the bind, on the plan that will be reviewed. The
   stage summary says its classes and counts.

A review started by the tool `start_execution_review`, as the run skills start
it, makes the check a third time, for the selection it opens with, and puts it
into its receipt together with the readiness audits; and every Submit of such a
review makes it for the selection that is submitted. A review started with
`nanolize review` on the command line asks for no check: nothing is made,
recorded or refused there, and a reason given to a Submit of such a review
(`--scope-reason`) is looked at and kept nowhere.

**What it writes.** Nothing of the check is part of a plan: a saved plan still
equals its recomputation.

| File | Written when | Holds |
| --- | --- | --- |
| `<state_root>/scope-checks/<the first 16 hex digits of the plan's digest>.json` | a plan is made with a state directory (`state_root`, `--state-root`), whether or not the plan itself is written to a file | The whole report, each class at the file's top level. The answer carries a receipt of it: the counts of every class, the first twelve findings of each class that holds something, the remedies, `left_out` (the classes that hold more) and `path`, which names this file. One plan has one file; planned again, it is written again. A plan that is made without a state directory gets the same receipt with `not_written` in the place of `path`, and the whole report is kept nowhere: it is never written beside the plan file, where a job's sessions could read it. So it is for a state directory that lies in the repository (outside its `.nanolize`), and where the file could not be written: `not_written` says which. |
| `scope-check.json` in the review's directory (`<state_root>/reviews/<review id>/`) | a review with the check starts | The `mode` and, under `report`, the report of the default selection, with `readiness`: a class is `report.<class>` in this file. The receipt of the review carries the same receipt, with `mode`. |
| `scope-check.json` in the job's directory | a Submit of such a review starts a job (of two jobs, the main job keeps it) | Under `report`, the report of the submitted selection with the audits of the jobs it starts; beside it the `mode`, `blocking`, the `decision` (`clear`, `reported`, `waived` or `unavailable`) and the written `reason` when one was given. |
| `scope-drift.json` in the job's directory | a delivery holds files of removed capabilities | The paths, and how many of each removed capability (below). |

All four name files of the original and stay with the owner. All four lie in
the run's state directory, the first in its `scope-checks` directory and the
others with the review and the job: a job's sessions and the code its checks
run are kept from that directory as they are kept from the job's own state
([Privacy of the store](#privacy-of-the-store)), and from no other place a host
writes to, the directory of its plan files included. (A session is kept from
what is there when it starts. A review makes `scope-checks` when it starts, so
the directory is there before any session of its jobs.) What a page that
may be shared gets is classes and counts: the review page has one line of counts
among its planning notes, a refusal on the page names classes and counts, and a
job's event says that the check held something (`scope_check_reported`), that
a reason was given (`scope_check_waived`) or that the check could not be made
for the selection (`scope_check_unavailable`), never which files and never the
reason's text.

**What kept code names.** One reading is made by every review, with or without an
index, and holds a submission back the same way: what the files that are kept as the
original's name of what the selection drops (`kept_names.py`). Such a file is in every
candidate byte for byte and nobody edits it, so a build script that lists the packages
of dropped capabilities delivers a result that does not install, and no repair can mend
it. The reading takes the kept files as text: in a Python file the imports (one under a
`try` that takes the failed import, in the `else` of such a `try` or under
`TYPE_CHECKING` is guarded and holds nothing back), paths and dotted module names in
string literals, and paths that are joined of literals; in any other text file the
paths outside comments; nothing of prose (a README, a license). A path is read from the
repository's root and from the directory of the file that says it. What is dropped is a
source file that only capabilities the selection leaves out own, a directory all of
whose source files are such, and any other tracked file under paths that only such
capabilities name. A submission with findings is refused with the scope check's own code
(`scope_check_blocked`), so the page asks for the written reason in the same panel and
every other client sends `scope_reason`; the sentence names the kept capabilities and
the dropped ones by their labels, and the files and lines go to the owner's channel. A
job that starts with a reason says so in an event (`kept_names_waived`) and keeps the
findings and the reason in its directory (`kept-names.json`). The review's agent is told
what each capability's files name of the others (`names`) and the rule, and a capability
it proposes to keep against it is taken out of what is kept again (`unkept`), before
any Submit.

**What closes a selection.** Where `kept_uses_removed` holds findings that are not
guarded, the report has `closing`: the capabilities whose keeping leaves none of them.
A finding is lifted by keeping a capability that owns its target, and what that
capability's files use in turn has to be kept too, so the check widens the selection
until nothing is left: each round keeps, for every finding that holds, one owner of the
target (one the manifest does not list under `dropped_capabilities` first, then one kept
already, then the first in the plan's order), plans the selection again from the plan's own frozen inputs and asks
the same readers again. `capabilities` lists what was added, `locked` is the plan's
own pins with them (the list a plan, the start of a review or a submission takes),
`rounds` counts the selections that were tried, `selection` is the selection that
then stands, `files` is how many files `carry` would have to take to keep the added
capabilities as the original's (every file of theirs that holds anything and is not
carried already), `shared` (where there is one) names each added capability that shares
files with one the widened selection rewrites (`with`, and how many `files`), `dropped`
(where there is one) the added capabilities the manifest lists under
`dropped_capabilities` that alone own a target, and `status` is `closed`, or `open` with `left` (how many pairs are left
and why: `no_owner`, `kept_already`, `not_planned`, `rounds`). An answer carries the
first 200 capabilities of a longer list and names `closing` under `left_out`; the
file has them all. It widens and never narrows, it changes no manifest, and it
decides nothing: every capability it names is rewritten like the rest of the
selection once it is kept, and whether the kept code may lose a use instead stays its
owner's word. The capabilities can instead be kept as the original's, not rewritten
and unchanged in every candidate: their files under the manifest's `carry`, with what
else goes with them and no author would be lent: the resource files beside their source
and whatever lies under their paths alone, by the rule the scope baseline's tree is made
with (the report's file lists the paths for each of them under `closing.carry`; an answer
has their number, `files`, and never the list), each named
in `carried_capabilities` with the reason `needed_by_scope`, which fits where `files`
and what the manifest carries already are at most 10,000 files; a capability under
`shared` is not kept so (it would freeze code the selection rewrites) and stays selected. A report without such a finding has no `closing`.

**The same in files.** A capability brings every file it owns, so the closing of a
small scope can be most of a repository where the capabilities are cut by directory.
`closing.needed` says what the kept code loads of what the selection leaves out, in
files: the targets of the findings that hold and the files the Python test files of
the retained checks load (with the `conftest.py` files beside them; those are no
findings), each followed through what it uses in turn (a use that holds, and what a
package's `__init__.py` imports whole or re-exports; a use whose every import is
guarded is not followed, nor a module named only when the code runs, nor the
package files above an imported module). A Python check names its test files by a
path, a directory or a module as unittest names one; one that names none is read for
every Python test file of the tree. An answer has
`files` (how many) and `of` (how many of them each capability owns, a file of several
owners under each), `beside` where resource files go with them as they would with a
capability of the needed files alone (how many: carry has to take them too) and
`unnamed_checks` where retained checks of a JavaScript runner name no test file, so
that what their tests load is not known; the report's file also has `list`, the
needed files' names, and `beside` as the list of those files, and a plan made
without a state root writes no such file. Where the closing
does not fit under `carry` or is more than half of the source files, `remedy` says one
thing more: where `needed` itself is more than half of the source files, that the
scope reaches most of the repository whatever the cut; else, where fewer files
are needed than it brings and they fit under `carry` with what goes beside them, that
the capabilities are cut too coarsely: move the files of `needed` into a capability
of their own, keep that one as the original's, and plan again; or, where
`unnamed_checks` names a check, that the list may not be whole: keep the capabilities
whole or name the test files in the check's command. A file that the test runner's configuration
names as a string (a runner, a set-up file of a configuration a check names) and that
is source of a capability left out is a finding like an import: its site has the kind
`names` and `by` `configuration`.

**What can refuse a Submit.** Two classes, `kept_uses_removed` and
`bind_missing`, and only under the switch `block`. The switch is one constant of
the version (`nanolize.scope_check.ENFORCEMENT`, `report` or `block`), which a
host agent cannot choose; the receipt of a review names it as `mode`. Under
`report` the check is made, recorded and told, and nothing is refused. Under
`block` a Submit whose selection holds one of the two classes is refused before
any job exists, unless the submission carries a written reason: on the page a
text field appears with the button **Submit with this reason**; a run that
nobody attends passes `scope_reason` to `submit_execution_review`
(`nanolize review-submit --scope-reason TEXT`). The reason is at most 2,000
characters and is kept with the job. A check that could not be made refuses
nothing, and says that it is not there. Hints never refuse anything, whatever
they name. Each Submit is checked for the selection it sends, so a selection
that keeps the capability a finding names is not refused for that finding:
selecting that capability back on the page of the same review (or pinning it,
`locked`, in a submission without the page) needs no new manifest and no new
review. Correcting the manifest instead (the capability made required or a
dependency, a file moved, a bind) ends the review: bind and plan again, and
start a new one. That is why a run reads the check before the review.

`bind_missing` asks the bind's own rule (`nanolize.understanding.bindable`), so
it does not hold where a bind answers `unbound`: its `state` is then the bind's
reason. Two cases are left in which it holds where no bind is to be made. A
review reads the store of its state directory whatever the run was told: where
the owner turned the index off (`index=off`) and that directory still holds an
earlier run's index of the same files, the review's check and each Submit read
it, and the class holds. A run with the index off therefore plans without
`state_root` (the check of a plan then reads no index: `index` is `none` and the
class cannot hold) and takes a state directory that holds no earlier index. And
a bind refuses two things only where it reads further than the question does:
more related pairs of capabilities than a manifest holds (`index_too_large`), or
rows of nodes and edges this version cannot read (`index_unreadable`). The class
then holds although the bind answers `unbound`.
Under `block` such a Submit needs the written reason, which is then that the
manifest runs unbound and why.

**Without an index.** The check is still made, from the import table alone.
`index` then says why no index was read. `none`: there is none to read. The
check was given no state directory, or the store of that directory holds no
index (none was built, or the build was unavailable), or, at a Submit, the
review had read none when it started. Otherwise there is an index that cannot be
used for this tree, and `index` is the reason, in the bind's words
([the reasons of an unbound answer](#bind-a-manifest)): `index_not_current`
where a source file changed since the index was built (build it again),
`index_version_mismatch`, `index_unreadable`, `index_empty` or
`index_too_large`; and `index_missing` at a Submit whose review had read an
index that is no longer there. A plan that is given no state directory
reads no index, whatever a store holds: that is how a run with `index=off`
plans. `without_index` names what is
lost: `runs_at_import`, `interface_gaps` and `hints` are `missing`, and
`kept_uses_removed`, `init_imports_removed_module`, `init_reexports_removed` and
`undeclared_dependencies` are `reduced` to what the import table gives (no line
of a call, no dependency that only shows by following a re-exported name to the
file that defines it, nothing for code that is not Python). The remedies of
the two `__init__.py` classes then say that what the module runs is not in the
report, and that of `init_reexports_removed` says to look for the kept files
that import the listed names from the package: they lose the name and are not
listed.

**At delivery.** The result of a delivery says when the delivered code holds
again files that only removed capabilities own, at the paths they had in the
original: `scope_drift`, with the number of files and of each removed
capability's. An author who is asked to repair a check that needs a removed
capability can only write that capability back; nothing refuses such a
delivery, and this says that it is wider than the scope its owner chose. Only
paths are compared: a removed file written again under another name is not
found. The report site of such a delivery says it too, in one line above its
graph: how many files of how many removed capabilities the delivered code holds
again (`summary.scope_drift` of `data.json`: the record is two counts and names
no path and no capability).

What the check does not see: a name fetched from a registry by a string, a
module imported by a call (`importlib.import_module("pkg.gone")`,
`__import__("pkg.gone")`: only import statements are read), a file named by a
path that is put together at run time, a directory named instead of its files,
a left-out source file that kept code names in a string, and a call that the
index gives to a class or to a variable and not to the file (one in a class
body, one in the value of an assignment): `runs_at_import` lists the calls of
the module itself. An import under `try: ... except ImportError` or
`if TYPE_CHECKING:` is found and marked `guarded`; a clause for every
exception names no failed import and is not read as a guard, and neither is
one that raises or exits. The mark says how the import is written, not that
every use of the name is safe without the module: a finding that is marked is
still listed, to be looked at. A selection that passes the check is not
thereby a scope that works; the frozen original checks decide. The pages say
so where they show the check, in one line: the selection page at the end of
its section on the check ("The check reads imports and references only, so
passing it is necessary and not sufficient: a selection that passes can still
fail when its job freezes the contract."), and the run page in the rule of its
stage-02 item **Scope check**, in the page's language. The marks reach the pages
too: the selection page counts the guarded pairs apart in the class's row, the
owner's own list marks a guarded finding and a guarded place, the form of an
import that runs a removed module, and the two marks of an undeclared pair, and
the run page has a line of the guarded pairs beside the pairs that can refuse. A
public page has the counts only.

## What the pages show

Inside the run page (the frame of its stage 02) the selection page opens on the capability
graph alone: the project's name, the two presets, the graph with its own controls and the
Submit. Everything else this section names (the summary, the test scope, the page's notes,
its section on the scope check, the planning notes, the chat) is one click away, at
**Show details**, whose label says how many notes wait there and, where performance acceptance
is on for what the project declares, how many of the project's performance claims the planning
notes list ("Show details · 2 notes · 5 performance claims"; "· no performance declared" where
the project declares none). Beside it stands how much the
selection keeps ("Kept 31 of 33"), since the summary that says so is folded away, and the graph's
canvas is as tall as the window it is framed in allows, not as a page that also holds a summary
and a chat. What holds a submission back is still said beside the Submit, whatever is folded. The page opened by itself, at the review's
own address, shows everything at once.

With a bound manifest, the selection page has two views of the same scope. The
**Tree** starts coarse, with broad domains beneath the project: click a node to
expand or collapse its branch, scroll or pinch to change the camera scale, drag
to pan. Search and `#node=<capability-id>` links reveal ancestor paths. The
relationship **Graph** draws the relations of the block among the same visible
nodes, each with its kinds and counts. Every capability lists its files and says
how many of them the index covers, so that a capability whose files the index
does not read is not taken for one that is related to nothing. Group selection
includes hidden descendants, and browsing never changes the scope that is
submitted.

The public view of a review, and every report built from it, carries the block's
classes and counts only: the provider and the tool's version, each capability's
three numbers, each relation's kinds and counts, the coverage. The places of the
relations and the hint edges are never part of the public view: they are for the
host agent, in the answer of the binding and in the binding report, and for the
owner, on the review's own page (below).

A verification bundle is no page and holds another form of the block: the
manifest as it was planned, so the block whole, with its digests, its source
binding (every source path with the file's digest, which the bundle's own
inventory names too), the tool's extraction version and the diagnostics. It
holds nothing of the store: no index, no binding report, no place of a relation
and no hint.

A page of a bound manifest also says what the selection breaks. Above the tree,
under "Kept code references what this selection leaves out", it lists each kept
capability that references a capability the selection leaves out, with the
counts by kind, how many of the references are written in a package's
`__init__.py` and how many import a whole module. References from ordinary files
come first, and the list changes at once when a capability is unticked. It is
made from the block's counts alone, so a shared page has it too (a report page,
whose scope is frozen, has not), and nothing is selected by it. It is the page's
own reading of the block and not [the scope check](#the-scope-check): it has no
classes, and it lacks what only the import table sees, such as an import
written inside a function.

Where those references are is shown only by a review that is opened on its
owner's machine, directly or inside the run page. There a relationship opens to
the list of its places (the file and the line, the kind, and the file and the
name it leads to), the pairs the index only guessed at stand under a heading of
their own, "HINTS · INFERRED, MAY BE WRONG", never among the relationships, and
a file the index has no entry for is marked in a capability's list of files.
The review service reads these from the binding report, keeps of them only what
names files and capabilities of the plan, and answers its own page alone
(`/api/structure`: a request that came directly over loopback, with the cookie
the page was given). The gateway of a public link does not forward that route,
so a public link, a public preview and a report page show none of it.

The run page shows the build as the stage-01 step **Structure index** and the
binding as the step **Bind to the index**. When a run has no index, or its
manifest could not be bound, the host agent marks the step skipped with the
reason and says so in its stage summary and in its final summary. The selection
page then carries, among its planning notes, the sentence "This plan is not
bound to a structure index: references between capabilities are not shown.",
and the line of the scope check beside it says, for a run without an index,
that it was made from the import table alone. A report page shows none of the
planning notes and has a sentence of its own instead: above its graph, the
report of a delivery says that its job ran without a structure index, or that
the job's manifest was not bound to the index its scope check read, each with
the reason where there is one. It says so from the job's own records
(`structure_index`, [below](#what-a-job-says-from-the-index)) and not from
anything the host agent said; of a bound job, and of a job that keeps no such
record, it says nothing. A
page that is asked to show a plan whose structure block an earlier
version wrote shows the plan without the block, with a notice that says so; such
a plan cannot be planned again or executed
([Records and installations of earlier versions](#records-and-installations-of-earlier-versions)).

## What a job says from the index

A job never opens the index and never starts the tool. A job whose manifest is
bound reads two things the first time it needs them, and keeps them in its own
directory (`structure.json`): nanolize's own import table of the original
(every Python import, also one written inside a function, with its line and
the names it imports) and the fact references of the binding report that was
written for its block. The report is looked for in the store of the job's
state, and found by its graph and ownership digests: the job's own plan has
another manifest digest once its tests are designed. From these the job says
three things, each only said: nothing more is lent, cut or ordered differently
for any of them.

- **To an author call, the original files its code refers to and it is not
  lent.** The index of the lent files (`.nanolize-rewrite/reference.json`) gets
  `not_lent`: each such file with how many places refer to it, the lent file
  and line of the first of them, the kind of reference and the name that is
  imported or used, and `kept`: whether the job keeps the file (another call
  writes what it implements, or every candidate holds it unchanged) or the
  selection leaves it out. The code that counts is the lent code of the call's
  own capabilities, for a call that writes one part of a large group that
  part's files; what the lent file of a dependency refers to is told to the
  call that writes it. A file of the call's own capabilities is never among
  them, also where a size limit kept it out of the call (the index counts
  those as before), and neither is a test module that a check runs by name. An
  import statement is one place, however many lines it is written over. No
  further file is lent: more lent files are more of the original in what an
  author writes.
- **To an author call, the names of its code that other kept capabilities
  use** (`relied_on` in the same index): for each lent file of the call's own
  capabilities the names that other kept capabilities import from that file
  (the import table; also a name the file only passes on) and the definitions
  in it that their code calls, extends or uses (the binding report), each with
  those capabilities. Without a binding report the imported names alone. A
  name imported from a package counts for the package's `__init__.py` only
  where that file has it, as far as its text says: its own top-level code
  binds it, or a module it imports with a star hands it on. A name the file
  does not have is taken for a submodule that has no source file here (a
  compiled extension, a module that a build generates), which the import
  system finds beside the file: it is no name of the file, and an author who
  bound it there would stand in its way. Where the text cannot say, the name
  is told: the file binds `__getattr__`, it names `globals`, `locals`, `vars`,
  `exec` or `sys.modules` at its top level, it imports with a star from a
  module that is no source file of the plan's original (one outside the
  repository, a test, an extension, a file that changed since the plan), or it
  cannot be read. A name that is bound in a way no text of the file shows
  (another module sets it as an attribute of this one) is not told. A name
  imported from a module that is no package is always one of that module's
  own.
- **To the controller and in the delivery, the scopes of one dependency layer
  whose original files refer to each other** (`scope_references`: `pairs`, for
  each ordered pair the layer, the two scope ids, the number of places and file
  pairs, whether the other refers back, and which of the two sources says so;
  no path; at most 40 pairs, those with the most places, and `omitted_pairs`
  for the rest). The layers come from the declared dependencies and, between
  the parts of a group that is cut by its files, from what those files import
  as the plan holds it (in a job whose plan does not say how it is cut, each
  part comes after the part before it), and the scopes of one layer are written
  as independent; this says where the code disagrees.
  The section is in a round's context once the contract is sealed, and the key
  is in the delivery's result, only when there is such a pair.

Hint edges are never read by a job. A bound job whose binding report is not
found has the import table alone, and one whose original could not be read as
a repository has the report alone; the source that is missing is looked for
again by the next call. Nothing of this stops a job or an author call. What
was read is on record: each author call's record in the job directory says
which sources the job had and how many files and names the call was told
(`structure`, or the name of the error for which it was told nothing), and the
delivery's result of a bound job says which sources the job had
(`structure_sources`). A job whose manifest has no block reads none of this
and is told what it always was.

A delivery says whether its job had a structure index at all, where the job
knows: `structure_index` in the result, `{"state": ..., "reason": ...}`, which
`execution_job_status` returns with the finished job. The job reads it from
what it holds itself, the manifest it ran on and its own record of the scope
check that its Submit made (`scope-check.json` in the job's directory); nothing
a host agent says enters it.

- `bound`: the manifest carries the block of a bind. `reason` is null.
- `unbound`: the scope check of the Submit read an index, and the manifest
  carries no block. `reason` is `bind_missing` where the manifest could have
  been bound, and otherwise why a bind refuses it: the bind's reason
  ([the table of Bind a manifest](#bind-a-manifest)), or `manifest_refused` for
  a manifest no bind takes. The check may read an index by its rows where a
  bind, which goes by the receipt of the store, answers `index_not_current`.
- `none`: that check read no index. `reason` is null where the review had read
  none: a Submit is then checked without an index, whether the store held none
  or one the review could not use (the review's own record says which).
  Otherwise it says why the index the review had read could no longer be used
  at the Submit (`index_not_current`, `index_unreadable` and the like).

A result without the key is of a job whose review made no check: the manifest
carries no block and the job keeps no record of a scope check, as the jobs of a
review that asked for none (`nanolize review` on the command line) and of an
earlier version, or its check could not be made. Nothing then says whether an
index was built, nothing is claimed, and such a result is key for key what it
was before.

The report site carries the state in its summary
(`summary.structure_index` of `data.json`) and says `unbound` and `none` in one
sentence above its graph. The record is a state and a code: no path, no file
name and no finding of the check. For `none` the summary also carries
`without_index`, and the sentence names it: the classes that the scope check of
the Submit did not make for want of an index (`missing`) and the ones it made
from the import table alone (`reduced`), as the job's own record of that check
lists them. They are the names of the check's classes and nothing else of the
record, said by the labels the selection page gives them; the result of the
delivery keeps its two words.

## Privacy of the store

The store, `<state_root>/code-index/<tree id>/`, holds the index (`codegraph.db`),
the build's `receipt.json` and `status.json`, its log and the binding reports.
The index holds the names, signatures and docstrings of the whole original, its
tests included, and the binding report holds file names and lines. A job's
author must see no test, so the store is private to the host agent, to the
job's own code and to the review service, which shows the page on its owner's
machine the places of the binding report and nothing else of the store:

- a job's sessions are kept from it like from the job's state: the profile of a
  Codex session denies it
  ([what a Codex session may read](graph-rewrite.md#what-a-codex-session-may-read)),
  a check's sandbox covers it, and the settings file the entry skill writes for
  Claude Code sessions names it in `hide`. The same holds for the whole reports
  of the plans' scope checks beside it (`<state_root>/scope-checks/`), and for
  the sessions and checks of a fork (`nanolize job-fork`): a fork is kept from
  the state of the job it was forked from, wherever the fork itself lies. (A
  fork of a fork that was made with an output elsewhere names the fork it was
  made from, not the first job's state.);
- while an index is built, a copy of the whole commit, tests included, lies in a
  scratch directory of the build (`nanolize-code-index-<account number>/` in a
  temporary directory). A check and a Claude Code session get empty temporary
  directories, which covers it; a Codex session is denied the temporary
  directories and, where one of them stays open to it, the build's directory
  itself. Two cases are not held: a build whose process had another temporary
  directory than the job's worker and than the machine's (the worker does not
  know that place); and a Codex session whose temporary
  directory is not closed whole (it holds the account's home directory, or
  an environment in it stays readable for that session) and that started
  before the account's first build there made the directory, which can read it
  while that build runs;
- a sandbox closes what is there when its session starts. The store is made by
  the first build into a state directory: in a review's state, where the store
  lies beside the jobs' directory, a build into a state that has none, made
  while a session of a job of that state runs, is open to that session until
  it ends. A run builds the index before it starts a review, so its own jobs'
  sessions start after the store is there;
- no file of it is copied into an authoring workspace, a knowledge package or a
  public page, and nothing of it is committed. What a job says to an author
  from the binding report
  ([What a job says from the index](#what-a-job-says-from-the-index)) is about
  the code that author is lent: paths of the original's source files, lines of
  lent files and the names those lines import or use. No test, no hint edge,
  no docstring and no place of the store is among it. The job reads the store
  only where its sessions' boundary names it (a state with the controller's
  registry);
- the state root lies outside the repository, and a build refuses one inside it.

The tool itself is kept in nanolize's own cache, outside every repository and
every agent's configuration directory. A `.codegraph/` directory that a user's
own use of the tool left in a repository is skipped like other private
directories: never inspected, measured, copied or committed.

## Select scope, then independently rewrite

The usable core and its dependencies start selected; the editable All features preset selects everything. The user may explicitly exclude optional modules
while preserving the required core and dependency closure. `--retain` of
`nanolize plan` sets the advisory size target relative to the entire original source and configuration
token inventory; the browser has no slider. It does not remove capabilities. The
original's file ownership is evidence, not a prediction of rewritten code size.

Present the graph even when the user asks only for a percentage. The
understanding/verifier role may read original source and tests. A fresh author
receives the selected functional contract in an empty workspace, and the job lends
it, read-only for each call, the original's source of the capabilities that call
works on. Do not pass original tests, the index, its binding report, excerpts
taken from them, or the source-reading conversation to that author: what it reads
of the original is what the job lends. See
[graph-guided rewriting](graph-rewrite.md) for the complete role separation.

For a static page, export its selection and use the existing planner:

```bash
nanolize plan /path/to/original --capabilities /path/to/run/bound-capabilities.json \
  --selection /path/to/run/selection.json --output /path/to/run/plan.json --json
nanolize scope-audit /path/to/original --plan /path/to/run/plan.json --json
nanolize scope-baseline /path/to/original --plan /path/to/run/plan.json \
  --output /path/to/run/original-baseline.json --allow-execution --json
```

Freeze original behavior before implementation. The verifier integrates the
fresh author's output while preserving original tests and inputs, then compares
it against that same baseline. To start from the browser, pass the bound
manifest to `nanolize review`; its configured Submit flow captures the
baseline before launching the author. A static page exports a selection;
it does not start a runner by itself.

Binding grants no execution permission. The owner-authorized `review` command
serves a live page with Submit on this machine only, behind the key in the link
it returns; `--public` publishes it when sharing is wanted. Source changes make
the bound manifest stale: build the index and bind again before freezing the
contract. After candidate changes, preserve the original's index, checks and
baseline as original evidence. An index of the candidate would be a separate
artifact; a job builds none.

## Combine planning with behavior and installation gates

An index does not prove that a retained workflow runs or that the package installs.
Review command entrypoints, default configurations, evaluation dependencies,
resource loading and runtime registration as well as static relationships.
For Python packages, supply explicit original checks and an installation recipe:

```bash
nanolize review /path/to/original \
  --capabilities /path/to/run/bound-capabilities.json \
  --state-root /path/to/private-state \
  --installation-checks /path/to/install-checks.json \
  --installation-python /path/to/python \
  --max-attempts 3 --allow-execution --json
```

Checks must cover selected source-bearing leaves directly. Mixed original checks
need separate retained-scope adaptations declared before baseline capture; keep
the original tests intact and record retired checks as out of scope. Every usable
retained original check must pass before the author starts. At least one retained
check compares output with the original; the agent remains responsible for
choosing meaningful, deterministic contracts.

Each candidate is compared against the same original baseline. A configured
installation recipe runs in a new environment outside the checkout, using
`{python}`, `{repo}` and `{environment}` and explicit installed-module constraints.
Installation evidence binds to that candidate's commit and source. A different
candidate cannot reuse the previous installation pass. Missing installation
configuration is reported as `not_configured`.

Authorized live jobs and standalone verification/report entrypoints repair
completed behavioral mismatches by default and rerun all retained checks within
the job's time and optional attempt limits. Standalone `--no-repair` opts out;
missing frozen or semantic context blocks repair explicitly. Unrun or inconclusive
checks do not trigger code repairs or count as passes. The index does not choose
verification commands, weaken expectations or replace the original baseline.
The report keeps source size, behavior, installation and coverage gaps separate;
passing selected checks never proves full upstream equivalence.

## Examples

```bash
python examples/run_understanding_demo.py
python examples/run_understanding_delivery_demo.py
```

These offline demos work on the small sample project in
`examples/structure_index/project` and on the **recorded index** of that project,
`examples/structure_index/index.jsonl`: the rows the pinned tool wrote for it,
kept as text, one JSON object for each row. The demos load those rows into a
database file and bind a reviewed manifest of the sample project to it
(`examples/structure_index/capabilities.json`). They exercise the binding, scope
export, frozen comparisons and retained regression detection. The delivery demo
also builds and installs a real minimal wheel and retains behavioral mismatches
and installation failures as failures. They require no model, network, GPU or
training, they never start the tool, and they do not claim to benchmark its
accuracy.

The sample project shows, on purpose, what nanolize reads from an index: names
re-exported by a package, a module imported whole that registers things when it
is imported, an import written inside a function, a star import, a class that
inherits across files, a C++ source with an include, a YAML file and a shell
script. Every test that needs an index uses this recording; no test runs the
tool.

For core selection, `required` means a permanent foundation, never a temporary full-scope request. Review composite entrypoints by user workflow (for example, inference versus training CLI), preserving real dependencies without forcing unrelated commands to remain. `--scope all` explicitly retains the full feature set; changing the code target never changes scope. Only retained behavior is accepted and repaired.

## Records and installations of earlier versions

Earlier versions of nanolize used Graphify for this step. Nothing of it is
installed, run or read any more, and what those versions wrote is not migrated:

- **Manifests, plans and knowledge packages.** A manifest whose `understanding`
  block was written from a Graphify graph (`schema_version` 1) and a plan made
  from it are refused when they are planned, frozen or executed, with a message
  that says the record was written by an earlier version. A knowledge package
  that an earlier version exported is refused the same way when it is read,
  whether its manifest had such a block or not: the message names the sentence
  that every package of those versions carries among its limitations, and says
  to export the package again. Keep such a run with its
  matching runtime to read it; to work on the repository again, build the index,
  write or reuse the manifest without the old block, and bind it. A bind is the
  one operation that reads a manifest with the old block: it writes a new
  manifest file in which the new block stands in the old one's place and leaves
  the file it was given as it is (a plan and a contract conversion of that
  manifest refuse it; a manifest without an external contract whose knowledge
  library was built for the old block is refused by the bind as well, until the
  library is taken out and built again). Changing a
  label in an old record does not migrate or revalidate it.
- **Open reviews and running jobs.** The tools changed, and with them the
  operation contract: a review page, a saved selection or a job of an earlier
  version is refused by this one. Start a fresh review with a new state
  directory, and reinstall the plugin so that the agent gets the current tools
  and skills.
- **The entry option.** `graphify=on|off` no longer exists. `index=on|off|require`
  took its place; an entry line that still carries the old option stops and
  lists the supported ones.
- **Tools and commands.** `prepare_graphify` and `import_understanding`
  (`nanolize graphify-prepare`, `nanolize import-understanding`) are gone.
  `prepare_codegraph`, `build_code_index` and `bind_understanding`
  (`nanolize codegraph-prepare`, `nanolize code-index`,
  `nanolize bind-understanding`) took their place. There is no draft and no
  reviewed mapping any more: the host agent writes the manifest, then binds it.
- **Installations.** An environment that an earlier version installed under
  `~/.cache/nanolize/tools/graphify-<version>/` (about 250 MB each) is removed
  when the current tool is prepared and nobody used it for thirty days;
  `rm -rf ~/.cache/nanolize/tools/graphify-*` removes it at once.
- **Output directories.** A `graphify-out/` directory that is still in a
  repository stays skipped: never inspected, measured, copied or committed.

## How the pin is moved

nanolize does not follow the tool's releases. The version, the version of its
extraction rules and the content hashes of the four platform packages are
constants of `src/nanolize/codegraph_tool.py` (`VERSION`, `EXTRACTION_VERSION`,
`PACKAGES`), and no caller can name another version, package or source. An index
that another version built is refused, so moving the pin is an ordinary code
change with a comparison in it:

1. Read the new release's four `integrity` values from the registry and download
   each archive once, so that each value has been checked against a real
   download.
2. Run the check against the real tool on every platform at hand
   (`scripts/verify_codegraph_integration.py`;
   [Prepare the pinned tool](#prepare-the-pinned-tool) has the command and says
   on which platforms the present pin was run), and start the manually started
   check of the pinned tool for Linux x86-64. The script
   builds the index of the sample project with the new bundle and compares it
   with the recording, `examples/structure_index/index.jsonl`.
3. With a new release the recording will differ. Record the index again, and read
   the difference before it is committed: the definitions and their lines, the
   top-level imports, and `resolvedBy`. A value the table of
   [fact edges and hint edges](#fact-edges-and-hint-edges) does not name is a
   hint until somebody has measured it; check by hand the edges that changed
   class.
4. Change the constants, and the version wherever else it is written: the
   version a binding accepts (`nanolize.understanding`) and the version whose
   indexes the scope check reads (`nanolize.scope_check`), where those modules
   hold a copy of their own, this page, the two
   manuals and the sample project's own README. The tests hold the manuals and
   this page to the constants. Indexes and bound manifests of the earlier pin are
   refused afterwards and are made again.
