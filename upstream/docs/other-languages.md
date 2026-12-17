# Projects in other languages

What a project gets whose source is neither Python nor of the Node ecosystem: a Go module, a Rust crate,
a C library. [Node and TypeScript projects](node-projects.md) has what nanolize does for those; this page
has the rest.

## What every language gets

- **The intake and the plan** read every language. A structure index is built for the languages its tool
  parses, and the scope check reads the index.
- **Checks are commands.** Any command can be a check. One that writes a JUnit report where it is told
  (`{junit_path}`) has its cases compared one by one and counts as a behavior contract; one without a case
  report is compared by its exit status, or by its output.
- **A check may run a program that a preparation recipe builds.** The recipes run in the original's tree
  before the baseline and in a candidate's tree whenever it holds other files than its last preparation ran
  on, so the program a check runs is built from the tree it runs in. In a job with recipes, the program a
  check starts (the first word of its command, with a directory part), where it is a file of the tree that
  Git ignores, is the tree's own build: the baseline records its digest with the word `built`, no candidate
  of the job is held to those bytes, and the job's environment names it by its place: each tree builds its
  own. So is a word with a directory part after the first that names such a file (a program behind a
  wrapper, `timeout` or an emulator; a table the build generates), and a link the build left to its own
  product at either place. The path of a regular file among them stays the verifier's, and everything else
  the command names is frozen as the original has it (the test's source, a data file of the commit, and
  whatever the check declares among its `inputs`, a built file too). A candidate that does not build is a wrong candidate: where its recipes
  fail by their own exit, no check runs, every check has regressed (`candidate_not_built`) and a repair is
  told where the build failed; a check whose program the candidate's build did not leave has regressed the
  same way, with the program as its first word or behind a shell. Outside a job nothing builds a tree
  again: a capture and a comparison by hand, and a verification bundle (which states the bytes of the
  original's build, in a repository or in an unpacked archive alike), hold such a program by its bytes, as
  every file a command names.
- **No environment is prepared** by nanolize. `propose_test_environment` says so in `notes` and lists the
  manifests it found (`other_ecosystems`: `Cargo.toml`, `go.mod`, `pom.xml` and others). What the project's
  tests need is installed by a preparation recipe the host declares, and the toolchain is the machine's.
- **Tests are designed, and source is knocked out under them, for C/C++, Rust and Go** where the job has
  a build shell for the language ([designed tests](#designed-tests-for-cc-rust-and-go)). For source of
  any other language, and for C/C++ source of a manifest that names no build shell, no test of that
  language is designed and nothing is knocked out: a capability whose own checks pass on the original is
  rewritten, and the result says that those checks have no knockout evidence. A capability of such source
  alone is asked for pytest files where the job's command for one designed test file is taken for a pytest
  command (`check_validation` `test_template`, unless it starts vitest or Jest; with no `test_template`,
  the command of a retained pytest check), and for nothing where the job has no such command. A capability
  of which no check can be run is not rewritten under the default `untested` policy, and a job in which
  that is every selected capability stops at the end of the freeze.
- **What an author is told of a failed check** is which of its cases failed.
- **Performance acceptance measures the project's own benchmark in any language.** With `--performance on`,
  a benchmark command of the project (`go test -bench`, `cargo bench`, the bench program a C or C++ project
  builds) is a command claim of the manifest (`performance_commands`; one whose program is built first says
  how, with `build`), and a claim of the project names it in its `"command"`:
  [what a host writes](../skills/nanolize-run/references/owner-checks.md) has the fields. Benchmark files
  are designed besides for leaves of C/C++, Rust and Go source where the job has a build shell
  ([below](#benchmark-files-and-the-slowdown)). A claim on a leaf of any other language that names no
  command is listed as not measured (`no_exclusive_source`): the review's answer says so before Submit, and
  it is no gap of the delivery.
- **The keep rule** lists no compiled code as a candidate to keep in a project without Python source:
  there the files a compiler reads are the project's own source, not an extension of it.

## Designed tests for C/C++, Rust and Go

A job designs test files and scenario files for a leaf whose own source is C or C++, Rust or Go, in the
leaf's own language, and knocks the leaf out under them, as it does for Python and Node source.

### Which leaves

- **By leaf, never by selection.** The language of a leaf is that of the source files it alone owns: a
  leaf without Python source is of the language that holds the most of it. A leaf that owns Python
  source is a Python leaf, as it always was, unless Python is less than a tenth of that source and the
  language that holds the most is one whose build shell the manifest names: a thin Python wrapper over
  a C or Rust extension stays Python's, and a C++ leaf with one stray script is C++'s once its host has
  declared the shell. CUDA files (`.cu`, and `.cuh` as their header) are read as C++ source for this: a
  back end of such files with a generator script beside them is a C++ leaf, where it used to be a
  Python one (the script was all of its source that was read as a language's), and a review of such
  a selection asked for a pytest command. Whether a job then designs for that leaf is the build
  shell's to say: a shell that lists its sources reaches only the files it lists, and a CMake shell
  the files that its configured build compiles as C or C++ into what a designed file is linked with
  (`knockout_units_missing` for a leaf of other files, under both). What a CMake build compiles is
  read from the build's own record, so it is known once the tree was built: the trial before Submit
  and the job's design step each ask again after their first build of the tree. A project that is
  built without its device then gets no designer for the device's leaf, and the record says why. A
  file designed for code that the build leaves out cannot be shown to enter it.
  A leaf of C/C++, Rust or Go that the job designs for in its own language never gets
  a pytest or a vitest designer, whatever else the selection holds: one Python script among C++
  capabilities no longer makes them Python's. (Where the job cannot design for it in its language, the
  points below say what it is then: what it was before a job designed for these languages.)
- **Where the job has a build shell for the language** (below). A C/C++ leaf of a manifest without
  `build_shells.cpp` is treated as before: no designer of its language is asked, and in a selection
  whose one command for a designed file is pytest's it is asked as it always was.
- **More leaves than before.** A designer is asked for the leaves the baseline leaves without a valid
  test, as for any language, and also for every leaf of these languages whose tests are valid with no
  knockout of the leaf's code: its project's checks pass, and nothing can be knocked out under them, or
  one of them fails only once what a preparation built from the leaf's files is withheld, which shows
  that it needs the built product and not that it would notice a wrong result.
  Those checks keep counting whatever the design gives. It costs: the freeze of such a job has a design
  step also where it is started without any switch (google/uuid: 35 minutes and about 40 dollars of model
  calls that the same job did not have before), and `"design": false` in the leaf test policy
  (`check_validation`) turns the design off, after which these leaves count by the project's own checks
  alone. This changes the job of a Go or a Rust project
  on purpose, where a designer of its language would really be started: the tree gives the language a
  build shell and the programs that build it are there for the job. The review of such a project no
  longer says that no test is designed for it (`design_not_available`), its first design call runs where
  it used to end with `no_target`, and a job of it on a manifest with an external contract needs a
  runner for the designers like any other: without one it is refused at the Submit, where it was
  accepted before, and the refusal names the language and the capabilities the designers are needed for.
  Where no designer of the language could start (the toolchain is not there for the job, or the tree
  gives no build shell: a `Cargo.toml` that is a workspace without a package), such a project is what it
  was before a job designed for these languages: the note `design_not_available`, which also says what is
  missing, a Submit that is accepted, and design calls that end `no_target`; a call that names such a
  leaf says why it gets no designer (`toolchain_not_available`, `no_build_shell`), never that it simply has
  its valid tests. A job asks this once: a language that one design call found it cannot build designed
  files for (the record's `languages_not_designed`) is not tried again by a later call.
- **Not a leaf whose own source no knockout reaches.** Where a leaf owns source files of its language
  and the build shell builds none of them by itself (a shell of the kind `sources` whose patterns leave
  them out; a CMake shell whose configured build compiles none of them into what a designed file is
  linked with, which the build's own record says once the tree was built: the trial and the job's
  design step ask again after their first build), a file designed for it could never be shown to enter it. No file of its language is
  designed for such a leaf (`knockout_units_missing`; `knockout_units_unavailable` where the toolkit
  cannot say which files it builds): the readiness of the review names it before Submit, a design call
  that names it answers with that reason, and the record of the design lists it under
  `leaves_without_knockout`. It is what it was before a job designed for its language. A leaf whose
  code is all in headers is another case: nothing of it can be knocked out at all, a file is designed
  and accepted for it without a knockout, and the record marks such a file (`knockout_skipped`): it
  counts for the leaf without dynamic evidence, as the project's own checks of it do.
- **No original test to migrate.** An original test that could not stay as written is a pytest test. A
  leaf that is asked for files of its own compiled language is given none of them: they stay
  unverified, and the record of the design says how many each such leaf has
  (`original_tests_not_offered`).

### The build shell

What turns a tree into something a designed file is built against. The manifest names it by language in
`build_shells`, and [build shells](../skills/nanolize-run/references/build-shells.md) says what a host
writes there: the two kinds for C and C++ (`cmake` for a project with a CMake library target, `sources`
for one without CMake) with what each needs, and the fields of a Rust and of a Go entry.

- **C/C++** needs an entry: nothing of it is read from the tree. Without one, a leaf of C or C++ source
  gets no designed test and no knockout.
- **Rust and Go** need none where `Cargo.toml` or `go.mod` stands at the top of the project: the
  package's name and the module's path are read there. An entry is written only where the crate or the
  module is elsewhere in the tree, where the top `Cargo.toml` is a workspace without a package of its
  own, where the crate is to be built with features, or where a leaf of Rust or Go source also owns a
  Python script (by the rule above it is that language's leaf only once the manifest names the shell:
  the one that is read from the tree does not count for it). A crate without a library that a Rust
  program can be built against (no `src/lib.rs` or `[lib]` path; a procedural macro; a `cdylib` or
  `staticlib` alone) has no shell and can be given none: a designed file reaches the project through the
  crate's library, so the leaves of such a crate count by the project's own checks, and its claims are
  measured by a command claim.
- A shell that the language's toolkit refuses is refused with the manifest, in the toolkit's words
  (`build_shells.cpp: ...`).

### The files

| Language | Test file | Scenario file | How a case is written |
|---|---|---|---|
| C/C++ | `test_<name>.cpp` | `scenario_<name>.cpp` | with the macros of the verifier's header `nanolize.h`: `NANOLIZE_TEST(name) { ... }` with `NANOLIZE_CHECK(condition)`; `NANOLIZE_SCENARIO(name) { return <a std::string>; }`. A C project's designed files are C++ files too |
| Rust | `test_<name>.rs` | `scenario_<name>.rs` | as an entry of the list that `pub fn tests() -> Vec<(&'static str, fn())>` returns, which fails by panicking; of `pub fn scenarios() -> Vec<(&'static str, fn() -> String)>`. A case is written `("name", ...)` directly in that list, its name an identifier that is given once: a list that, when the program runs, is not the one the file's text shows is no list of cases, and the file's report says which fault it is (`unlisted_case`: a case that the text does not show so; `missing_case`: a case of the text that the list lacks; `invalid_case_name`; `duplicate_case_name`) |
| Go | `<name>_test.go` | `scenario_<name>.go` | as Go's own `func TestName(t *testing.T)`; with `nanolize.Scenario("name", func() string { ... })` from an `init` function of a package that imports the verifier's package `nanolize`. The first line of both is `//go:build nanolize`, so the project's own `go build`, `go vet` and `go test` pass them over |

They stand under `tests/nanolize_contracts/<leaf>/`. They are the verifier's files, and no author sees
them. A Rust file is safe there and nowhere else under `tests`: two directories below it the project's own
cargo never reads the file, while one directly in `tests`, or a `main.rs` in a directory of it, is a test
target of the project and breaks its `cargo test`. A designed C++ file is written in C++17: the compiler where the job's checks run may know no later
standard. A file of the project that a case reads (a model, a table) has to be in every tree the designed
file runs in, a candidate's too: a designer is told to read only what the project gives its users with
the leaf and to name each such file above the case, and a host carries such a file (the manifest's
`carry`) where no author is to write it. A file is refused before any build (`refused_before_build`) when its text registers no case,
defines a `main`, starts a process, opens a network connection, names the knockout's own switch, or names
what is the verifier's own in a tree or beside it (`.nanolize-compiled`, where it builds; `.nanolize-marks`,
where it keeps what of a tree is knocked out): a case runs in the tree, and a file that can tell that its
leaf is knocked out could fail without entering it. A test file with a case that nothing can fail is
refused too (`no_assertion`, with the cases): a knocked-out function ends a case's process, so a case that
only calls its leaf would be "killed" by the leaf's knockout and notice no wrong result. What can fail a
case is read in the file's text: `NANOLIZE_CHECK` or a `throw` in a C++ case, a failure through a Go
test's `t` or a panic, an assertion, a panic, an `unwrap` or an `expect` in a Rust case, in the case
itself or in a function, a lambda, a closure or a macro of the file that it uses (`assert()` and
`debug_assert!` do not count: an optimised build compiles them out). A scenario file asserts nothing
and is not held to this. No
gate reads what a file includes or imports of the project: that it uses only what the project gives a
user is the reviewer's to judge, and so is a file that reaches the verifier's directories by a name it
does not spell.

Nothing keeps a project's own build from compiling the designed files where it takes every source file
under `tests/` by a pattern (`tests/**/*.cpp`): they include a header that only the verifier has, the
project's own checks then fail in the capture after the design, and the design is dropped
(`designed_tests_break_check`). Go's designed files carry a build constraint and Rust's lie where cargo
does not read them; a C or C++ project whose build globs its test directory lists its tests by name, or
leaves `tests/nanolize_contracts` out of the pattern.

### A designed file as a check

An accepted file is a check of the contract, as a Python one is. The manifest stores it as words that
begin with `nanolize-compiled` (`nanolize-compiled run --language cpp --kind test --shell {...} --report
{junit_path} -- <file>`): no interpreter and no path of a machine, and nobody starts these words. The job
builds the file in its own process, with the build shell and the verifier's runner, into
`.nanolize-compiled/` of the tree, which is never committed and never counted, and outside the check's
time. It then runs the program that was built: one process a case. A test file's JUnit report is compared
case by case; a scenario file's recording (the text a case returned, what it wrote to standard output and
to standard error, how it ended where it did not return) is compared as a Python scenario's is. A build
that fails, takes longer than its limit or finds no toolchain is a result of its own, which every reader
can tell from a failed case.

The programs of a build and the program that was built are code of the tree, and run under limits: 4,096
more processes of the account, and nine tenths of the memory of the machine or of the batch they run in.
One that passes a limit is ended with all its processes. A build that was ended so could not be made on
that machine (a check that could not be launched); a run that was ended so has the status
`limit_exceeded`, which is never a pass and is no failure an author is asked to repair. A program whose
runner could not do its work (no place for its report, no temporary file: exit status 2 of a C, C++ or
Rust program) brought no case to a verdict, and is a check that could not be launched as well.

Of a candidate's build that fails its author is told the file and the line of its own code, the kind of
error (`CompileError`, `LinkError`) and how many names the linker found defined nowhere
(`undefined_references`: a candidate that dropped what a designed file calls fails there, with no line of
any file), never what the compiler wrote. A candidate whose source file, header or CMake file names the
verifier's machinery (its macros and names, its files, the hook of the knockout) or changes the way its
programs are built (a command of CMake's defined again, code put off to the end of the configuration, a
launcher in front of the compilers) where the original's files do not is told so as a defect
(`test_machinery_referenced`), as a Python candidate that names the test runner is: its check results are
no evidence until that is taken out. So for a Go or a Rust file that names what its toolkit's programs
are made of (the verifier's package or crate, the knockout's switch, the slowdown's marks, the build
directory), and for the files those programs are built by (`go.mod`, `go.work`; `Cargo.toml`, `build.rs`,
a cargo configuration).

### The environment of a designed file

A designed file is built and run with the environment (`env`) of the first retained check that the
manifest maps to a leaf of that language, or to a capability above one, and runs within that check's
time limit; its build has a time of its own, outside it (1800 seconds:
`verification.BUILD_TIMEOUT`). So give the
project's own checks of that language their toolchain in `env`: a `PATH` with the compilers and `nm` (and `cmake`
for a build shell of that kind), with `go` or with `cargo`; `CARGO_HOME` and `RUSTUP_HOME` (a crate with
dependencies from a registry or from git needs them in that `CARGO_HOME` before the job: a designed file is
built as a check runs, without a network, and with `CARGO_NET_OFFLINE=true` beside it cargo builds from
what is there and names what is missing instead of trying the network); for Go `GOCACHE` under
`cache_directories`, as [below](#the-checks-environment-and-the-compile-cache), and for a module with
dependencies the module cache (`GOMODCACHE`, or `GOPATH`), which Go does not find otherwise in a check's
own home directory and without a network. Where no such check is retained, a designed file
has what every check of the job runs with. The `env` of the project's own checks is the one place for
the toolchain's variables: the build before any designer, a designer's own build of its drafts (a
session inherits none of them), every designed check and every knockout then have them.

Before any designer is asked, one file with one passing case is built and run for each language, where
the job's checks run and where a designed file stands. Where the programs that build the language are not
there (`toolchain_not_available`), or the project does not build with its build shell
(`build_failed_on_original`, with the compiler's places: `file:line:` and the compiler's word), the leaves
of that language get no designer of their language: each is what it was before a job designed for it,
asked with the command for one designed test file where that asks it (in a Python project with a Rust or Go
extension, for pytest files), and one event says what became of them. Where it builds, the same file is built once more in a tree that holds
what a candidate holds: the files of the selected capabilities and what every candidate keeps of the
original, made by the step that makes a job's candidate of the files an author is asked for (the
selection's sources and the project's dependency files: a crate's `Cargo.toml` is an author's to write,
where a Go module's `go.mod` is the verifier's). The original holds files that such a tree does not: those
that no capability owns, no author is asked for and the manifest does not carry. A build that fails there
(`shell_fails_in_edition`) ends the design of that language: where the build's own words name one of those
files, the failure names it and says that the manifest has to carry it; where they name none, it says what
the build said last and asserts no missing file. What the original's preparation left beside the source (a
generated header, a built table) is no file of the commit and none to carry: the tree is lent it, as the
design's own tree is, and a candidate's own preparation makes it. The record of the design says why for each of them, and they stay
what they are without designed tests: their project's checks count as before.

Both are said before a job is submitted. The readiness of the review has a note for the leaves of a
language the job has no build shell for (`build_shell_missing`: no test file and no benchmark of their own
language is designed for them, with the word of the manifest to write). And the trial builds the same file with one passing
case for each language and says in its record which leaves a job will design for
(`designed_tests.compiled`: `designed`, and where it is false the `reason`, `no_build_shell`,
`knockout_units_missing` or `knockout_units_unavailable` (no knockout reaches the source those leaves own),
`toolchain_not_available`, `build_failed_on_original` or `not_collected`, with what the build said last).
The readiness has a note for the leaves whose own source no knockout reaches as well
(`knockout_units_missing`, with each leaf's files).
Where the file builds against the original, the trial builds it in a tree that holds what a candidate holds
too, and goes on where a job's design stops: it adds each file of the original that the build named and
the tree lacks, and builds again (a build system that stops at its configuration stops there each time),
until the file builds, the build names no such file, or a number of builds and the trial's time are over.
Its record then lists every file the manifest has to carry (`edition.carry`, and `shell_fails_in_edition`
as the reason a job would design nothing as the manifest stands), and says what was not resolved; the
review's receipt has their number and the list with the files of one directory taken together.

A designer builds and runs its drafts in its own session, with `sh .nanolize/run_designed.sh test <file>`
in its workspace (`scenario` for a scenario file). That needs the toolchain where the sessions run; a
session without it answers with its files as written. The script sets what the toolchain reads of the
check's `env` and unsets what names a directory a build writes (`GOCACHE`, `GOTMPDIR`, `CARGO_TARGET_DIR`,
`TMPDIR`, a compiler cache's directory): a session cannot write into the job's directories, and a draft is
built below its own workspace. What a session builds is the session's own: the
job builds every file again where its checks run, which may be another machine with another compiler,
and a file that does not build there is refused with the compiler's places.

### The knockout

A designed test is a valid test of its leaf only when a case of it that passes on the original fails
with the leaf knocked out. A case may pass through other leaves on its way, and then fails under their
knockouts too (the knockout of a leaf that everything is built on fails the tests of every leaf above
it): what makes it a test of its leaf is that it enters that leaf's own code. For compiled code that is: every function compiled from the source files the
leaf alone owns ends the running case the moment it is entered. No worktree is changed, the original's or
a candidate's, and what a program runs before a case starts runs as written (static initializers, Go's
package variables and `init` functions), as under the Python and Node knockouts.

| Language | How | What is changed | As fine as |
|---|---|---|---|
| C/C++ | a compiler launcher of the verifier's adds `-finstrument-functions` where the leaf's source files are compiled: every function of them calls a hook when it is entered, and the runner's hook ends the process while a case runs | nothing of the tree, only the compiler's options | a source file |
| Go | Go's own parser finds where each function body starts, and a statement is put there that ends the process with status 86 while a case runs (no panic: a `recover` of the project would take one for an error of its own) | copies outside the tree, given to the build as an overlay | every function of the leaf's files |
| Rust | a statement is put where each function body starts, which asks the runner whether a case is running and ends the process with status 86 if so (no panic, which a `catch_unwind` of the project would take) | a copy of the tree, never a worktree | every function of the leaf's files |

A knockout is one more build, in which only the leaf's own files are compiled again. It is applied to the
checks the verifier builds, the designed files of the leaf's language, and to no other check. What a
pair of a check and such a leaf says where no knockout ran for it:

- `check_not_built_by_verifier` (`not_assessable`): the leaf has files to knock out, and this check is
  none that the verifier builds for its language (one of the project's own, a designed file of another
  language). The check counts for the leaf as it did before a job designed for these languages.
- `no_own_compile_unit` (`not_assessable`): the leaf alone owns no file that a build compiles by itself
  (its code is all in headers). Every check of it, a designed file's too, counts without dynamic
  evidence, and the coverage says so (`selected_leaf_knockout_not_assessable`).
- `knockout_units_missing` (`error`): the leaf owns source files of its language of which the toolkit
  names none as a file it builds changed. A check the verifier builds is then no valid test of the
  leaf (`knockout_not_run`), never one that counts without evidence, and one issue names the files
  (`leaf_knockout_units_missing`). `knockout_units_unavailable` is the same where the toolkit could not
  say the leaf's files in this tree at all. No file is designed for such a leaf (above).
- `knocked_build_failed` (`error`): the project did not build with the leaf knocked out.

The compiled columns of a knockout matrix run one after another in one kept copy of the original a
language, each with an incremental build. A check that left the copy changed is said so on its pair
(`"put_back": true`): the copy was put back to what the export wrote before the next column ran, and the
verdict of that pair stands. What a knockout does not
reach:

- **C/C++**: a header is no unit of a knockout, since its code (an inline function, a template) is
  compiled into the files that include it. So a leaf whose code is all in headers has nothing to knock
  out, and the functions a knocked file takes from the headers it includes get no hook (GCC leaves them
  out by file; Clang has no such list, and the hook is put in after inlining there). Whole-program
  optimization is switched off for a knocked file.
- **Go**: a function written in assembly, a file that uses cgo and a function marked `//go:nosplit` are
  left as they are.
- **Rust**: a `const fn` is left, since it may run at compile time, and so is a function inside a
  `macro_rules!` definition, whose text is a pattern; a function inside a macro's invocation is reached.
  The statement needs `unsafe`, so the knocked build caps the lints of a crate that forbids it.
- **All three**: a knockout shows that a case entered the leaf's functions, not that it would notice a
  wrong result. A test that calls no function of the leaf and only reads its constants or tables passes
  with the leaf knocked out, and is no valid test of it.

### Benchmark files and the slowdown

With performance acceptance on (`--performance on`), a leaf of these languages that is asked for
benchmarks (the capability of a claim under the scope `declared`, every selected leaf under `leaves`)
gets them in its own language, from the same designer sessions: `bench_<name>.cpp`, `bench_<name>.rs`
or `bench_<name>.go` beside the leaf's designed tests, built with the leaf's build shell into a program
of the verifier's that reports as the Python benchmark runner does. There are no count files of these
languages. [The rewrite workflow](graph-rewrite.md) has the whole of it under "Benchmark files of other
languages"; what a host should know:

- **No command for a pytest file is needed** where the benchmark targets are all leaves of these
  languages. A selection with Python targets too needs it for those: without it, or where it starts no
  Python interpreter, the Submit is refused, and the review's receipt says so when it starts
  (`submit_refusals`). Where the command is there and cannot be used in the job (the test runner it
  names is not installed where the checks run), the Python targets are not measured (`design_not_run`),
  and the leaves of these languages are measured all the same.
- **No build shell, no benchmark**: `no_build_shell`, for the leaf or for each of its claims. A leaf of
  which nothing can be slowed alone says `no_own_compile_unit`.
- **A build is no part of a measured time.** A benchmark file is built against the original and against
  each candidate where the measurement runs, before the first run there, and a node is asked for the
  builds' time beside the runs'. Two builds of one source do not run alike (ten to fifty-six percent
  apart was measured on short workloads of a large C++ project): a candidate is held against the better
  of the two builds of the original, what the other differs by widens what a candidate is allowed, and
  the allowed difference of these languages is never under 20%, whatever the tolerance says.
- **Half a second a sample, and a processor of its own.** A workload of a benchmark file of these
  languages is called so often in a run that its timed calls take about half a second together. Where
  the job's checks run in a scheduler's allocation (the measuring process has fewer processors than the
  machine), the runs are also confined to one processor that the measurement holds for itself, as the
  runs of a command claim that declares `cpus` are; a build is not confined. On a machine that every
  process shares nothing is confined: a run that cannot leave its processor is held up by whatever else
  is put there. Where no processor could be had for the measurement alone its record says
  `cpus_shared`. A workload that starts threads runs them on that one processor; what the project says
  of scaling over processors is measured by a command claim.
- **A build that fails**: on the original at the freeze it is the file's own fault, told to its designer
  with the compiler's places or, where the build named none, with the end of what it printed
  (`build_failed_on_original`: a toolchain that finds no compiler in a confined check's home says so
  there); on a candidate every benchmark of the file is
  an `error` with `build_failed` (`build_timed_out` where the build took longer than a build may), so a
  candidate that does not build passes no criterion, and its author is told the compiler's places in
  the files the author wrote.
- **A run is a step under limits**, as a command claim's, and so is every program of a build: one that
  starts more processes or holds more memory than a step may is ended and says `over_limit`. That, and a
  toolchain that is not there where a measurement runs (`toolchain_unavailable`), decides nothing on any
  arm: the benchmark is undecided, on the candidate's arm too.
- **A candidate brings no compiled file.** Where a job builds candidates from their source, a draft that
  is an object, an archive, a library, a program or byte code by its content is refused as a problem of
  the draft (`compiled_file`), unless the original holds the same bytes at the same path; and the tree a
  benchmark file is built against is swept by the same rule.
- **A case's own process tells its numbers**, and the runner checks them before it writes them: another
  number of calls than was asked, or a time that is not finite or is negative, is an error of that case
  that says `invalid_record` (C/C++ and Rust files).

A benchmark is a criterion only after it noticed its leaf slowed, as for Python, and the slowdown
changes no worktree:

| Language | How the leaf is slowed | As fine as | What it does not reach |
|---|---|---|---|
| C/C++ | its own source files are compiled without optimisation | a source file | what a header gives (an inline function, a template): it is compiled into the files that include it |
| Go | every function of its own files takes its time twice, by a statement at the start of each function body, in copies given to the build as an overlay | every function of the leaf's files, a neighbour's file of the same package left as it is | a function written in assembly, a file that uses cgo |
| Rust | the same, in a copy of the crate | every function of the leaf's files, a neighbour's file of the same crate left as it is | a `const fn`, a function inside a `macro_rules!` definition |

For C and C++ the slowed arm is a build of another kind, and builds differ of themselves: a workload
counts as one that measures its leaf only where the slowed build is slower than the better build of the
original by 50% at least (more where the two builds of the original differ or the allowed difference is
wide); below that it says `slowdown_not_detected`. A leaf that does not build with its files compiled
so says `slowed_build_failed`, and nobody is asked for a benchmark of it again.

For Go and Rust the statement also counts: a workload during which no call went into the leaf's files
says `leaf_not_entered`, a counted fact and not a reading of the clock, and is no criterion.

For Go and Rust that statement costs some tens of nanoseconds at each call into the leaf's files,
whatever the factor. So the two builds of the original that a trial compares the slowed one with carry
the same statement and spend nothing, and the three differ by the slowdown alone. A workload that makes
millions of calls of a function of nanoseconds runs many times longer in such a build than it does for
a user (up to eighty times was measured on real crates), so what the contract says of a workload (how
often it is called in a run, what one call takes, whether a call is short enough) is fixed on the
project as it is built, which is what every later comparison runs, and the trial's builds get calls
and time limits of their own. Only a workload whose call would take longer than a minute in the
trial's builds is refused for it, and its designer is told why.

## Rust

- **The project's own checks must not build in the tree.** `cargo` writes `target/` into the tree it
  runs in and, for a crate without a committed lock file, `Cargo.lock` too. The baseline's guard reads
  the shared libraries cargo builds there (its procedural-macro crates), and a `Cargo.lock` that Git
  does not ignore, as the original having changed, and the job pauses (`OriginalChanged`). So a check
  that runs `cargo test` copies the tree and runs cargo in the copy; or it sets `CARGO_TARGET_DIR` to a
  directory under the manifest's `cache_directories` and the project's committed `Cargo.lock` is carried
  (`carry`), so that cargo finds a lock file in every tree and writes none. A crate without a committed
  lock file needs the copy. The designed files are built by the verifier in its own directory and write
  nothing into the tree.
- **Carry `Cargo.toml`.** No capability owns a crate's manifest, and nothing makes it the verifier's as a
  Go module's `go.mod` is: a candidate holds one only where its author writes it. With the manifest's
  `carry` naming `Cargo.toml` (and a committed `Cargo.lock`), every candidate holds the original's, and a
  designed file is built against the same crate, with the same dependencies and features, on the
  original and on a candidate. (Before any designer is asked, the job builds a file in a tree that holds
  what a candidate holds, with the crate's manifest laid out as an author would write it: that says
  whether the shell builds there, not that an author's manifest will be the original's.)
- **A crate whose unit tests live in its source has no test file the verifier can hold.** Tests in a
  `#[cfg(test)] mod tests` of `src/lib.rs` are part of the file an author rewrites: nothing of them can
  be frozen, and a candidate's own copy of them proves nothing. That is the case designed Rust tests are
  for: they stand outside the crate, under `tests/nanolize_contracts/<leaf>/`, reach it through its
  public interface, and are the verifier's.
- **A target that `Cargo.toml` names must be in every tree.** Cargo refuses the whole manifest when a
  `[[bench]]`, `[[example]]`, `[[test]]` or `[[bin]]` entry names a file that is not there: every cargo
  command then fails in the reduced tree and on every candidate, the project's own checks and a `cargo
  bench` command claim alike. Nothing reads `Cargo.toml` for its targets, neither the scope check nor a
  conversion. So carry those files (the manifest's `carry`), and carry `Cargo.toml` itself where a
  target has to stay declared as the original declares it.

## Go

The table of ecosystems has an entry for Go: `.go` files are its source and `*_test.go` its tests,
`go.mod` declares a module and `go.sum` pins it. Both, with `go.work` and `go.work.sum`, are the
verifier's in a tree that declares a module, so every candidate holds the original's; an author is lent
`go.mod` to read.

A check whose program is `go`, whose command is `test` and which passes `-json` has the events its run
prints read as its case report: a package and a test name a case, a subtest under its own name, with the
status its ending event gives, and a test that started and never ended is an error. Such a check is
compared case by case and counts as a behavior contract, as one that names a JUnit report does. A command
without `-json` is one exit status. An output that was cut at its bound is no report, and says so.

A job designs test files and scenario files for a leaf of Go source and knocks the leaf out under them
([designed tests](#designed-tests-for-cc-rust-and-go)): a `go.mod` at the top of the project is all the
build shell it needs.

In a Python project that also holds Go code (a `go.mod` in a directory nanolize reads, and `.go` source),
`go.mod` and `go.sum` are the verifier's as well (`verification.verifier_file`): every candidate holds
the original's, and an author's own is left out.

### A package compiles as one

`go test` compiles every `*_test.go` file of a package's directory with every source file of that
package. A test file is no source of a capability, so it stays in every tree of a job, while a selection
leaves out the source files that only removed capabilities own (the scope baseline,
[job tools](job-tools.md#the-scope-baseline)). A selection that leaves out a capability whose names a
test file of a kept package uses therefore cannot compile that package's tests: the original fails every
check of the package once the selection is taken out (`fails_in_scope_baseline`), and no candidate
compiles them either. Where the test files of a package use the names of all its capabilities, make every
capability of that package `required`: the core preset then keeps the whole package.

The same holds for names that are not exported. A test file of the package itself (`package uuid`,
not `package uuid_test`) may use unexported functions, variables and types; it stays in every
candidate, and no author is shown it. A candidate that does not define such a name does not compile
the package's tests, and every check of the package fails on it. Find the unexported names that the
kept test files use, and state them in the contract of the capability that owns them, as part of
what a rewrite must keep.

### The checks' environment and the compile cache

nanolize prepares no Go environment: the checks run the machine's toolchain. Give each check, in its own
`env`, a `PATH` with the toolchain's `bin` and the variables Go reads (`GOPATH`, `GOMODCACHE`, `GOCACHE`,
`GOFLAGS`, `GOTOOLCHAIN`, `CGO_ENABLED`): a check otherwise inherits them from whatever process starts
it. `GOFLAGS` must not hold `-mod=mod`: with it the first `go test` rewrites `go.mod` (and `go.sum`) in the
tree it runs in, the baseline's guard reads that as the original having changed, and the job pauses
(`OriginalChanged`). `-mod=readonly`, or no `-mod` at all, is what a check needs; `-buildvcs=false` is
harmless. A confined check sees the machine read-only and cannot write the account's build cache, so `GOCACHE`
names a directory that the manifest declares under `cache_directories`. Each side of a comparison then
finds a directory of its own in its place, which starts empty (`check_sandbox`): the first check of a
side compiles the standard library again, and the checks after it reuse that. Where a node has no usable
bubblewrap, a check with a cache directory is not started.

### Installation steps

An installation step starts with `{python}`, `{node}` or `{npm}`
(`workflow.require_installation_programs`), and there is no placeholder for `go`. A Go module's step is
`{python} -I -c` with a short script that runs the toolchain with `subprocess`: it writes a consumer
module into `{environment}` (a `go.mod` that requires the module and replaces it by `{repo}`, and a
`main.go` that imports it and calls a few of its functions) and runs `go run .` there. `{repo}` and
`{environment}` are replaced inside the script as in any argument; a list with a `{python}` step makes a
venv, which is `{environment}`. A step gets only the machine's basic variables and its own `env`, so it
names Go's `PATH` and variables there as the checks do.

### Limits

- **The case report is what the test binary prints.** A `go test -json` check's cases are read from the
  command's output (`case_reports.read`), and that output comes from a binary built of the candidate's
  source. Nothing checks that the cases it reports are the tests that ran: a candidate whose code prints
  the lines of passing tests and ends the process (from an `init` function, before any test runs) passes
  every case it names. A knockout of Go source is applied under the designed test files alone
  ([designed tests](#designed-tests-for-cc-rust-and-go)), never under such a check: of the project's own
  `go test` checks nothing shows that the tests notice a broken function.
- **Names are not compared.** The delivery's comparison with the original compares a Go file by its path
  alone, and the conversion reads no Go source: what a user relies on is the checks' and the knowledge
  library's to hold.
