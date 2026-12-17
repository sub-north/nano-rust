# The project's performance claims

Reference for [nanolize-run](../SKILL.md), stage 01, step 10: how the list of claims is
written that a job with performance acceptance on (`performance=on`) holds its rewrite
to. A claim is what the project's own documents state about its performance, or what its
own benchmark code measures. The project's own benchmark command, which the manifest
declares, is another kind of claim: [what a host writes](owner-checks.md) has it.

**Find the places.** Call
`discover_performance_claims(path, output="<working root>/notes/performance-candidates.json")`.
It reads the files Git tracks and runs nothing, and it lists candidates: lines of the
README and of the documentation that speak of performance, benchmark code (files and
directories named for it, asv, pytest-benchmark, timeit, `benchmark_*` functions) and
lines of the CI and task configuration that name it. In a project of another language
it reads the source files line by line for the usual ways of writing a benchmark (C
and C++: Google Benchmark's `BENCHMARK`, Catch2, nanobench, `QBENCHMARK`; Rust:
`#[bench]`, criterion, divan; Go: `func BenchmarkXxx(b *testing.B)`; Java and Kotlin:
JMH's `@Benchmark`; C#: BenchmarkDotNet; JavaScript and TypeScript: `bench(...)` of
vitest, tinybench and mitata, benchmark.js, `Deno.bench`), and the build for what it
names: a target, a test or an option of CMake (also where the project keeps its
CMake files below `build/`), a script of `package.json`, a benchmark target of
`Cargo.toml`, a Gradle or Maven build, and one line of each shell script that starts
a program, a script or a tool's task named for measuring (`./bin/llama-bench`,
`python scripts/bench.py`, `make bench`, `cargo bench`). The answer holds the counts
(`summary`: `files` are the files Git tracks, `files_read` those that were opened,
which are the documents, the task configuration and the build files, and the source
files, which `files_read_by_language` counts by language), `complete`
and `warnings`; the candidates are in the file (`output_path`; `left_out` names what
the answer leaves to the file): read them there. The file has to lie outside the
repository that is read. Where the folder is a directory of a larger repository and
the working root lies inside that repository, the call is refused for the place:
name a new file in a directory outside that repository instead (your session's
temporary directory). Read the warnings first:
- `complete` false with a warning that names a file ("README.rst: 20 of 28 statement
  candidates are listed"; a file too large to read; lines too long to read) means
  that the list is short for that file: read that file yourself, to its end, for what
  the list leaves out. Only where the warning adds that those left out stand in
  blocks of code or of example output was nothing of the file's prose cut.
- "At most 150 statement candidates are listed: the list ends in docs/api.rst, with
  17 of its 33, and holds nothing of the 2 files after it (...)" means that the list
  is short from that file on: read that file and the files the warning names
  yourself. The documents nearest the root and, among those, the pages named for
  performance are listed first, so what is left out stands furthest from them.
- "At most 120 benchmark candidates are listed, and those that the table of idioms
  gave (other languages, the build, shell scripts) take the places that the others
  leave: 151 of them, of 9 files, are not listed: the list of them ends in ..., and
  holds nothing of the 8 files after it (...)" means that what a name, Python's forms
  and the task configuration gave is all listed, and that the lines of other
  languages' sources, of the build and of shell scripts are listed only as far as
  that file: read that file and the files the warning names for their benchmarks
  yourself.
- "N links were not followed" asks nothing of you: a link is never followed, and
  what it leads to inside the repository is listed at its own path.
- "N source files of other languages were not read: larger than ... bytes" names the
  files: as a rule they are generated or taken from another project, and then they
  ask nothing of you. Read one yourself only where its name says that it is the
  project's own benchmark or test program.
- A file that differs from the commit: a claim is held against the commit, so a line
  that is not committed cannot be quoted.
- Git tracks nothing below the folder, or could not be asked: an empty list beside
  such a warning is not the project's silence.

A benchmark candidate that the content of a file gave, and not its name alone, says
which way of writing it is (`idiom`) and, where the line names it, the task (`task`:
the function, the name a benchmark is registered under, the target, the script). The
finder reads lines and parses no language but Python, so it does not see a benchmark
that is registered over several lines or through the project's own macros, nor a
program that only prints what it timed. Two idioms stand in for those, in C and C++,
and both are hints: `function-name` (a function named `bench*`: a timing loop the
project wrote itself) and `program-mode` (a line of a program's usage text, or one
that reads its arguments, with a mode or an option such as `perf` or `--bench`, or
with a short option whose words say benchmark, as the `-b#` of lz4:
`test-backend-ops perf` is such a benchmark inside a test program). Where a project
has test programs of its own and the list shows no such line, search their usage
texts for `perf` and `bench` yourself. An idiom that lists only so many lines of a
file says in its reason how many there are ("1 of 11 such lines of the file are
listed"): read the file. A directory named for measuring that holds data and no code
is listed once, as data (results or inputs); what its pages and tables say is a
statement only where a document of the project says it.

A candidate is a place to read, not a claim. Read the candidates and the files they
point to, and look further where they lead: the page a README sentence links to,
when it is a file of the repository; the tasks a benchmark script takes; the file
that a reason names ("named in docs/development.rst"); the script that a workflow
runs ("a shell script starts llama-bench (named in .github/workflows/ci.yml)").
Documentation that is written
as docstrings is not looked at: where a page of the documentation only pulls in a
module (`.. automodule::`, the `:::` of mkdocstrings), read that module's own
docstring, the one at its top, for what it states, and quote it from the `.py` file.

**What can be a claim.** Two things, and nothing else:
- *A statement*: a sentence of the README or of the documentation that states a
  speed, a cost in time or memory, or a comparison of them, for code of this project
  ("about 60ns per iteration", "trains much faster", "adds no noticeable overhead":
  it needs no number). A sentence that only tells how a figure is measured, or how
  to time something, states nothing and is no statement: the method under the table
  of a model zoo, "to benchmark the network speed, run ...".
- *A task of the project's benchmark code*: what that code times under one name (a
  function, a method, an argument of a script). Benchmark code is code that a
  benchmark runner or a command of the project runs in order to measure: an asv
  suite; the functions that take pytest-benchmark's `benchmark` fixture; a script, a
  module or a directory that is named for measuring, or that the documents, a
  Makefile target or a CI workflow run for it (`tools/benchmark.py`, `benchmarks/`,
  `make benchmark`, a workflow named Benchmark). In another language it is the
  same: what a benchmark framework registers (a `BENCHMARK` of Google Benchmark, a
  `bench_function` of criterion, a `func BenchmarkXxx`, a `bench(...)` of vitest:
  the candidate's `task` is the name), and a program of the project that prints what
  it measured, by its own executable (`llama-bench`) or by a mode of another
  (`test-backend-ops perf`). The candidates of the build say how such a program is
  built and run (the target of CMake, the script of `package.json`, the benchmark
  target of Cargo): that is what the claim's `run` holds, and what a command claim
  of the manifest is written from ([what a host writes](owner-checks.md)). It is
  benchmark code wherever it
  lies, also below the tests. A timing helper inside an ordinary test is not (a
  `benchmark_*` function in a test file that someone runs by hand), nor is a
  performance test that asserts a bound: it passes or fails, so it stays a behavior
  check, whatever its file is named and whichever target runs it. Nor are the timing
  statements of an example or a timer in a utility script. The finder's reason says
  which it found
  where it can: "(in a test file)" and "(in an example)" for those helpers; for a
  file below the tests that is more than that, "(named in <file>)" with the document
  or the workflow that runs it, or no such words at all (a suite of
  pytest-benchmark, a script named for measuring).

**One claim for each workload.** A workload is one operation of the project whose
speed or memory the project states or measures: "one iteration of a default progress
bar", "training a model", "loading a batch". Write beside each candidate that can be
a claim the operation it is about. Three rules then make the list, in this order:

1. *The same operation is one claim, however many places time it*: in several files
   (a README sentence, a benchmark task, an example, a test); with another amount of
   work or other data (a loop of 1e5, of 6e6 and of 1e8 iterations; a parameter of a
   benchmark function that sets a size, a count, a number of repetitions or the
   input it runs on); on the processor and, where the code finds one, on a GPU;
   through another script or command that reaches the same code. A function that a
   benchmark task calls to do its timing is part of that task. An example or a test
   that times the operation is one more place of it: it goes into the claim, is
   never the place the claim cites, and is never a workload of its own. Two
   operations are different only where the project itself keeps them apart: another
   class or function of its API that does the work (the console bar and the GUI
   bar), a variant that has a statement of its own or a name of its own in the
   benchmark code (a bar with a fixed update interval, which the benchmark names
   beside the default one; a monitoring thread), another task of the benchmark code
   (train, eval, data).
2. *A statement goes into the claim of the benchmark task that measures it.* A
   statement and a task about the same operation are one claim, which cites the task
   (`"kind": "benchmark"`, with `"run"`), where the documents give the statement no
   way of measuring of its own. Where they do (the sentence, or the page it links
   to, gives the command, the configuration or the figures the statement rests on,
   and that is not the benchmark code), the statement is a claim of its own beside
   the task's: sourced at the sentence (`"kind": "statement"`), with that command as
   `"run"`. So is a statement that no benchmark code measures (a task that times an
   operation does not measure what a sentence states of its memory). A sentence and the
   page of the repository it links to are one claim, sourced at the sentence; the
   page's settings and figures go into `"measures"`, `"run"` and `"claimed_gpus"` (a
   link to the web address of the project's own documentation counts, where the
   page's source is a file of the repository). One sentence may back two claims when
   it states two operations ("60ns per iteration, 80ns with the GUI"): a claim for
   each, on its own capability.
3. *Benchmark code with more than five tasks gives one claim for each capability it
   measures, not one for each task.* Count the tasks of all the project's benchmark
   code that are left after rule 1 (a parameter is no task, nor is a task that runs
   no code of this project). Up to five: one claim for each task. More than five (a pytest-benchmark module of fifteen functions, a
   script for each class with a dozen timed methods, an asv suite of a hundred
   `time_*` methods): group the tasks by the leaf of the map whose code does the
   timed work, and write one claim for each such leaf. That claim cites the suite's
   file or the script, the one the documents' command runs where a leaf has several
   (`"kind": "benchmark"`; quote the line that defines the first task its
   `"measures"` names), and its `"measures"` names the two or three tasks that stand
   for the leaf, or all of them where it has no more: the ones the documents single
   out in words or with figures, else the most general ones (the operation the leaf
   is named for, before its special cases). The statements about those operations go
   into it by rule 2.

A project comes to a handful of claims this way, and the review refuses a list with
more claims than `max_claims` (10). Such a list has a claim for each place (rule 1),
a statement beside the task that measures it (rule 2) or a claim for each task of a
large suite (rule 3), or it lists what is no claim: merge by the rules, and pass a
higher `max_claims` only where the user asked for more claims than that. Three
shapes to hold your list against. A progress-bar library whose README states its
overhead per iteration, with an asv file of two timed functions, performance tests
in its test suite and an example script that uses timeit, has about four claims: the
default bar, the bar with a fixed update interval, the GUI bar and the monitoring
thread; not one for each asv parameter, test and timeit statement (the README's
sentence on the default bar gives no way of measuring of its own, so it goes into
the claim of the asv task). A detection library whose README says that it trains
faster and links to a benchmarks page with the command, the configuration and the
figures of that comparison, and which has a script with the tasks train, eval, data
and data_advanced, has five: the README's sentence with its page, and the four
tasks; not one for each function that times an operator in its test files, not two
for a function that runs on the processor and on a GPU, and none for a sentence
that says how to time the network. A serialization library with an asv suite of
forty `time_*` methods, from which the README's table of timings comes, has one
claim for each leaf those methods time, the encoder and the decoder: two, not forty,
and not a third for the table.

**These are no claims**, whatever the finder lists:
- a sentence that states no speed, cost or comparison: how a figure is measured, how
  to run a benchmark, what a parameter is for;
- a timing helper inside an ordinary test, the timing statements of an example or of
  a demo, a timer in a utility script (see above);
- a task that runs no code of this project (the bare loop a benchmark compares
  with, another library in a comparison), and a number that is another project's;
- rules for contributors ("a change must not slow it down"), release checklists and
  entries of a changelog;
- the documentation of a parameter or of a method that says what it costs or saves
  (also its order of growth, `O(log n)`), a warning that something is slow or not
  optimized, and advice to use one thing instead of another for speed: they declare
  no performance to keep, unless the project measures that with benchmark code of
  its own;
- a candidate that is not about the speed or the memory of this project's code at
  all: a name ("Faster R-CNN"), "performance" that means accuracy, the speed of a
  build or of an installation;
- a table that lists the speeds of many models or configurations (a model zoo), row
  by row, and the sentences above or under it that explain its columns; a progress
  line or a program's output in an example; a number about something else (a
  download size);
- the configuration and the CI steps that run the benchmarks: they have no task of
  their own;
- what a sub-project of the repository says of code that no capability of the map
  owns: name it in your summary.

**The fields of a claim**, all at the top level of one JSON object:

    {"id": "trains-faster", "kind": "statement",
     "source": {"file": "README.md", "line": 21, "quote": "It trains much faster"},
     "measures": "Training throughput of a Mask R-CNN R50-FPN, in images per second.",
     "run": "python tools/train_net.py --config-file configs/mask_rcnn_R_50_FPN.yaml --num-gpus 8",
     "capability": "train-loop", "device": "gpu", "claimed_gpus": 8}

A claim may also name `"command"`, the project's own benchmark command that measures
it (below).

- `"id"`: a short name of your own, unique in the list: `a-z`, `0-9` and `-`, at
  most 40 characters, not starting with `-`.
- `"kind"`: `"statement"` or `"benchmark"`, as the rules above decide.
- `"source": {"file", "line", "quote"}`: the file, relative to the repository's
  root; the line the quoted words start at, a number counted from 1 as the finder
  counts; and the words as the file has them: whole words, a few of them (ten
  letters or digits at least, 500 characters at most). A short line is quoted whole
  ("2x faster.", a row of a table, a `def` line: two letters or digits are then
  enough); for anything else that is short, take in the words before or after it,
  also over the end of the line. For a benchmark task quote the line that defines
  it: the `def` line of its function, the line that names the variant or, where no
  function defines it, the line that starts the timing. Runs of whitespace count as
  one space, so a quote may run over the end of a line. Quote the file's own
  characters. Only what marks an emphasis (stars, backquotes, an underscore at the
  edge of a word) or a link (its brackets and its target) may be left out, all of it
  or none (`It trains much faster` for `It [trains much faster](https://...)`);
  anything else the file has there, a tag or `&times;`, is quoted as it stands.
  Nothing from memory: a claim whose file does not hold its quote within five lines
  of its line is refused when the review starts.
- `"measures"`: one sentence, at most 300 characters, about the work that is
  measured ("Training throughput of a Mask R-CNN R50-FPN, in images per second");
  for a claim of rule 3, with the tasks that stand for the leaf.
- `"run"`: how the project itself runs it, at most 500 characters: its command for
  the task, as its documents, its Makefile or its CI workflow have it, written from
  the repository's root, with a placeholder where the project writes one. Where its
  command runs every task, write the command and after it, in words, the tasks the
  claim's `"measures"` names (`asv run (time_overhead, variant tqdm)`);
  where the documents name only a script, write the script with the arguments its
  own usage gives. Nothing from memory, and leave the field out when the project
  gives no way to run it.
- `"capability"`: the id of the leaf of the map whose code does the timed work:
  the trainer for training, the model for inference, the loader for a
  data-loading task, the bar's class for a bar. Not the benchmark script or the
  tool that calls it, nor the capability that tool belongs to, not a launcher on
  the way to it, not the package that only re-exports it, not a helper below it,
  and never a branch that only groups leaves. It is the leaf of the code that is
  timed, never that of the code that does the timing: where the helper a
  benchmark task calls to time something lives inside the package and is a leaf
  of its own (a class of `benchmark_*` methods beside the data loader), the claim
  names the leaf of what it times, the loader. Where the timed work runs through
  several leaves, name the one the workload enters first (the trainer, not the
  model it trains; the loader, not the mapper it calls); two claims may name the
  same leaf. The designers write the claim's benchmark for that leaf, in the
  leaf's own language: the language of the source files that leaf alone owns
  decides which benchmark generator is asked, whatever else the selection holds.
  A C++ leaf is asked of the C++ generator also where a Python script lies in
  the selection. Where the script is among the leaf's own sources, the leaf
  stays Python's unless less than a tenth of its own source is Python and the
  manifest's `build_shells` names a shell for the language that holds the most
  (JavaScript and TypeScript need none; a shell read from `Cargo.toml` or
  `go.mod` does not count here). The benchmark decides only when slowing
  what that leaf alone owns slows it. Write the id of the leaf of the timed
  operation all the same where that leaf can have no benchmark: do not move the
  claim to another capability to have it measured. The job lists such a claim
  with the reason, and the reasons are of three kinds:
  - not applicable, nothing of it is to be measured in this job:
    `capability_not_selected` (the leaf is left out of the scope) and
    `kept_as_original` (the job keeps the leaf's code as the original's, and
    the plan shows that this code reaches nothing an author writes: the
    manifest declares no dependency of it on such code, and the plan's import
    table or the structure index, which read its source, show none. So no
    rewrite could have made the claim's work slower. A kept leaf that reaches
    rewritten code, and one of which neither the table nor the index can say,
    is measured like any other: the answer's row says which, under `kept`).
    No gap of the delivery;
  - the job has no way to measure it with a designed benchmark:
    `language_without_designed_benchmark` (the leaf's own source is of a
    language no benchmark is designed for: none of the job's languages today),
    `no_exclusive_source` (the leaf alone owns no source file of a language
    the job knows), `no_build_shell` (C, C++, Rust or Go source, and the
    manifest's `build_shells` names nothing the job can build that language
    with; Rust and Go need none where `Cargo.toml` or `go.mod` stands at the
    project's top), `no_own_compile_unit` (of its own files only headers) and
    `no_node_test_runner` (JavaScript or TypeScript source, and the job's
    designed tests of it run under neither vitest nor Jest: no retained
    check and no `test_template` of yours starts one of the two).
    The project's own benchmark command measures such work in any language:
    declare it as a command claim and name it in the claim's `"command"`.
    Where the project has no such command, leave the claim as it is: the
    review's answer says this reason before Submit, the result lists the claim
    as not measured, and that is no gap. (Only what was said for the selection
    that is submitted counts so: the review's answer where the job is submitted
    with the selection the review opened with, else `performance_claims` of
    the Submit's own answer. The same reason found later, by a trial in the
    job, or one a claim gets because the job itself left its leaf out or kept
    it, is of a claim that should have been measured.);
  - it should have been measured and was not: `capability_groups_others` (the
    id is a branch whose leaves are selected: name the leaf),
    `capability_questioned` (the leaf you named would excuse the claim, and
    the claim's own source file belongs to, or imports, code of another
    capability that an author writes: the row's `points_at` names it; name the
    leaf whose code does the timed work), `exempted` (you
    exempted the leaf from tests), `internal_capability`, and what a design or
    a trial leaves (`designer_declined`, `too_slow`, `no_gpu_available`, ...).
    Where the job's comparison does not pass and no criterion fails (none was
    frozen or compared, or one stayed undecided), the delivery then has the
    gap `performance_not_measured`; where every criterion of the contract
    passes, the result lists this claim with its reason and has no gap.
  A claim that is not applicable, or that the job has no way to measure, never
  makes a delivery worse than leaving it out: do not drop a claim because its
  leaf cannot be measured. A claim of the third kind does where the job's
  comparison does not pass and no criterion fails: that is what the claim is
  listed for, so name
  the leaf that does the work and not one that would excuse it. The job holds
  the leaf you name against the claim's own source file where it can (a file
  of a capability, or one whose imports the plan lists): the row says
  `capability_checked` true or false, and false means that the leaf is your
  word alone.
  Where no capability of the map owns the timed operation's code (a sub-project
  the map does not hold), there is no claim to write: name it in your summary.
- `"command"`: the id of a command claim of the manifest (its
  `performance_commands`, the project's own benchmark command:
  [what a host writes](owner-checks.md)) that measures this claim's work. Write
  it where the claim's work is the program's or the whole library's, what the
  project's own benchmark program measures from end to end, and always where
  the claim's leaf can have no designed benchmark and such a command exists (a
  TypeScript leaf in a job without a vitest or Jest command, a C or C++ leaf
  without a build shell, a model that needs weights, a workload that cannot run
  with one GPU). Leave it out for
  a claim on ONE leaf that can have a designed benchmark (its own source is
  Python, C, C++, Rust or Go where the job has a build shell for it, or
  JavaScript or TypeScript where the job's designed tests run under vitest or
  Jest): that claim gets a
  benchmark file of a designer, which the job holds to that leaf by slowing the
  leaf alone, and a command would only say that the program as a whole got no
  slower. Both may stand for one project: the program's own benchmark as a
  command claim that the claims on the whole name, and designed benchmarks for
  the claims on single leaves. A claim that names a command gets no designer
  and is measured by that command,
  whatever language its capability is written in and also where the job keeps
  that capability as the original's: it is measured where the command ran on
  the original, its criteria are the command's numbers that are steady there,
  and the result says how they ended. Leave the field out for a claim a
  designer's benchmark measures. An id the manifest does not declare is refused
  when the review starts.
- `"device"`: the device the project's own measurement runs on, as the project
  runs it: what its default configuration or arguments, its command or the
  documents name. `"gpu"` when the timed work itself runs on a GPU there (a
  script that runs on the configuration's device, a GPU by default; a task that
  asks for `--num-gpus 1`; a statement whose figures are for GPUs). `"cpu"` when
  it runs on the processor (a data loader is `"cpu"` also where a multi-GPU
  script starts it), and where nothing says. Where the same work is timed on
  both, on the processor and, when the code finds one, on a GPU: the one whose
  figure the documents report, else `"cpu"`. `"claimed_gpus"`: a
  number, how many GPUs the documents name for this claim's own run (the "8
  GPUs" of a page belong to the statement's claim, not to a benchmark task
  beside it that the page does not run); leave it out when none is named. The
  job measures with one GPU whatever that number is, and a claim that cannot run
  with one is reported as not measured.
- No claim found: an empty list is a correct result. The job then does no performance
  acceptance and says that the project declares no performance.

**Before Submit, read how each claim will be measured.** The answer of
`start_execution_review` lists `performance_claims`, one entry for each claim in
your order: `way` is `"designed"` (with `language`: a test designer writes its
benchmark in that language), `"command"` (with `command`: that command claim
measures it) or `"none"` (with `reason`, one of the codes above, and
`reason_class`: `not_applicable`, `cannot_measure` or `not_measured`), and `said`
is the same in one sentence; the selection page ends each claim's line with that
sentence. It is for the selection the review opens with: a claim on a capability
the user deselects on the page becomes `capability_not_selected`, unless it names a
command claim. Act on it before
anybody submits:

- `reason_class` `not_measured`: correct what the reason names (name the leaf
  instead of its branch, take the exemption back) and start the review again;
- `cannot_measure`: where the project has a benchmark command for that work,
  declare it and name it in the claim's `"command"`, and start the review again;
  where it has none, go on, and say in your summary that this claim will not be
  measured and why;
- `not_applicable`: nothing to do. Say it in your summary.
- `way` `designed` with `language` `rust` is read from the plan alone: that a
  `Cargo.toml` stands at the project's top. Hold it against the readiness note
  `build_shell_missing` and the trial's `designed_tests.compiled`, which read
  the tree. A leaf they name gets no benchmark in the job: its claim ends
  `no_build_shell` after Submit and counts as one that should have been
  measured. Where the top `Cargo.toml` is a workspace without a package of its
  own, write `build_shells.rust` with the member's `crate` and `path` and start
  the review again. Where the crate has no library that a Rust program can be
  built against (a program alone, a procedural macro, a `cdylib` or
  `staticlib`), no entry helps: name a command claim in the claim's `"command"`.

Never leave a claim out of the list to get a cleaner answer.
