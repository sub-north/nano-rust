# What a host writes beside the capabilities

Reference for [nanolize-run](../SKILL.md): the steps a host writes for a job (preparation
recipes, installation checks), the manifest's fields for projects with model weights,
compiled code or a benchmark of their own, the manifest's word on capabilities that
are kept as the original's or left out, and the public names a conversion proposes without evidence. Each section says when the thing is needed, its form, and the rules a host
has broken in recorded runs. A step is written like a check: `name`, `argv`, and
optionally `timeout` (30 seconds unless named, 3600 at most), `env`, `network`,
`sandbox`, `gpus`.

## Preparation recipes: `prepare_checks` of `start_execution_review`

Needed whenever the project's code uses something that is not in the commit: a compiled
extension (C, C++, Cython or CUDA sources that a build compiles), generated modules, a
link to data. Without a recipe the checks of that code fail at import on the original,
and nothing ever compiles what an author writes. What Git ignores in the user's folder
is no substitute: neither the input worktree nor a job has it.

    [{"name": "build-extension", "timeout": 1800,
      "argv": ["<the test environment's python>", "setup.py", "build_ext", "--inplace"],
      "inputs": ["setup.py", "pkg/ext"]}]

- The job runs the steps in the order given, on this machine also where its checks run
  on a compute node: in the original's tree before the baseline, and again in each
  candidate's tree before anything observes that candidate. The working directory is
  the tree (`{worktree}` is its path), and a step keeps the network unless it says
  `"network": false`.
- Aim every step at the project's top-level build entry (`setup.py`, the build backend
  of `pyproject.toml`, a target of its `Makefile`), never at an internal file of the
  original (a source file, an object, the built module's file name): an author may
  rename and merge files, and a step keyed to such a name passes on a candidate without
  building anything, or fails for a file no candidate has.
- Build into the tree, never into the test environment, where every candidate would
  import the original's build. The environment holds what the build itself needs
  (`[build-system] requires`: setuptools, Cython, the headers of numpy).
- `inputs` names what the build depends on: the build's entry file and the directories
  of its native sources, relative to the repository's root, each written as it is. An
  absolute path, a placeholder such as `{worktree}` and a pattern such as `pkg/ext/*.c`
  are refused when the review starts. When every recipe declares its inputs, the job
  builds right after a save only where the save changed one of those paths, the
  candidate holds something of each, and every scope that owns files among them is
  written; otherwise it builds just before the next comparison, check run, installation
  check, measurement or delivery. Without the declaration it builds after every save.
  A declared path that is not in the original, or that only a capability the user did
  not select owns, is left out: the event `preparation_inputs_not_awaited` at the freeze
  says how many, so read it once after Submit to catch a name written wrong.
- With declared inputs, a build that fails twice in a row on a candidate that holds
  every declared path, while the recipes passed on the original, goes to one author
  call for the scope that owns those paths, when the recipe's output places an error at
  a line of a file the author wrote. The author is told those places only (file, line,
  and the compiler's word or the exception's class) and never a word of the output. So
  let a recipe pass the compiler's own error lines (`file:line: error ...`) through to
  its output unchanged: a recipe that hides them, or a tool that reports errors in
  another form (a linker, Cython), names no place, and then no author is called for
  the build alone (the repairs of the regressed comparison are told which recipe
  failed, and no place). A
  build that fails in files the job keeps as the original's goes to the author of the
  build entry's scope, with the kept files named: a kept file is never edited, and
  authors are told to keep the original's compile options for kept sources. The job
  makes that call once for a failure: where the build fails twice again on the
  candidate that follows, it makes no further call for the build alone and names the
  paths of the original to put under `carry=` in a next run (the event
  `carry_suggested`, the result's `carry_suggestions`). A candidate that was not built
  has regressed (`candidate_not_built`, below): the repairs of its comparison are told
  where the build fails, within the owner's limits, and the delivery carries the gap.
- Where a capability's code is compiled by a recipe (C, C++, CUDA) and it holds no
  Python function, the declared `inputs` are also what lets it get a valid test.
  Declare the directory of those sources, narrowly (`"inputs": ["setup.py",
  "pkg/ext"]`, not the whole package): the capability's checks are then run once more
  without what the recipe built, and one that fails there counts as its test
  (`built_product_withheld`). That is weaker evidence than a knockout of a function: it
  shows that the check needs the product, not that it would notice a wrong result of
  it, and the job says so at its seal and in its result
  (`capabilities_validated_by_withheld_product`, `validated_by_withheld_product`). A
  failure that is only the project's own import failing without the product is no
  such test (`withheld_inconclusive`). Without `inputs` no test of such a capability
  can be shown to depend on it. The declared `inputs` are also what the rule of
  `carry=auto` knows a compiled extension by (give them to the conversion,
  `propose_contract(..., inputs=[...])`): in a run with `carry=auto` an extension with
  device source is kept as the original's whatever its tests, and this point holds for
  every other one.
- Where what the recipe built is an extension module of a Python package (a `.so` or
  `.pyd` that a package imports), such a capability, if it holds no Python function,
  can first be knocked out through the built module: in the knocked run what the module
  hands out raises, so a check that calls into the extension fails by behavior and is
  a valid test of the capability, and one that only imports the package has survived.
  This is what gives evidence where the package imports its extension at the top and
  nothing can be withheld. A module is the capability's where it lies beside one of
  its source files and is named as it (`pkg/_speedups.c`, `pkg/_speedups.*.so`); else
  the declared `inputs` help only where the preparation left ONE native binary: the
  record does not say which recipe built which file, so with several binaries and no
  such name the capability is not knocked out so. Only a check whose command is a
  Python interpreter is run so (`python -m pytest ...`, not `pytest ...`). All of a
  module is replaced together, so two capabilities built into one module are not told
  apart; and where the module holds something that cannot be replaced (a class of
  the kind most C extensions define), a check that passes counts as it did without
  this knockout. It is off unless the leaf test policy says `"extension_knockout": true`
  (`check_validation={"extension_knockout": true}`).
- So map the compiled sources as a capability of their own, and keep build scripts and
  Python wrappers in another one. A capability that holds a wrapper and its compiled
  sources is tested through the wrapper's functions, like any Python capability: a
  test that calls the extension module directly does not count for it. A capability
  whose compiled code is Cython or Fortran only is not reached (such sources are files
  of no capability): map it by its Python wrapper.
- Build the product inside the worktree (in place, or copied beside the source), not
  only into `build/` or into the environment: what a recipe leaves there is in no
  record and cannot be withheld, and a check that loads it from there passes every
  knockout.
- What a step leaves must be matched by an ignore rule of the repository (`build/`,
  `*.so`), in a tracked `.gitignore`: a product that only `.git/info/exclude` or a
  global excludes file ignores is no ignored file where the tests are designed. A
  step that changes a tracked file, or leaves a file Git does not ignore,
  fails the preparation. The baseline records what the original's preparation left
  (`prepared`), and the clean exports in which a leaf's tests are tried and knocked out
  are lent exactly that: built binaries, generated modules, links. An ignored file that
  no recipe made is not lent.
- A step that names `{job_dir}`, `{plan_path}` or `{baseline_path}` needs
  `"sandbox": "none"`. A step that declares `gpus` cannot run where this machine has no
  GPU (a compiler needs the toolkit, not a device).
- The trial of stage 01, step 11 runs the recipes once on a copy of the original: one
  that fails there is corrected before the review.
- A compiled project's own tests are programs that a recipe builds (`cmake --build build
  --target test-x`) and a check then runs. The job runs the recipes again in a
  candidate's tree whenever the candidate holds other files than its last preparation
  ran on, wherever the recipes build, so the program a check runs is built from the
  tree it runs in. A candidate that does not build is a wrong candidate, not an
  unmeasured one: where its recipes fail twice by their own exit, or write into a file
  of the candidate's, no check runs, every check has regressed (`candidate_not_built`),
  whatever an earlier build left in the tree, and a repair's author is told the places
  in its own files that the build's output names, until the owner's limit on repairs.
  A recipe that was ended for a limit (its `timeout`, the memory) or could not be
  started says nothing of the candidate: its comparison runs no check and is unverified
  (`candidate_preparation_limit_reached`), so give a build the `timeout` it needs. The
  check may start the program as the first word of its command (`"argv":
  ["build/bin/test-x", "data/cases.txt"]`: a first word with a directory part that is a
  file Git ignores is the tree's own build, and no candidate of the job is held to its
  bytes) or through a shell (`["sh", "-c", "exec build/bin/test-x data/cases.txt"]`).
  The two forms end alike, also where a candidate's build leaves no such program: the
  check has regressed. A build may leave the program as a
  link to its product (lz4's Makefile links `tests/unittest` to a file under
  `tests/.cache/`): as a first word it is taken where the link and the file it points
  at both lie inside the tree and Git ignores both; any other link there is refused
  when the baseline is captured (`Verification inputs cannot follow symlinks`), and so
  was every link before this rule: the shell form starts such a program on any
  version. It may also leave it as a second name of its product (cargo's
  `target/debug/<name>` is a hard link): that is taken as a first word too. The
  program need not be the first word: a word with a directory part at any place of
  the command that names a file the build left (one Git ignores) is the tree's own
  build as well, a link among them (`["sh", "-c", "<a wrapper that runs \"$@\" and
  writes a JUnit report>", "sh", "{junit_path}", "tests/unittest"]`, or `timeout 60
  build/bin/test-x`). The job's own readiness audit reads such a word as its capture
  does. On a version before that, a job whose audit ran again after its preparation
  said `check_inputs_unavailable` for the check (`execution-readiness.json` is
  `blocked`, the event `baseline_unusable` follows), though the trial had refused
  nothing: there, start the program through a shell. So is a table or a data file
  the build generates: no candidate
  is held to its bytes, and where a check takes such a file for the expected value,
  declare it among the check's `inputs`, which are frozen by their bytes whatever they
  are. Name the test's source and its
  data files as the check's `inputs` in either form: a shell command names no file, and
  only what a check names or declares is frozen for it. Declare the recipes' own
  `inputs` as well where they build into `build/`: without them the recipes run after
  every save, so a first implementation that is written in layers is built after each
  layer (in parallel mode, which writes it in one group or two, after each group), and
  with them only before a candidate is observed. Outside a job nothing builds
  a tree again: a comparison by hand and a verification bundle hold such a program to
  its bytes, as every file a command names. A version before
  this rule ran a recipe that builds into `build/`, `dist/` or `target/` once, at the
  freeze, and such a check passed on the original's build whatever the candidate held.
  Nothing before Submit tells the two versions apart; after it, the record of the
  freeze's preparation of the candidate holds `tree_sha256` on a version with the rule.
  Where it holds none, cancel, let the check build what it runs (`sh -c "cmake --build
  build --target test-x && exec build/bin/test-x"`) and submit again. A check may
  run in a private copy of its tree, made after the recipes built, so a program that holds
  the path of the tree it was built in passes only there: build so that the tree can be
  moved (CMake: `-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON`), start the test programs themselves
  and not through `ctest`, and leave out a test that finds its data through `__FILE__`.

## Installation checks: `installation_checks` of `start_execution_review`

Needed by every job of a Python package: without them it ends `completed_with_gaps` at
best. Each `argv` starts with `{python}`, the interpreter of a new environment that the
job makes for every candidate; `{repo}` is a private copy of the candidate and
`{environment}` that new environment. The steps run in order on this machine, outside
the candidate's tree, and keep the network unless one says `"network": false`. The
least is an installation, an import, and one run of a console script where the project
has one:

    [{"name": "install", "argv": ["{python}", "-m", "pip", "install", "{repo}"], "timeout": 900},
     {"name": "import", "argv": ["{python}", "-I", "-c", "import <package>"], "timeout": 60},
     {"name": "console-script", "argv": ["{python}", "{environment}/bin/<script>", "--help"], "timeout": 60}]

Give the installation the time a build of the project takes. Pass
`installation_python=<the test environment's python>` where the project needs another
Python version than the one the nanolize server runs in.

A Node package needs them as well, and its steps start with `{npm}` and `{node}`: the Node
that is first on the step's `PATH` and the npm found the same way. A list without a
`{python}` step makes no environment, and `{environment}` is then an empty directory.
`propose_test_environment` proposes the steps as `node.installation.checks`: `{npm} pack
{repo} --pack-destination {environment}`, `{npm} install --prefix {environment}` of the
archive, and a `{node}` step that loads the package's entry; where packing needs the
project built, the step that installs the lock file (`{npm} ci`; for a pnpm or yarn 1
project `{npm} exec` of that package manager, which npm fetches) and `{npm} run build` in
the copy come before them. For yarn 2 and later, and for a project without a lock file,
the notes say which step to add. Pass them on as they are, each with
`"env": {"PATH": "<test-env>/bin:/usr/local/bin:/usr/bin:/bin"}`, the `bin` directory of
the Node environment first.

Where the root's package.json names no archive (a workspace root, an application: no
name and version), `node.installation.checks` is empty and nothing is passed on as it
is: nothing there says what a user of the project installs. `first_steps` holds the one
step that is sure, the lock file's install into the copy; `workspaces` names the
workspace packages (`packs`: an archive could be named after it; `private`); the notes
say what the list needs behind the first step. That is the project's own build of the
packages the selection keeps, or, for a workspace package that is published as its
files stand, `{npm} pack {repo}/<directory> --pack-destination {environment}` and the
install of that archive; and a `{node}` step that loads the result and fails unless
something of it is there. A step that only installs dependencies proves nothing of an
edition: never pass `first_steps` on alone. A build that writes where it stands is
started from inside the copy, since a step has no working directory of its own: a
`{node} -e` step whose script changes into `{repo}` (its first argument) and requires the
project's build script from there. A program the build needs (a Java for a compiler) has
to be on the step's `PATH`. The step that loads is a `{node} -e` step too: it requires
what the build wrote below `{repo}` and ends with a failure unless an export of it is a
function.

Try the list on the original first (the trial of step 11 in the run skill): a step that
fails there is the list's fault. Only where no list passes on the original is a review
started without `installation_checks`, and its receipt then says what a job ends as (`submit_warnings`).

A package of another toolchain (a Go module, a Rust crate, a C library) gets them too, and
there is no placeholder for its programs: a step starts with `{python}`, `{node}` or
`{npm}` and with nothing else. Start each with `{python} -I -c` and a short script that
runs the toolchain with `subprocess` and fails when it fails. `{repo}` and `{environment}`
are replaced inside the script's text as in any argument, and `{environment}` is then the
new venv, a directory the step may write into. For a Go module the least is one step whose
script writes a consumer module into `{environment}` (a `go.mod` that requires the module
and replaces it by `{repo}`, and a `main.go` that imports it and calls a few of its
functions) and runs `go run .` there. A step gets of this machine's environment only its
basic variables (`PATH`, `HOME`, the locale, the proxies): give it in its own `env` a
`PATH` that names the toolchain's `bin` and the toolchain's variables, as its checks have
them.

## Directories outside the repository: `asset_directories`, `cache_directories` of the manifest

Needed when checks read files that are not in the repository (model weights, data sets)
or write some (a compile cache: Triton, numba, torch extensions). A check runs confined:
it sees its tree and its environment, a home directory of its own, and no network.

    "asset_directories": ["/data/weights/model"],
    "cache_directories": ["/data/cache/kernels"]

- Each is a list of at most 16 absolute directories that exist, are their own real path
  (no link on the way) and lie outside the repository and the state directory. Every
  check of the manifest then reads the first and may write the second.
- A check never writes a cache directory itself: it finds its side's directory there
  (below `.nanolize-checks`), so a candidate never passes with what the original
  compiled, and a cache starts empty on each side. The baseline, the trials of designed
  tests and the original's arms of a measurement have the original's; a candidate's
  comparison, delivery checks, installation checks and measured arm that candidate's; a
  knocked-out export one of its own; a trial before the review one that goes with the
  trial. What must be read belongs in `asset_directories`; point the library at it with
  the check's `env` (`HF_HOME`, `HF_HUB_OFFLINE=1`).
- This needs bubblewrap wherever the checks run. On a machine or a node without a
  usable one, a check for which a cache directory is declared is not started: its
  result is `execution_failed` with "it is not started with a cache both sides would
  write". Where the baseline shows that for every check, the nodes have no sandbox:
  take `cache_directories` out of the manifest and submit again (the checks then write
  wherever the project writes, and nothing keeps the sides apart), and tell the user.
- Do not take a check out of the sandbox (`"sandbox": "none"`) to let it read weights
  or write a cache: such a check gets its side's directory all the same where
  bubblewrap is usable.
- A bundle states neither list: the export's receipt names them under `withheld`, and
  where the bundle is verified elsewhere its checks run without the directories. A
  check that reads weights from one, or needs a cache in its sandbox, is unverified or
  failed there, never a pass.
- The owner's delivery checks (`candidate_checks`) and installation checks see the same
  directories as the manifest's checks; one that names `"assets": [...]` or
  `"caches": [...]` itself has its own list of that kind.

## The project's own benchmark command: `performance_commands` of the manifest

Needed, with `performance=on`, for a measurement of the project's own that step 10 of
stage 01 sends here: one of which no designer can write a small workload (a speed test
of a trained model, an evaluation of one that prints tokens or frames per second, peak
memory), or one whose designed benchmark is measured and decides nothing. A workload on
a GPU that a designer can write small is a claim of the review's list, with `device`
`gpu` ([the project's performance claims](performance-claims.md)). A command claim is
no check, and it is declared before the plan that is reviewed. The benchmark program
of a compiled project, in whatever language it is written (a C or C++ project's
own bench tool, `go test -bench`, `cargo bench`), is such a measurement too: it is what
that project's claims quote. A command that is a program the project builds first says how it is built: the next
section.

    "asset_directories": ["/data/weights/llm"],
    "cache_directories": ["/data/cache/llm-kernels"],
    "carry": ["benchmarks/speed_text.py", "benchmarks/_timing.py"],
    "performance_commands": [
      {"id": "text-speed",
       "measures": "Tokens per second and time to first token of the 4-bit text model, batch 1, 256 new tokens, one GPU.",
       "argv": ["<the test environment's python>", "benchmarks/speed_text.py", "--max-new-tokens", "256", "--json"],
       "scripts": ["benchmarks/speed_text.py", "benchmarks/_timing.py"],
       "numbers": [
         {"name": "tokens_per_second", "json": "tokens_per_second", "direction": "higher", "tolerance_percent": 5},
         {"name": "first_token_ms", "regex": "first token: ([0-9.]+) ms", "direction": "lower", "tolerance_percent": 10}],
       "memory": {"regex": "peak GPU memory: ([0-9.]+) MiB", "tolerance_percent": 5},
       "repeats": 3, "gpus": 1, "timeout": 900,
       "env": {"HF_HUB_OFFLINE": "1", "MODEL_DIR": "/data/weights/llm/model-w4"}}]

- `argv` is the command as the project runs it, in the smallest configuration that
  still measures the claim: every comparison runs it `repeats` times (3 unless named, 2
  to 10) on the original and on the candidate, so a six-minute run is about an hour of
  GPU time for one comparison. `timeout` is what one run may take (600 seconds unless
  named); `gpus` (1 unless named) are GPUs of one node. Choose `timeout` near what one
  run really takes: a comparison asks a node for `repeats` runs of the candidate at the
  full `timeout` beside the original's, and a partition that lets no job run that long
  does not take the request, so that the claim is reported as not compared.
- `scripts` lists every file of the original that takes the measurement (the script and
  its timing helpers). Both sides run the original's version of them, so a figure that
  library code computes and the script only prints is the candidate's own. List the same
  files under `carry` if the delivered project is to keep the benchmark unchanged. A
  script may lie outside the selection (a benchmark under `tools/` of a project whose
  edition holds `src/` alone): a candidate that has nothing at that path is given the
  original's file all the same, for the measurement only.
- `numbers` (at most 8) say what to read from the output: a `regex` with exactly one
  group or a `json` path into the JSON the command prints, `direction` `higher` or
  `lower`, and `tolerance_percent` (the review's tolerance when left out). A number's
  `name` is 1 to 40 of the characters a-z, 0-9 and `_`, starts with a letter and is
  not `peak_memory`; a claim's `id` is 1 to 40 of a-z, 0-9 and `-` and does not start
  with `-`. So a benchmark's own name is written in that form (`Parse` as `parse`,
  `UUID_String` as `uuid_string`): another one is refused when the plan is made. `memory` is
  a peak-memory figure read the same way. A `regex` is run on one line of the output at
  a time, from the last line back, and does not span lines: put the result on a line of
  its own. The group has to hold a number as Python's `float()` reads one (`1234.5`,
  `1.2e6`): a figure with thousands separators (`25,580,859 ops/sec`) or with a unit
  inside the group is not read (`number_not_found`). Where the program prints one so, make
  the claim's `argv` a wrapper that runs the benchmark file unchanged and prints its
  output without them. A `json` path has to end at a JSON number: a figure that the
  program writes as a string (`"12.5"`) is not read either.
  A command that prints more than 4 MiB is read for no number
  (`output_truncated`): make it quiet. A figure must be positive: a candidate that
  prints 0 for a time, a rate or a memory fails that criterion (`not_positive`).
- A number may be one the job measures itself, where the project's claim is that a
  command is fast and no benchmark of it prints a figure:
  `{"name": "seconds", "measured": "wall_seconds"}` in the place of a pattern
  (`wall_seconds`: from the start of the command to the end of the last process it
  started, taken around the run alone; `cpu_seconds`: the processor time of every process the command started, also
  one it did not wait for; `peak_rss_mib`: the largest resident set of one of them).
  Lower is better for each, and no `regex` or `json` stands beside `measured`. A
  command that ends and leaves a process running (a server it started, a build tool's
  daemon) is waited for until that process has ended, since the seconds are the whole
  run's; processes that are still there when the claim's `timeout` is over are ended,
  and the claim says `over_limit` with the limit `seconds`: end what the command
  starts, or measure a figure the project prints. Prefer
  a figure the project prints where it prints one: the seconds of a whole process hold
  its start and its input too, so a run of less than a second is no good
  `wall_seconds` criterion. A process starts with a few megabytes, so a command that
  holds less than about ten reads as that for `peak_rss_mib`.
- A number is a criterion only when the original's repeats are steady: their spread is
  at most half the number's tolerance unless `max_spread_percent` says otherwise. One
  that is not is reported as `not_stable`, with the spread: offer the user a longer or
  more deterministic configuration.
- `measures` is one sentence for the user, who confirms what is measured: a number that
  repeats steadily is not thereby the number the project claims.
- Weights and data come from `asset_directories`, caches go to `cache_directories`. The
  job needs the leaf test design on, as every job with performance acceptance does.
- A job with a command claim exports its verification bundle. The bundle states the
  claim's interpreter as `{python}` and withholds its `env` values, so write no other
  absolute path into the claim's `argv`, `measures` or `stdin`: pass a weights or data
  directory through `env` (as `MODEL_DIR` above, with a script that reads it), or the
  job does not export its bundle and the review's receipt says which field stops it
  (`bundle_notes`). Use the same interpreter as the checks: a second absolute
  interpreter stops the export too.

## A benchmark program that is built: `build`, `files`, `{env:NAME}` and `{cpus}` of a command claim

A measurement runs in a fresh export of each side's commit, and an export holds nothing
a build left: a command that is a compiled program (`build/bin/llama-bench`) is not
there, and the claim ends `not_measured` (`not_started`). So a claim whose command is
built says how, and each side is built in its own tree, on the machine and in the batch
that measures it (a binary built elsewhere is never run: another machine has another
compiler and other instructions). The example is `llama-bench` of llama.cpp on the
processor, for an edition that holds the library and not `tools/`:

    "asset_directories": ["/data/models"],
    "performance_commands": [
      {"id": "llama-bench-cpu",
       "measures": "Prompt processing and text generation speed of llama-bench on the processor, small model.",
       "files": [{"path": "nanolize-bench/CMakeLists.txt", "content": "<the build shell below, as one string>"}],
       "scripts": ["tools/llama-bench/llama-bench.cpp", "tools/llama-bench/main.cpp"],
       "build": [
         {"argv": ["cmake", "-S", "nanolize-bench", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"], "timeout": 300},
         {"argv": ["cmake", "--build", "build", "--target", "llama-bench", "-j", "{cpus}"], "timeout": 900}],
       "argv": ["build/bin/llama-bench", "-m", "{env:MODEL}", "-t", "{cpus}", "-r", "5", "-p", "2048", "-n", "512", "-o", "json"],
       "capabilities": ["llama-inference"],
       "numbers": [
         {"name": "prompt_tokens_per_second", "json": "[0].avg_ts", "direction": "higher"},
         {"name": "generation_tokens_per_second", "json": "[1].avg_ts", "direction": "higher"}],
       "env": {"MODEL": "/data/models/stories15M-q4_0.gguf"},
       "repeats": 5, "gpus": 0, "cpus": 8, "timeout": 120}]

```cmake
cmake_minimum_required(VERSION 3.14)
project(nanolize_bench C CXX)
foreach(part TOOLS EXAMPLES TESTS SERVER APP)
  set(LLAMA_BUILD_${part} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. llama)
add_executable(llama-bench ../tools/llama-bench/llama-bench.cpp ../tools/llama-bench/main.cpp)
target_include_directories(llama-bench PRIVATE ../tools/llama-bench)
target_link_libraries(llama-bench PRIVATE llama-common llama)
target_compile_features(llama-bench PRIVATE cxx_std_17)
set_target_properties(llama-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
```

- `build` is one to four steps `{argv, timeout, env, network}`, run in this order, once,
  in the tree of each side: after the tree is exported and after `scripts` and `files`
  are written into it, and before the first run. A step's `timeout` is its own (600
  seconds unless named, 3600 at most); the claim's `timeout` stays what one run may take,
  and a batch asks the scheduler for the steps' limits beside the runs'. Every comparison
  builds both sides, so build the benchmark's target alone (`--target llama-bench`),
  never the whole project. A step has the claim's `env` with its own over it and keeps
  the network unless it says `"network": false`, as a preparation recipe does; a run has
  none. `"build": "prepare"` takes the review's `prepare_checks` as the steps
  (`{worktree}` in them is the side's tree) where those already build the program; a
  recipe that the job runs where its worker is then runs on the node that measures,
  which need not have the network the recipe fetches with.
- The trees a claim is built in are fresh exports that are lent nothing of the job's
  preparation, on either side: the steps build everything the program needs from the
  commit's files. A candidate is built from its own source: before its build two
  things are taken out of its tree, and the comparison's row says how many files and
  of which kinds (`products_removed`, `products_removed_kinds` on the candidate's
  build). First, whatever it holds at a path the original's build created (the build's
  products). A file of the repository that the build writes into (a header it stamps,
  a lock file a package tool brings up to date, a generated file that is committed) is
  no product: it stays as the candidate has it. Second, every file that is a compiled
  product by its first bytes, whatever its name and wherever it lies (an object, a
  program, a shared library, an archive, a precompiled header, bitcode, a WebAssembly
  module, a class file or a jar, Python byte code), unless the original's commit holds
  the same bytes at that path: an object committed under another name beside a slower
  source, or a precompiled header beside a slower header, would otherwise be built
  into the candidate's program. A candidate that cheats nothing can lose a file to
  either rule: one that keeps as source a header the original's build generates, or
  that brings a compiled file as data at a path the original has not. Its build or
  its run then fails where it is measured and nowhere in its author's workspace, so
  a criterion of the claim that does not pass tells that author which of its own
  files went and why (`removed_before_build` in the finding, each with
  `at_a_path_the_build_creates` or `compiled_file`; the record's build names up to
  twenty of them, `products_removed_files`), and what to do: let the build generate
  the file or keep it at another path, and bring no compiled file the original does
  not have at that path. What the two rules cannot see is a product written as text
  (generated source that is checked in beside a slower generator's input), and a
  build that writes outside its tree: steps that build into a directory the
  environment names build every side into one place, and a side then finds the
  program another side left there. A claim whose build created nothing the claim runs
  in its tree says so (`build_left_nothing`, on the contract's row and in the trial):
  make its steps build into the tree. Name the benchmark's build files among the
  `scripts`, and write steps that do not trust a build tree they find (configure into
  a directory of the build's own).
- Each step is a check of its own: under the sandbox it has a home and a temporary
  directory that go when the step ends. What a step hands to a later step or to the
  run lies in the tree or in a declared cache directory.
- `scripts` are the sources of the benchmark program (and its own build files, where the
  project's build is used): what the candidate's side compiles into the program is the
  original's benchmark source, whatever its author wrote there.
- `files` are small files of your own, `{path, content}` (at most 8, 64 KiB each),
  written into the tree of both sides before the build. Their use is a build shell. A
  candidate is the selected edition, not the whole tree: where it holds `src/` and not
  `tools/`, the project's own benchmark target cannot be configured in it, although the
  top-level build file that names the target is carried. The shell above is a CMake
  project of twelve lines that adds the tree as a subdirectory with the tools switched
  off and builds the benchmark from the original's two sources against the tree's
  libraries. A file's path is one the original does not hold (a file of the original
  that both sides are to use is a script), no author sees it or can change it, and the
  contract keeps its digest.
- `{env:NAME}` in an argument of `argv` or of a step is replaced, when the process is
  started, by the value of NAME in the claim's `env` (a step's own `env` first). A
  compiled program takes the path of its model as an argument (`-m`), and no absolute
  path may stand in `argv` (the bundle): write the path into `env` and the placeholder
  into the argument, as `MODEL` above. The placeholder is for paths, not for secrets:
  an argument can be read in the process list of a shared node, which a value of the
  environment cannot. `{cpus}` is replaced by the number of processors
  the process has. In the command that is the claim's `cpus` where it names them:
  write it for the threads of the program. In a step of `build` it is all the
  processors the batch has, whatever `cpus` says of the runs (a step is not
  confined): write it for the jobs of the build, `-j {cpus}`.
- `cpus` confines every run of the command to the same N processors of the node, on
  both sides, and makes the batch ask the scheduler for at least N. Give it to every
  multi-threaded benchmark on the processor, with the program's threads as `{cpus}`: on
  a node it shares with other jobs such a benchmark repeated to 7% to 16% where the
  scheduler moved it, and to 1% to 2% on fixed processors. The command is not changed
  for it; a claim without `cpus` runs where the scheduler puts it, as before. The
  processors are the measurement's own while its runs last: two measurements on one
  machine (a job and its pair, a trial beside a job) get different ones, and one that
  finds too few free waits up to two minutes for them. A claim's row of a comparison
  says `cpus_shared` where its runs had to share theirs after all, and `cpus_had`
  where the place had fewer processors than the claim names: read such numbers as
  noisier than the others. A measurement that still has too few when its wait is over
  holds the free ones as its own and takes only what is missing from another
  measurement's, and both then say that one ran on the other's processors
  (`cpus_contended` on the row, of the one that took them and of the one that held
  them). A number of such a claim that reads slower decides nothing (`too_noisy`,
  with `cpus_contended`): what the candidate lost may be what the other measurement
  took, and the comparison is made again; a number that passes stands.
- `capabilities` are the leaves that do the work the command times (their ids, as the
  manifest names them): a number that gets worse is then traced to them. A claim
  without the field is attributed to no capability, as before. The list is your word: no
  leaf is slowed for a command claim, so nothing shows that the command's time is spent
  in the leaves you name. The result counts the command's criteria for them as declared
  (`unverified` beside each leaf's counts in `performance.capabilities`), the report
  says "declared, not verified", and a performance repair is pointed at them first: name
  only the leaves the command's work runs through.
- A build that does not pass is told apart from a failed run. On the original, when the
  contract is frozen: the claim is `not_measured` with `build_failed_on_original`, and
  the job's performance contract keeps the step, its exit code, the lines of its
  output that hold an error and the output's end: correct the claim. On a candidate: every criterion of the claim ends `error`
  with `build_failed`, which counts as a failed performance criterion, and the repair's
  author is told the file and line of its own files that the compiler named, and how
  many names the linker did not find (a candidate that dropped what only the benchmark
  calls fails at the link, which names no line).
- Every build step and every run of a command claim has limits: its processes, each
  thread counted, may be three quarters of 4096 at most, and they may hold nine tenths
  of the memory the batch has (the least of the machine's memory, of the limits of the
  control groups the job's process is in and of what the scheduler gave its batch), a
  page that several of them share counted once. A step
  that passes one is ended with all its processes, and the claim or the criterion says
  `over_limit` with which limit it was. A benchmark that needs more says
  `"limits": {"processes": N, "memory_mb": M}` (N in the place of 4096). (The step
  runs below a small process of the job's own. Every process of the step stays that
  one's descendant whatever it does, is counted every two seconds and is ended when
  the step ends. No control group is made and no limit of the system's holds the
  memory, so a program that takes memory faster than that meets the batch's own limit
  first. What a step writes into the memory file system (`/dev/shm`) without mapping it
  is not counted. A step that the job ended, for its time or for a limit, could not
  clean up after itself: the files there that its processes still held and that were
  not there before the step are removed, and the step's record names them
  (`memory_files_removed`). What a step that failed by itself left there stays, as it
  always did, and its record names it (`memory_files_left`). Where a sandbox program
  runs the checks, that file system is the step's own and ends with it. The account's limit of processes is set with room above the step's number:
  it stops a program that only starts processes.)
- The model of a model benchmark comes from `asset_directories`, as weights do. A small
  one is enough to compare two builds of the same code (llama.cpp's own tests download a
  model of 19 MB by its hash).
- `go test -bench` and `cargo bench` build what they run: such a claim needs no `build`.
- The trial before the review (step 11 of the skill) runs every command claim once,
  with its build, on the original and in the reduced tree of the selection, and says
  for each side whether it built, ran and printed its numbers, and what one comparison
  will take (`performance_commands` of the trial's record). A claim that builds on the
  original and not in the reduced tree is the one that needs a build shell.
- Keep the numbers steady: give the program a fixed number of threads and the claim
  the same number as `cpus`, choose a configuration whose run takes some seconds (a run
  of less than a second differs by 30% and more on a busy node), and write
  `"repeats": 5` for a multi-threaded benchmark: from five repeats on, the spread of a
  number's repeats is taken without the one farthest from their median, so that one slow
  run in five does not make the number `not_stable`.
- A claim with a `build` is compared in three arms: the original is built twice, in two
  trees, and what its two programs differ by is noise (`noise_percent` of the number:
  by how much the worse of the two is worse than the better). The candidate is held
  against the better of the two (`held_against` says which build that was).
  Noise above the number's tolerance widens what the candidate is allowed (`widened`,
  `allowed_percent`), and much more of it decides nothing (`too_noisy`). A criterion
  that says `widened` could not tell a difference smaller than its `allowed_percent`:
  a candidate that is worse by less than that passed it, though the number's own
  tolerance is smaller. It cannot take
  out everything: a candidate's code is other code, so its program is laid out
  otherwise. Do not set a tolerance below 20% for the numbers of a compiled program.

## Capabilities that are kept or left out: `carry`, `carried_capabilities`, `dropped_capabilities`, `untested_capabilities` of the manifest

What becomes of a selected capability that cannot be verified on this machine is the
user's word, `untested=keep|rewrite|drop` of `$nanolize`, which the manifest holds as
`"untested_capabilities"`; a manifest without the key says `keep`. A capability that is
kept is carried: every candidate
holds its files as the original's, no author writes them, and they are in no size figure
of the job. One that is dropped is left out of the selection, and the manifest names
it, so that nobody reads it as one the user deselected. The host knows it before the
review of a capability whose modules, or a package its tests need, do not
import after the repairs of the environment, of one whose checks need a GPU that cannot
be had, of one of whose checks every case is skipped here for want of a device, of one whose checks ask for
more GPUs than a node has, and of one whose work is done in compiled code that no knockout reaches: the
recipe that builds it declares no `inputs`, or its product cannot be withheld (built
outside the tree, or from Cython or Fortran sources). A compiled capability whose
recipe declares the directory of its sources is not kept or dropped for that: it can get a
valid test (**Preparation recipes**). With `keep`, where the user typed it or typed nothing
(the first line only where they typed it):

    "untested_capabilities": "keep",
    "carry": ["pkg/kernels/ops.pyx", "pkg/kernels/setup.py", "pkg/kernels/__init__.py"],
    "carried_capabilities": [
      {"capability": "cython-kernels", "reason": "compiled_code", "note": "Cython sources; no knockout reaches them"}]

With `drop`, where the user typed it, the same capability is left out
of the selection and named:

    "dropped_capabilities": [
      {"capability": "cython-kernels", "reason": "compiled_code", "note": "Cython sources; no knockout reaches them"}]

- Every reason belongs to a group, and the groups are what the receipt, the pages and
  the result show apart. `chosen`: `owner_choice` (a path the user named, `carry=<path>`)
  and `kept_by_rule` (the rule of `carry=auto`); the conversion writes both. Also
  `chosen`: `needed_by_scope`, which you write before the review for a capability the
  selected scope needs (a scope check's or a trial's `closing` names it: kept code uses
  it, or a kept check needs it present) and that is to stay as the original's instead of
  being selected and rewritten; no test is designed for it, and it never counts as a
  leaf without a check or a valid test (readiness and leaf coverage list it as exempted,
  so neither a review nor a strict job stops for it; its own checks still run; an output
  check of it alone is no behavior contract of the rewrite). A plan refuses it for a
  required capability, and for one that shares a file with a selected capability that is
  not declared carried itself (`closing.shared` names those: keep them selected). `environment`:
  `not_importable` (yours: a module does not import after your repairs),
  `skipped_for_missing_package` and `cause_not_readable` (yours, from the trial, or a
  job's: every case skipped for a package that is not there, or for a cause that cannot
  be read), and
  `original_check_failed`, `no_case_on_original`, `gpu_not_in_time` (a batch that
  asks for GPUs did not start in the time it may wait: run again when the queue is
  free, or with a longer `queue_timeout`) and `check_stopped` (a process stopped a
  check of the original on both of its starts: run again), which a job finds when its freeze
  ends. A skip whose reason names a package, a module, a library, an SDK or a driver is
  the environment's also where the same sentence names a device. `hardware` is only: `needs_gpu` (no GPU on this machine and no partition that
  gives one, or a request the scheduler refuses for want of GPUs), `all_cases_skipped`
  (every case skipped with a stated reason that names a device), `gpus_beyond_node`
  (more GPUs asked for than any node has). `no_valid_test`:
  `compiled_code` (yours), and `no_valid_test`, which a job finds when its freeze ends. A
  job also writes `needed_by_kept`, with the `cause`: the capability would not be in
  the edition, and something that stays needs it (a dependency, an import, a check of a
  capability that stays).
- The option acts on the groups. `environment`: always kept as the original's, with the
  advice to repair the test environment and run again, unless the option is `rewrite`.
  `hardware` and `no_valid_test`: kept under `keep`, left out under `drop`, rewritten
  with no test under `rewrite`. `chosen` is the user's and is neither dropped nor
  rewritten, whatever the option says.
- `carry` names the files, and the files decide: a capability that owns files, all of
  them under `carry`, is carried whether or not the manifest says why. `carry_reasons`
  says of single files why the conversion carries them (`data_table`, `owner_choice`,
  `kept_by_rule`); a file without an entry there and without a declared capability
  counts as the owner's own choice of that file (`file_choice`).
  `carried_capabilities` says why, for capabilities whose every
  file is under `carry` (a plan is refused where one of its files is not). `note` is one
  line on what was tried.
- A capability carried with a reason of the groups `environment`, `hardware` or
  `no_valid_test` gets no designed test: the job spends no designer session on it
  (no test, no scenario file, no migration of an original test), and a design call that
  names it answers `not_targeted: carried_without_test` (`carried_for_scope` for one
  carried with `needed_by_scope`, which gets no designed test either). Its own checks still run and
  are validated. Use `owner_choice` for a capability that is to stay as it is and for
  which tests should still be designed; one that is carried by its files alone, with no
  entry, is treated so, and so is one the rule kept (`kept_by_rule`). With `"strict": true` in the leaf test policy, also name a
  capability carried for want of a test under `coverage_exemptions`, or the job is
  blocked at its seal for the leaf without a valid test (what the job itself kept
  before its seal does not stop it). The exemption only keeps the
  job from stopping. The result still lists the capability: under
  `untested_capabilities.carried` and `untested_capabilities.exempted`, and under
  `carried_files.without_valid_test`. A strict job that stops for such a capability
  says so in its failure, with `coverage_exemptions` as what lets it go on.
- `dropped_capabilities` names what you left out of the selection because it cannot be
  verified here: `capability`, `reason` (`needs_gpu`, `all_cases_skipped`,
  `gpus_beyond_node`, `compiled_code` or `no_valid_test`) and a `note` of one line. A
  review opens with the listed capabilities unticked, whatever preset it shows, marked
  "Not in this edition", and a Submit that names no selection of its own leaves them
  out; give the ids as `excluded` to the plans you make yourself all the same, which
  does no harm. A pin (`locked`) selects one all the same, and where a required
  capability depends on a listed one it stays selected: the receipt says so
  (`dropped_but_selected`), and so does the job (`dropped_capability_selected`). A plan is refused
  where an entry gives a reason of the `environment` group (what the test environment
  is to blame for is kept, not dropped), names a required capability, names one
  that `carried_capabilities` names, or names one with a file under `carry` (a path
  under `carry=` is never dropped: keep that capability instead). An entry whose
  capability the user ticks again is in the edition: who ticks it in the review wants
  it there.
- A test file is never carried, and a check that cannot run for the same reason (it
  declares GPUs that no node gives) is taken out of the manifest. A carried capability
  that this leaves without a check is named under `coverage_exemptions` too, strict
  policy or not: a job exempts by itself only what it keeps itself, and its baseline
  is no usable oracle while such a leaf lacks a check.
- `"untested_capabilities": "rewrite"` is the user's word that capabilities without a
  valid test are rewritten all the same (`untested=rewrite` of `$nanolize`); `"keep"`
  that they stay as the original's; the default
  is `keep`. A job applies the same word to what only its freeze finds (its tool
  `settle_untested`): before it
  seals it keeps such a capability (always for a cause of the test environment; under
  `keep`; and under `drop` where something that stays needs it) or
  leaves it out (under `drop`), plans again and captures once more (in parallel mode,
  where it left nothing out, it takes the baseline it has for the new plan where a capture
  would read the same of it, and no check runs). It does that once:
  what a later seal still finds
  without a valid test is rewritten, and the job says so loudly
  (`untested_capabilities_rewritten`). A record of an earlier version that says
  `"carry"` reads as `"keep"`.
- The review's receipt names what is carried (`carried`: `without_valid_test` apart from
  `by_choice`, `by_rule` and `for_scope`, the capabilities carried with `needed_by_scope`) and what was left out (`dropped`), and so does the delivery
  (`carried_files`, `untested_capabilities`, `dropped_capabilities`). Neither is a gap of
  a delivery. At
  delivery the job imports every carried module beside the rewritten code, and a module
  that does not import there is imported in the original too: only one that imports in
  the original counts against the delivery (`carried_files.import_probe`). Without
  importing anything it also looks for every name a kept file imports from a file an
  author wrote (`carried_joins`): a name that stays missing is a gap.

## Public names that nothing shows: `proposed_without_evidence`

A conversion finds what is public by evidence: a module's `__all__`, a Python file
outside the production source that uses a name (a test, an example, a script), a check
of the manifest that does, or a contract the manifest already declares. For a package of
which no name got an entry that way (an empty `__all__`, one that lists submodules and a
check that only imports modules give none), every capability is internal, and no test is
designed for an internal capability. The report then lists, under
`proposed_without_evidence`, the names the package's public modules define themselves
(no leading underscore, nothing they import, a `__main__` module as a program), by
capability: `packages`, `capabilities`, `entries` (how many), `left_out` (how many more
for want of room; 400 are listed at most), `accepted`, `accepted_capabilities`,
`accepted_entries` and a `note`. Only modules users import are offered: names of
`setup.py`, test modules, `docs/conf.py`, examples and scripts never are. With `entries`
0 and `left_out` above 0 the project has more capabilities than the proposal has room
for: write the documented entries yourself. Read the entries against what the project
documents (its README, its documentation, its examples):

- *The documented API is narrower and you can name it.* Write those entries into the
  new manifest yourself (`"surface": "external"` and the entries, on the capabilities
  that own them) and leave the rest internal. That is the better contract.
- *Nothing documents a narrower one.* Accept the list: call `propose_contract` again
  with `accept_proposed=true` and a new `output_path`, from the manifest the conversion
  started from or from the one it wrote, and go on with that manifest. `accepted` is
  true only where entries were written, and `accepted_capabilities` and
  `accepted_entries` say which and how many. Its capabilities are external and carry
  `"interface_proposed": true`, a mark that changes nothing a job does. Planning's and
  the review's `notice` name every such capability of the manifest, also those the
  opening selection leaves out (said apart: a user who selects all features submits
  them), and the selection page counts them in a line of its notes and shows "External
  contract (proposed)" with a sentence above their entries. In an attended run tell the user before they submit, in one line: which
  capabilities, how many entries, and that they may ask for a narrower contract.
- *The run is unattended, the repository has no tests and nothing shows a public
  surface.* Accept the list without asking: the selection would otherwise verify
  nothing and its Submit would be refused. Say in the result that the contract of those
  capabilities was proposed without evidence, how many entries were accepted, and that
  helper functions may have entered it, which holds the rewrite closer to the
  original's structure.
- *A package users never import* (a build script, a tools folder), beside capabilities
  that are external: leave it internal by doing nothing.

Never accept the list only to get past a refused Submit while a narrower documented API
is at hand. A re-export is listed where it is defined (`pkg.calc.add`, not `pkg.add`):
where users call the short name, write that entry yourself.

## A left-out check whose selection the conversion cannot read

`recovery_skipped_checks` of the conversion's report names checks whose `-k`, `-m` or
`--deselect` selection could not be read statically, each with why. Where the reason
names node ids (`--deselect`), the same selection written as a `-k` expression can often
be read: a node id is read only where a pytest configuration at the repository's root
fixes pytest's rootdir, and a `-k` word needs none. In the manifest of step 3 replace
the check's `--deselect <file>::<test>` options by `-k "not <test> and not ..."`, where
each word names exactly those tests in the files the check runs (a word also matches a
class, a file or a directory whose name contains it), and convert again. A reason that
names a mark, a parametrization, a decorator or a hook is changed by nothing in the
manifest.
