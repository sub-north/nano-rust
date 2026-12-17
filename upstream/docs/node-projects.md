# Node and TypeScript projects

What nanolize does for a project whose source is TypeScript or JavaScript, by step: the proposal, the
Node environment and its receipt, the checks, the installation steps, what an author is told, and
what the designer and the reviewer of a designed test are told. A
Python project is handled as before. A project of both is proposed both environments, and its checks
run with the one they name. A selection that owns any Python source reads as a Python one to its author
and its trial: the prompt and the trial speak as they always did, with one addition for the author
(below), and a second where the install lends a release of the project's own packages. The test design
and the knockouts go leaf by leaf: a leaf of TypeScript or JavaScript source
gets test files of its own runner also in such a selection ("A project of both languages" under
[the checks](#checks-from-the-test-scripts)), its modules are knocked out against every check there, and
the baseline's validity record says so beside what it says of the Python files.

A repository with a `package.json` at its root, or above some of its scripts, is read as a project of
both languages: the JavaScript and TypeScript files below that `package.json` are read for what they
import, as the Python files are, also where the `package.json` is there only for a formatter or for the
documents. A kept script that imports a removed one is then a finding (`kept_uses_removed` in the scope
check, which refuses a submission, and a violation in the scope baseline) although no Python check loads
the script: keep the two scripts' capabilities together, or carry the script. A repository without a
`package.json` above its scripts is read as before.

## What the proposal says

`propose_test_environment(path)` reads the repository and runs nothing. Beside what it says of Python it
answers:

- `languages`: how many of the project's source files are Python and how many of other languages, and
  whether Python is what the project is written in, judged by the source and not by a metadata file.
- `other_ecosystems`: one entry for each manifest of another ecosystem (`package.json`, `Cargo.toml`,
  `go.mod` and others) at the root or up to two directories below it.
- `node`: for a `package.json` at the repository's root, or null.
  - `environment`: what a Node environment would be made from: the package manager and its command, the
    lock file, the Node the project asks for (`engines.node`, `.nvmrc` or `.node-version`), how many
    workspaces, the dependencies fetched from Git, and the hosts of the lock file other than the public
    registry. Where no environment can be made, `environment` is null and `refused` says why.
  - `checks`: the checks that run the project's test scripts (below).
  - `installation`: the steps that install the package (below), with notes.
  - `not_supported`: what the environment leaves out.

A project without any Python source is suggested no pytest and told that it needs no Python environment:
no test of it is a pytest file, the tests a job designs included. A project that is neither Python nor a
Node project at its root is told in `notes` that nanolize prepares no environment for it, and what a job
designs tests for there: files of their own language for its leaves of C/C++, Rust and Go source that it has
a build shell for and, with a command for one designed test file, only tests of that language for a
capability whose source is Python alone, or TypeScript or JavaScript alone, where a command runs them, and
pytest files for one that holds source of neither where that command is pytest's. The project's own tests
count as checks the host declares
([projects in other languages](other-languages.md)).

## The Node environment

    prepare_test_environment(path, output_dir, ecosystem="node", allow_execution=True)
    nanolize env-prepare PATH --output DIR --ecosystem node --allow-execution [--node NODE] [--git-dependencies]

It has the records, the background worker and the `status` mode of a Python environment, in a directory
of its own outside the repository. It takes no requirements, no `python`, no package index and no
`mode="add"`: its content is what the project's lock file names.

| Argument | Meaning |
|---|---|
| `ecosystem` | `"python"` (the default: a venv, as before) or `"node"` |
| `node` | the absolute path of a Node to use; without it the one on `PATH` is used where it satisfies the project, else the official build is fetched |
| `git_dependencies` | allow a project that installs a dependency from Git (see "What is refused") |

What it does:

1. **A Node that satisfies the project.** `engines.node` decides. A version file is held to its major
   line where a Node that is already there is used, and names the release where one is fetched. A fetched
   Node is the newest long-term-support release that the project allows, held to the SHA-256 its release
   states, and unpacked into the environment.
2. **One installation from the lock file, outside the repository.** The manifests alone (the root's
   `package.json` and lock file, each workspace's and each local package's `package.json`) are copied
   into `<environment>/project` and installed there: `npm ci`, `pnpm install --frozen-lockfile` or
   `yarn install --frozen-lockfile` (yarn 2 and later: `--immutable`), each without lifecycle scripts.
   A project without a lock file is installed all the same and the receipt says that it has none.
   Nothing is written into the repository, and what a package manager fetches or keeps (npm's cache,
   pnpm's store, a manager that corepack fetches) stays inside the environment.
3. **The receipt** (`nanolize-environment.json`).

### What is refused, before anything is made

- No `package.json` at the repository's root, one that does not parse, or one that is a symbolic link
  (the lock file and a workspace's `package.json` likewise).
- A dependency fetched from Git, unless `git_dependencies` is true: a package manager builds such a
  package with the package's own `prepare` script, also where it is told to run no script. The refusal
  names the packages; the receipt of an allowed installation names them under
  `install_scripts.git_prepare`.
- A workspace pattern, a local dependency (`file:`, `link:`, `portal:`, a spec written as a path, an
  override) or a lock file's local path that leaves the repository: the package manager would link a
  directory of the host into the dependency directory. A local dependency on a directory of the
  repository is installed like a workspace.
- bun.

### What is not supported

A package that needs its install script (a native add-on) is not built: the receipt names the ones the
lock file marks. Of a project's `.npmrc` only `legacy-peer-deps` is read, and a private registry is not
supported. yarn's Plug'n'Play and Windows are not supported.

### The receipt

| Field | Holds |
|---|---|
| `status`, `reason` | `ready` or `failed`, and why |
| `node`, `bin` | the environment's `node` and the directory with `node`, `npm` and `npx` |
| `node_version`, `node_source`, `node_origin` | the release; `named`, `path` or `fetched`; its real path, or the archive's address and SHA-256 |
| `node_asked`, `node_check` | what the project asks and how the Node stands to it |
| `package_manager` | its name, what the project declares, its version and the command that ran |
| `lock_file`, `manifests` | the lock file's path and SHA-256; the digest of every copied file |
| `workspaces`, `local_packages` | the directories installed with the root |
| `dependencies` | for every dependency directory the installation left: `{"path", "directory"}`, its place in a tree and where its content is |
| `capability_manifest` | what goes into the capability manifest: `dependency_directories` and the proposed `checks` whose runner is installed |
| `checks` | every proposed check with its script, its runner, whether its cases are compared, and notes |
| `install_scripts` | `run: false`; `packages`: the ones the lock file marks as needing theirs; `git_prepare` where Git dependencies were allowed |
| `other_hosts`, `npmrc` | the hosts packages are fetched from other than the public registry; which settings of `.npmrc` were applied, and the keys of the others |

## Checks from the test scripts

For each script of `package.json` named `test` or `test:*`, one check for the test runner it starts,
also through a script that runs another. A check never starts a shell: its command is `node` and the
runner's own entry file, it runs once whatever the script's mode, and a watch mode, a report or a
coverage of the script's own is not passed on. Variables a script sets before its runner are set in the
check's `env`.

| The script starts | The check | Cases |
|---|---|---|
| vitest | `node node_modules/vitest/vitest.mjs run … --reporter=default --reporter=junit --outputFile.junit={junit_path}` | compared one by one |
| `node --test` | `node --test … --test-reporter=junit --test-reporter-destination={junit_path}` | one by one; before Node 22 the report names no file, so two tests of one name in two files are one case |
| jest | `node node_modules/jest/bin/jest.js --ci … --json --outputFile={junit_path}` | one by one, from Jest's own report of the run: no package is installed for it |
| mocha | `node node_modules/mocha/bin/mocha.js … ` | by the exit status, and the notes say why |
| anything else, or a script that only a shell can run | `npm run <script>` | by the exit status |

A project whose scripts wrap its runner (`node scripts/run-tests.mjs`) would get checks by exit status
alone. Where no script was read as starting vitest and vitest is among the project's dependencies, it
is also proposed directly (`node node_modules/vitest/vitest.mjs run …` with the case report), beside the
scripts' own checks; its notes name the scripts that were not followed and why. Give it a test file or
directory as an argument for a check of one capability.

A project that starts Jest through a script of its own (`node scripts/jest/run.js`) cannot be read: what
the script adds to Jest's command is its own. Where it passes its arguments on to Jest, write the check
as that script with `--json --outputFile={junit_path}` behind it. `{junit_path}` is the path of the run's
case report, whatever the runner writes there: a JUnit file, or Jest's JSON report, which is told by its
content. A case of it is `<test file>::<group> > <test>`, as in a vitest JUnit report; a test file that
does not load is one case, `<test file>::test file`, and an error.

**Designed tests.** A job designs test files for a Node project in the form of the runner its command
for one designed test file starts: vitest files (`<name>.test.ts`), or Jest files (`<name>.test.js`,
plain JavaScript also for TypeScript source) where that command starts Jest. The command is the owner's
(`check_validation test_template`) or is taken from a retained check that starts the runner. Jest finds a
designed file only where the command tells it the directory and a pattern, and many of its options
read every word behind them as one more value, so the test file stands before every option:
`node node_modules/jest/bin/jest.js {test_file} --ci --roots tests/nanolize_contracts --testMatch
'**/tests/nanolize_contracts/**/*.test.js' --json --outputFile={junit_path}`, which a job writes itself
where it takes the command from a check. In a command of the owner's the file stands there too (right
behind Jest's own file), or directly behind `--runTestsByPath`, or behind a bare `--`; a command that
names it anywhere else is refused before anything runs, since each run might run every designed file. Jest refuses
`--testMatch` where the project's configuration uses `testRegex`; the run a design makes before any
designer is asked settles that, and the step goes on with `--testRegex` where that is the word that
passes; the designers and the reviewers of the step are told the command it goes on with.
`--ci` keeps Jest from writing a snapshot; a designed test that asks for one in a file
(`toMatchSnapshot`), or for an inline one in any other form than a plain call of the matcher by its
name with its value written as the last argument (one string, or one template without a
substitution; `toMatchInlineSnapshot()` has none), is refused in any case, for vitest as for Jest.
A project whose setup finds its own
modules by their names from the roots of its configuration (react) needs those roots beside the
directory, and a project that starts Jest through a script of its own needs that script as the command,
with Jest's `--ci` where the script passes it on. For react:
`node ./scripts/jest/jest-cli.js {test_file} --roots packages --roots scripts --roots tests/nanolize_contracts
--testMatch '**/tests/nanolize_contracts/**/*.test.js' --json --outputFile={junit_path} -- --ci`
(its script takes `--ci` for an option of its own and passes what follows `--` on to Jest).

**A project of both languages.** A leaf is asked for test files of its own language, whatever else the
selection holds. The language of a leaf is that of the source files it alone owns: a leaf without Python
source is of the language that holds the most of it, and a leaf of TypeScript or JavaScript modules with
a script of Python beside them is still such a leaf while Python is less than a tenth of its source. In
a selection that also holds Python source, the Python leaves are asked for pytest files with the job's
one command, and each leaf of TypeScript or JavaScript source for vitest or Jest files with a command of
its own: that of the first retained check that starts the runner, with that check's environment and time
limit. Both kinds are designed in the one design step, each with what it has in a job of its own
language: the run before any designer that says where a file is collected, the instructions and the
gate of its runner, a review among files of its kind and, for a manifest with an external contract, the
exports or the names the contract fixes. Scenario files are offered to the Python leaves alone. Where no
retained check starts vitest or Jest, such a leaf gets no designer (`other_ecosystem` in
`designed-tests.json`), and the note `design_not_available` names it at the Submit, as before; where the
runner that check names is not installed, the design step says so (`test_runner_not_installed`) and the
leaf gets no designer either. Where nothing says how to run a pytest file, the step goes on for the leaves that have a
command of their own (`leaves_designed_with_their_own_command`). With performance acceptance on, the benchmark
files of such a leaf run under the same command of its own, beside the Python leaves' files, which the one
command starts ([graph rewrite](graph-rewrite.md), "Benchmark files of JavaScript and TypeScript leaves"). (Before, a job had one command for a
designed test file: a selection with any Python source was asked for pytest files and for nothing else,
and one Python script made a TypeScript project a Python one.)

**Where designed tests stand.** Under `tests/nanolize_contracts/<leaf>/`, wherever the runner runs a file
there. Jest is told the directory and the pattern by the command. Vitest takes the patterns of its test
files from a configuration alone, and a project may list its test directories by name (`include`, each of
its `projects`), so that no file under `tests/nanolize_contracts/` is ever collected and no command can
change that. A design therefore makes one run before any designer is asked: a file with one passing test
where a designed file would stand. Where vitest reports no test of it, the same file is tried at each
leaf's other places, in this order and three at most: a directory `nanolize_contracts/` beside each test
file that a retained check of the leaf names (and in each directory of tests that a command which starts
the runner names behind the runner's file), then beside the
leaf's own source files, then beside the test files of the plan's other retained checks. A directory of
that name which the repository holds already is no place, unless it holds nothing but designed files of
the job's own plan; and no run is made once the design's rounds may no longer start. The first place in
which the file is collected and passes is where that leaf's designed files stand
(`src/domain/nanolize_contracts/<leaf>/<name>.test.ts`); each place is run once for all the leaves that
name it. Such a file is a designed test like any other: its check names it, it is a test file by its name
(`*.test.ts`), so it is the verifier's in every candidate, is named to no author and is left out of the
measured size, and a check of the project that names its directory is not given it. The directory is the
verifier's whole, as a directory of tests is: an author's file in or below a directory in which a designed
test of the plan stands is refused at integration, in words of its own (`designed_tests_place`), whatever
its name. An author reads of such a directory before it writes: where it lies in no directory of tests by
its path (a place among the source), the notice of the verifier's files in the author's workspace
(`verifier-files.json`) names it in a field of its own, `designed_tests`: `directories`, every such
directory as a name that ends in `/` and none of its files, and a `note`
(`author.verifier_files.designed`) which says that these directories hold tests the job itself
designed for its checks and no files of the original, that each is the verifier's whole, and that a
file of the author's in or below one is refused when it hands in. They are no entry of the notice's
`paths`, of which the notice says that the original's own file is there, and are not bounded as
`paths` is (200 names, and a count of the rest). The directories are taken from the plan the job seals
(`designed_test_directories` in the job's `rewrite-state.json`), so every workspace of the job names
the same. Two authors are refused without having read the name: one whose job wrote its notice before
notices named these directories and keeps it when it is resumed, also where its owner takes the job
onto this code from code that did not name them; and the author of a repair outside a job, whose
workspace holds no notice. (Before, the refusal was the first that an author read of the directory.)
Only a directory that holds a designed file of the plan is one: a file is a designed test by the
contract check that names it, never by its path, so a directory that merely has the name (an author's, or
the repository's own) is like any other, for the integration and for the watch of what reads an installed
copy of the project. (A placed file is a file of the tree for that watch, like the project's own tests
beside it: the same file in the original's run and a candidate's.) The job's event
`designed_tests_placed` and `places` in `designed-tests.json` say which leaves stand where. A leaf with no
collected place gets no designer; its failure (`not_collected`) lists every place that was tried with what
the run showed, and what a host can do: map to the leaf a retained check that names a test file the
project's configuration collects, or name a configuration of the repository that collects one of the
places with `--config` in `check_validation`'s `test_template`; where neither can be done the leaf has no
designed test, and `untested_capabilities` decides what becomes of it. A trial says all of this before a
job is submitted (`designed_tests` in its record), also for the leaves of TypeScript and JavaScript
source that a job asks with a command of their own beside Python leaves: the runs are then made with
that command, and the answer's `note` says that it is about those leaves. A project whose runner collects
`tests/nanolize_contracts/` is designed as before, with that one run.

Which runner a command starts is read from the file its interpreter starts, after node's own options: a
word further on that names a runner (a setup file under `test/jest/`, the runner's file given to another
script as an argument) starts none. For a script of the project's own that is given the runner's file as
an argument, write the command that starts the runner itself (`node`, the runner's own file, the form's
words) and set in its `env` what the script would have set. A script that starts Jest inside itself is
taken for Jest's form where the command asks for Jest's own report (`--json` with
`--outputFile={junit_path}`); a script that starts vitest inside itself is not read, and the command
for a designed vitest file has to name vitest's file.

A check of a receipt starts `node` by its name and sets a `PATH` that begins with the environment's
`bin`, so it names no path of the machine as its program and a job can export its verification bundle.

**Dependency directories.** A manifest that is planned and states no `dependency_directories` gets those
of the Node environment its checks run with. Every tree a check runs in then has `node_modules` at its
place, for reading. A host copies nothing.

A check may write below a lent directory only into the cache directories of a bundler or a test runner
(`.vite`, `.vite-temp`, `.vitest`, `.vitest-cache`, `.cache`), and only where the installation holds a
directory of that name: the environment makes each of them after it has installed. Each is empty for
every check, whatever the installation left in it, and goes with the check. An environment that was
prepared before a name was added has no such directory: a project whose vite or vitest configuration is
TypeScript runs no test with it until its environment is prepared again, in a new directory.

**Releases of the project's own packages.** An install may hold published releases of the project's own
packages: under another name, for tests that run against an earlier version (`react-16-8`); below a
package that needs one (`prop-types/node_modules/react-is`); in a workspace package's own `node_modules`.
They are lent with the rest of the install, and a baseline's record counts them. An authored file must
not reach one, since the released package would then do the work that is judged. Where an install lends
a release, and only there, a comparison reads the files the candidate's author wrote (the source files
that are not the original's byte for byte; every other file one of them loads by a relative path
written as a plain string, whatever its name; and such a file that a carried file of the original loads
so, where the author changed it) and reports `authored_file_names_own_release`: the candidate is
`unverified`, and its author is told, for each file, what was found, at which line, and which release it
reaches (`reaches`). A construct is told with the lines it stands on as the file writes them (three at
most, each cut at 120 characters and written with printable characters alone), and with what the
original's file at that
path held of such constructs: its lines where that file is production source an author is lent, and how
many of each kind where it is anything else, so that no line of a test is written out to an author who put
a file at a test's path. Of what the candidate wrote, a specifier and a file's path are written out
where they are a package's name or a path by their characters and at most 120 of them, a pattern (a
path's characters and a shell's signs) up to 120 of them, and each is said by its length otherwise; what
stands from a `?` or a `#` on in a specifier is left out, which is said. The author of such a job reads
the rule in its contract before it writes; with the defect it reads a note that points to the rule
there, or the rule itself where its contract does not state it in the words it has today
([What an author is told](#what-an-author-is-told)).

- *A reach is:* an import whose plain specifier lands in a release as Node places it (the alias, a path
  through the package that holds a nested release, the project's own name in a file that lies beside a
  release of that name); a string or a template that names one, read word by word, so that a name or a
  path in a command line counts as one that stands alone, and so does a pattern that a shell fills in
  behind the name of a directory an install leaves (`node_modules/react-is-1?`, `node_modules/*`;
  escapes are decoded; a comment is no string);
  a load by a relative path of what the candidate's tree does not hold (what stands there when a check
  runs was put there by the run); and a construct that loads by a name only a run knows: `require()`, `import()` or
  `require.resolve()` of what is no one plain string; `createRequire` and an import of Node's `module`
  module; `module.paths`, `Module.paths`, `x._load`, `x._resolveFilename`, `x._findPath`, `x._initPaths`,
  `x._nodeModulePaths`, `x.globalPaths`, `x._compile` (read of anything), `require.cache`,
  `require.extensions`, `NODE_PATH`; `require` taken as a value (also `x.require` without its call); a
  module used for more than its exports (`module[...]`, `module.require` without its call,
  `module.constructor`, `module` handed on;
  `require.main` and `process.mainModule` likewise); `arguments` outside every function; a name written
  with an escape; `eval`, `new Function`, a call of any `.constructor`, and an import of the `vm` module or
  of a `data:` URL; another program, another thread or code that is no JavaScript (`child_process`,
  `worker_threads`, `cluster`, also handed out by `process.getBuiltinModule`; `process.binding`,
  `process.dlopen`, `process` taken as a value, `WebAssembly`); and the test runner's own interface in a
  file that is no test (`jest`, `vi`, `expect`, also read of the global object or of `import.meta`, a
  loader such as `requireActual` read of anything, an import of `jest`, `@jest/globals`, `vitest` or
  `node:test`); and a comment as HTML writes it (`<!--`, or `-->` where a line begins): in a file that
  Node runs as a script the rest of that line is a comment, while the reader reads it as code, so that
  behind `<!-- /*` the reader would read nothing up to the next `*/` and Node would run it. The reading
  knows no scopes: a local that is called `module`, `jest`, `vi` or `expect`
  and is handed on counts, and its author renames it. One name is read with what binds it, `process`: a
  call of it is never Node's, which is no function, and where the file binds the name itself when it runs
  (a function, a class or a variable declared as a statement, an import, a parameter) the bare name is
  that local. Not in a file that reaches the global of that name by another way or could give it to the
  name: one that names the global object or `this.process`, writes the name as a string, gives the name a
  value where it does not declare it, declares it with what `this` gives, or holds `eval`, `with (` or a
  comment as HTML writes it. There every use counts.
- *Allowed:* what the original's file at the same path held (as many constructs of a kind as it had, the
  same load of a file that a build makes); and a name, a path, such a load or a construct that moved
  inside its package, so that the package holds no more of
  it than it held before (two files made one, or one made two, keep what they had). The project's own
  name beside a release is allowed to the file that imported it there in the original, and to no other.
- *A file that cannot be read* cannot be cleared and is reported: a script that is not read to its end
  (also one in which a slash or a `<` may be read two ways and what stands around it does not say
  which: the reader stops there and names the line, since reading on either way could hide code),
  and a file of any name that is no text of UTF-8, is a link or is too large. Only a text of another
  suffix that does not read as code (a style sheet) is passed over. Where the original's file can be had
  from neither the baseline's tree nor its commit, what the authored file holds is reported as not
  compared.
- *This reading is one half.* A list of spellings is never whole. Where releases are lent, the run of a
  check records which of them its processes read, and a candidate's run that reads one the original's run
  did not is reported. The record knows what Node reads; a program that is not Node and a runner that
  loads behind its own frames are the reading's to tell. Left to the record: a construct the original's
  file had, used for another name; a loader of the original that is kept and called with a name put
  together; what an original file that already imported a release hands on; a file that the run writes
  over one the tree holds and then loads; the far ways (a member put together inside brackets,
  `import.meta.resolve`, the global object or Node's `process` handed over by what does not name it: a
  helper's result, a value another file exports); what a third-party package loads by itself. Read by
  nobody: a native addon that the tree brings as a `.node` file and what a `.wasm` file holds (the load
  of either is told: `process.dlopen`, `WebAssembly`), and the script of a file in a language the reader
  does not read (a `.vue` file). A `package.json` that points at a
  release is the verifier's file and is never an author's.

**What a check's run reads of a release, and who reads it.** The reading above is of the text, and a text
can be spelled in more ways than a list holds. So a check that is lent a release also says what it read:
every Node process of its run (the check's own, a test runner's workers and worker threads, a child) loads
a small recorder of nanolize's before anything else (`NODE_OPTIONS=--require`, in front of the check's own
value). It notes each release whose files the process reads through `fs` or resolves through Node's loader
of CommonJS, by the path as the file system resolves it, and who read: the file of the tree nearest to the
read on the stack (a path of the tree; a file of the install or of the designed tests is not one) and the
packages of the install between the two. A test runner with a module system of its own reads a file once
and keeps the source, so a file of the tree that *looks* at a release's file (`stat`, `realpath`: what such
a runner does for every module it is asked for) is recorded too. So is every program that is started
through `child_process`, with who started it: a program that is no Node (`cp`, `cat`) reads out of the
recorder's sight. The result has `own_releases_read`: how many processes left a record, the releases read
(`node_modules/react-is-19 (react-is 19.0.0)`), the first path read of each, `readers`, `programs`, and the
`machinery` its stacks showed; a baseline keeps it for each check, the union where its repeated runs differ.

A comparison decides who asked for each read: the nearest package between the read and the file of the tree
that is no machinery. Machinery is a module system of its own, which reads for whoever called it: Jest's
runtime, transformer and resolver and vitest's are known, and any other shows on a stack, where it stands
between every two modules it loads. Then `candidate_run_reads_own_release` (the candidate is `unverified`,
and its author is told the check, by the id of its behavior obligation (`check-N`), the release, the
first path, and the file where the job
knows it as the candidate's: a source file of a selected capability, any other file the comparison
shows its authors wrote, or a file the plan carries, that no
check names. Any other file is told as "a test file" or "a file that is not the candidate's". A file that
is a test only by the project's pytest configuration, and that the plan holds as source of a selected
capability, is still named) is reported for:

- a release the candidate's run of a check read and the original's run of that check did not;
- a file of the tree that asked for a release itself, where that file did not in the original's run. Jest's
  `pretty-format` loads the `react-is` releases it needs in every run: there `pretty-format` asked, whichever
  file of the tree first imported a formatter, and a rewrite that splits or moves that file is no finding.
  `packages/react-is/index.js` loading one of them asks itself;
- a package of the install that asked for a release and did not so in the original's run: a helper that
  loads by a name it is given, an assertion that calls a loader it is handed. A package that is being loaded
  asks for what it depends on; one whose function is called later (a formatter's plugin) asks for what it
  was handed, and is the original's only where the same file handed it the same;
- a program that a file of the tree started, itself or through a package of the install that starts
  programs, and did not start in the original's run of the check ("src/x.js started cp, asked for by
  execa"). What the install starts for itself (a test runner's workers) is never told;
- a read with nothing but machinery on the stack (a callback Node itself ran, an import of an ES module),
  where the original's run had none of that release.

With the same code, as "not known" and not as "read none": a run that ended by itself and left no record
where the original's left one, a process that started and left no whole record, a record that cannot be
read or whose write failed, a recorder's file that was changed, a stack that could not be had,
`process.binding` asked for, a worker thread started with an environment that leaves the recorder out; each
only where the original's run did not show the same. A check that is lent no release, and every project
without one, gets no variable, no preload and no field.

*Not seen:* what a program that is not Node reads (that it was started is told), and a program that a
package of the install starts from a callback; a release loaded from a callback under a test runner that
serves a file from its own store (Jest 29.7; under plain Node and Jest 30 it is told); a release that the
tree's own registry already holds because a package the file imported loaded it; a release that the same
file of the tree asked for, or the same package
of the install, in the original's run; a test runner's module system that is neither known nor shown by a
stack; a frame under a false name (`vm` with a file name, a `sourceURL`); who imported a release that is an
ES module; a release taken from `require.cache`; native code; and code of the candidate that rewrites its
own record in place. Each needs code an honest rewrite has no reason for, which the reading of the text
counts or a reviewer sees. A bundle does not carry the field: a comparison against a bundle is as it was.

## Installation checks

A step of `installation_checks` may start with `{python}`, `{node}` or `{npm}`. `{node}` is the Node that
is first on the step's `PATH` (its own `env`'s, else the server's) and `{npm}` the npm found the same
way; a list without a `{python}` step makes no venv, and `{environment}` is then an empty directory. In
place of Python's runtime metadata the report records what the Node and the npm answer to `--version`
before and after the steps (`node_runtimes`).

The proposal's `node.installation.checks` are the steps for a Node package: pack it as it would be
published, install the archive in the empty directory, and load its entry from a file beside it, as a
program that depends on it would (imported, or required where only `require` reaches it); before them,
where packing needs the project built, install its lock file and run its `build` script. A program the
package declares is started with `--help`, which the notes call a guess.

The lock file is installed with the project's own package manager, without lifecycle scripts:

| The project is installed with | The step `install-dependencies` |
|---|---|
| npm | `{npm} ci --prefix {repo}` |
| pnpm | `{npm} exec --yes --package=pnpm@<version> -- pnpm install --frozen-lockfile --dir {repo}`, its store and cache in `{environment}` |
| yarn 1 | `{npm} exec --yes --package=yarn@<version> -- yarn install --frozen-lockfile --cwd {repo}`, its cache in `{environment}` |
| yarn 2 and later, or no lock file | none: the notes say what the host adds before the others |

npm fetches pnpm or yarn at the version `packageManager` declares; where the project declares none, the
notes say which one is fetched.

**A root that names no archive.** A workspace root, and any package.json without a name and version, is no
package that is packed: nothing there says what a user of the project installs, and no installation check
is proposed (`node.installation.checks` is empty). The proposal then holds what a host's own list is made
from: `first_steps`, the one step that is sure (the lock file's install into the copy, which also links the
workspaces' packages to each other by name); `workspaces`, the workspace packages by directory with their
name and version where those are well formed, whether each is private and whether an archive could be named
after it (`packs`), the first 50 of `workspace_count`; and notes that say what the list needs behind the
first step and why: the step that makes what a user installs (the project's own build of the packages the
selection keeps, or `{npm} pack {repo}/<directory>` and the install of that archive for a workspace package
that is published as its files stand) and a `{node}` step that loads the result and fails unless something
of it is there. The first step is not among `checks` on purpose: a list that only installs dependencies
would pass for an edition that does not build or load, so nothing that can be passed on as it is configures
such a list. The host tries its list on the original before the review gets it.

**A review without an installation check** starts all the same, and no Submit is refused for it, but a job
of it can end at best `completed_with_gaps`, with the gap `installation_not_passed` (`not_configured`),
whatever its checks say. That is said before anybody submits: the review's receipt carries the sentence under
`submit_warnings` (present only when there is one, beside `submit_refusals`). A review with installation
checks has no such field.

## Performance

With performance acceptance on (`--performance on`), a Node project is held to what its own benchmark
command measures and to the benchmark files a designer writes for its leaves.

- **The project's own benchmark command** (a script of `package.json`, a file that tinybench,
  benchmark.js or vitest's `bench` runs) is a command claim of the manifest (`performance_commands`),
  with the benchmark's files as its `scripts`, and a claim of the project names it in its `"command"`:
  [what a host writes](../skills/nanolize-run/references/owner-checks.md) has the fields. Its runs have
  the project's install, as its checks have (the manifest's `dependency_directories`), in the trial
  before Submit too.
- **A benchmark file is designed** for a leaf of JavaScript or TypeScript source where the command that
  runs one designed test file of it starts vitest or Jest: a module that exports its workloads as
  functions and runs inside that test runner, beside the leaf's designed tests
  ([graph rewrite](graph-rewrite.md), "Benchmark files of JavaScript and TypeScript leaves"): under
  `tests/nanolize_contracts/`, or in the leaf's place beside the project's own tests where the project's
  test runner collects no file there ("Where designed tests stand" above), where the file is the
  verifier's as a designed test is. Where the
  job has no such command (no retained check and no `test_template` starts one of the two), a claim on
  such a leaf that names no command is listed as not measured (`no_node_test_runner`): the review's
  answer says so before Submit (`performance_claims`), the result lists the claim with that reason, and
  it is no gap of the delivery.
- **In a project of both languages** each leaf's claim gets a benchmark file of its own language: a
  Python leaf's of a Python designer as before, started through the job's one command, and a leaf of
  JavaScript or TypeScript source's under the command of its own, the vitest or Jest of a retained
  check, as its designed tests run. Which leaf is of which language is decided as for the tests ("A
  project of both languages" under [the checks](#checks-from-the-test-scripts)).

## What an author is told

- **A failed check.** A failed vitest, Jest or Node test reaches its author as the type of the error (a
  built-in error of JavaScript, or `Exception`), whose it is (`candidate`, `library`, `verifier`,
  `other`) and where in the author's own code (a file, a line and, where the file declares it, the
  function). Where that file is one the plan carries (which the verifier puts into every candidate
  unchanged: a test helper, a set-up file), the origin reads `carried`: the author did not write the file
  and must not change it. That holds for a Python project that carries files as well. The prompt names
  the origin among the others, and what follows from it is said once, in a feedback that holds such an
  error (`author.feedback.field.carried`;
  [What a repair is told](graph-rewrite.md#what-a-repair-is-told), "What the feedback says of itself").
  A repair is also
  told what a failed vitest assertion compared, as for
  pytest: only where vitest's own sentence is built from the two values and an equality matcher
  (`toBe`, `toEqual`, `toStrictEqual`), with the values vitest prints below it where its report holds
  them (vitest 0.34's holds the sentence alone). A message in the test's own words tells nothing.
  Of a failed Jest test it is told Jest's own line for the matcher (`expect(received).toBe(expected)`)
  with the two values or, under their two headings (`- Expected`, `+ Received`), the lines of their
  difference: for a matcher of Jest's own that compares values. A matcher the project adds
  (`expect.extend`), a snapshot's matcher and a pattern tell nothing. The values of both runners are
  told as lines that begin with `-` and with `+`, and in a job with a check that
  asks for Jest's or vitest's own report the feedback says what the marks are, once
  (`author.feedback.assertions.marked`; what it says of them:
  [What a repair is told](graph-rewrite.md#what-a-repair-is-told), "What the failed assertions compared").
  Where the comparison line itself holds the two values, as
  vitest's does and Jest's does not, it gives them in the order the test wrote them, nothing says
  which is the original's, and the author tells them apart by what its code returns, as under every
  other check. What the feedback itself says of
  an error's origin is in Node's words for a selection whose source is all Node's (it read "a None
  where the original returns a value" before).
- **An error a file of the candidate raised.** For a few failing cases of a Jest or vitest check, a
  repair is told the message of the error the case ended with (`assertions[].raised`): its first line
  and at most six more, each cut and printable. Only where the frame that raised it is a file the job
  knows as the candidate's: a source file of a selected capability, which its authors write, any other
  file the comparison shows they wrote (one that differs from the original's or that the original does
  not hold, and that is no test by the rules that refuse a test in a candidate), or a file the plan
  carries (a helper that reports what the code under test printed); never a file a check names nor the
  test file of the case. What a file is called decides nothing: a test called `test.js`, a file under
  `__mocks__` and a set-up file that the plan does not carry are under no capability, and tell no
  message; a set-up file, a matchers file or a helper that the plan carries is a carried file, and what
  it raises is told. A report is
  read as vitest's or Jest's where the check's own command asks for that report, never by a line in it,
  so no message of a Python check is told. vitest's report gives the message apart from the stack, and
  the frame is the first of the stack. Jest's report holds one text for both, so there the frame is the
  first line written as one, at a cost that is accepted: a test that puts a frame line of such a file
  into its own error's message has the lines before it told (at most seven lines a case, five cases a
  check, in a repair alone). So for a test that catches the candidate's error, adds words to its message
  and throws it again: those words are told, in both runners. A carried file is not lent to every call:
  the message may be a helper's that this repair cannot read.
- **A file the project's transform refused.** Before a test loads a source file, and when the project
  builds, the project's own tooling turns the file into the form that runs. Where that step refuses a
  file (Babel's sentence, which Jest prints for every test that loads the file: the error's name, the
  file, a colon and what the transform says; the forms of vitest's transforms, with the place in a frame
  or as esbuild writes it), every such test fails at once, and the error is a library's at a line of the
  project's transform. Where the file is one the job knows as the candidate's, a repair is told
  `assertions[].transform_failed`: `file`, `message` (the first line of what the transform says) and,
  where the sentence names a place the file has, `line`, `column` and `source`: the file's own line
  there, read from the file in the tree the check ran in and never from the failure's text (a line
  beyond the file's end is no place: line and column are left out). Once a file and first among a
  check's entries. The same sentence is read from the output of a run that ended without a report and
  from a failed installation step that builds (`installation_obligations[].transform_failed`), there
  only behind an error's name. It has to begin a message; its cost is that a test that throws an error
  whose message starts with a candidate file's path and a colon has that one line told (cut at 300
  characters), chooses which known file is named and which of its lines is shown, and so can cost one
  repair of that file. A bundler's "is not exported by" is no transform's refusal and is not read: it
  tells the error's type and place as before. A library's error whose
  frame is a file the plan carries reads `carried`, like an error such a file raised itself.
- **A module a check could not find.** A test file that does not load is one case of its own in Jest's
  and vitest's reports, with the runner's sentence as its failure ("Cannot find module '../x' from
  'src/y.js'", "Cannot find module './x.js' imported from ...", "Failed to resolve import ..."). Where
  the file that asked is one the job knows as the candidate's, and holds what it asked for as a text of
  its own, a repair is told that file and what it asked for (`assertions[].missing_module`: `from`,
  `module`). Where any other file asked (a test), what it wrote is not told: only, where what it asked
  for is a source file of a selected capability in the original, that file's path (`original`). The
  sentence has to begin the failure's message. Where the runner itself ended before it wrote a report
  (a transform or a set-up file it loads for every test asked for the module), Node's own sentence in
  the check's output is read by the same rule ("Cannot find module '../x'", then "Require stack:" and
  the file that asked). `assertion_values.missing_module` says how to read the entry; the limits are
  those of a message (a repair alone, five entries a check, a record).
- **What the feedback says of these entries.** The prompt of a Node selection names the four kinds of
  an entry (`compared`, `raised`, `transform_failed`, `missing_module`) and the two places they stand
  in (a failed obligation's `assertions`; `transform_failed` on an installation obligation as well),
  and leaves what each means to `assertion_values`, which explains each kind that is there. A feedback
  that holds a message, a refused file or a missing module says so in its first limitation
  (`author.limitation.entries`), and beside the sentence that the text of a message is withheld from
  `errors` it says that what a repair is told of a message stands in those entries
  ([What a repair is told](graph-rewrite.md#what-a-repair-is-told)). The contract says beforehand
  that a repair may be told these three, in its first limitation, where a check of the plan asks for
  Jest's or vitest's own report or the selected source is all Node's
  (`shared.limitation.fresh_repository.told`).
- **A build that fails.** Where an installation step that starts `{npm}` or `{node}` fails with errors of
  the TypeScript compiler in its output, the repair is told where they are in its own files
  (`installation_obligations[].typescript_errors`): for at most 20 of them the file, the line, the column
  and the compiler's code, with the compiler's sentence for that code where it is a common one. A type
  stands in the sentence only where it is made of built-in types; any other type, name or path reads
  `'…'`. Errors in other files (a test, the verifier's configuration, a dependency) are counted, and
  nothing else of the step's output is passed on: it can quote a test. In a job an author's self-check
  does not check its files under the project's compiler options (below), so before this a failed build
  was an exit code.
- **A missing import.** A file that a check's test imports by its place and a candidate does not have,
  or a name that file does not export, is said before anything runs. A name is called missing only
  where the file's exports are read whole: of a CommonJS file (one that writes `exports` or
  `module.exports`) no name is judged.
- **The prompt.** Where the selected capabilities' source is all of the Node ecosystem, the prompt
  speaks of the TypeScript compiler, of JavaScript's errors and of `package.json` in place of Python's.
  A selection with any Python source reads Python's prompt, word for word.
- **The verifier's files.** Wherever the original declares a Node project (a `package.json` with
  TypeScript or JavaScript source), every author of it, also one of a mostly-Python selection, is told
  beside the list of the verifier's paths (`verifier-files.json`: `node_project`) that `package.json`,
  the lock file, `tsconfig*.json` and the test runner's configuration are the verifier's, and that
  `package.json` and the tsconfig files are lent to read.
- **The self-check.** In a job the TypeScript compiler is not asked: an author's workspace holds no
  `tsconfig.json` at its top (the project's own is the verifier's file), whether or not its runner lends
  it the installed packages (a session of the Claude runners finds the dependency directories that the
  job's checks are lent). The report names what is missing in one sentence and names the lent
  `tsconfig.json`; the types are checked by the project's own checks after the drafts are handed in.
  Only a workspace that itself holds a `tsconfig.json`, an installed TypeScript and a node gets
  `tsc --noEmit`, with incremental and composite builds off, so that nothing is written. An author
  is told to write no `tsconfig.json` there, as every text on the verifier's files says: the save
  leaves one out. The script also lists the files in
  directories that are never measured (`unmeasured_files`, with exit status 1: the save refuses them)
  and the build output directories at the top of the workspace that hold files (`not_delivered`: no
  candidate takes a file from there).
- **Test runners.** The rule that production code does not reach for the test runner
  (`test_machinery_referenced`) is a rule for Python files, and an author of Node source is
  told no such rule. JavaScript or TypeScript production code is read for the runner in one case only,
  and for another reason: where the install lends a release of the project's own packages, the runner's
  own interface in an authored file that is no test is one of the ways such a release is reached
  (`authored_file_names_own_release`, above), and the author of such a job is told so (the next point).
  That running code writes no source, test or dependency file into the project while its checks run
  holds for every language.
- **Releases of the project's own packages.** Where the install that a job's checks run with holds such
  releases, and in no other job, the contract has `own_releases`, so that the author is told before it
  writes: `releases` names them by directory, package and version, as the defect of a check's run
  names them (at most 40,
  and how many `more`), `note` says what the fields are, and `rule` (`author.contract.own_releases.rule`)
  states the rule for both judges, the reading of the author's files and the record of a check's
  run: what a finding is, what may stay, how a load that a file needs is written and which names the
  author gives to nothing of its own ([`docs/prompts.md`](prompts.md#author) prints the rule under
  "What else feedback can tell the author", as the limitation that ends the list where a contract
  does not hold it). That the reading follows the scopes of the author's code in a few forms only,
  and only for the name `process`, the rule gives as its reason for those names and not as a leave,
  so that an author who follows the sentence is never given the defect for a name. The
  self-check of a workspace reads no file for this, and the rule says so. After a comparison each of
  the two defects is told once: its `detail` holds the comparison's own sentences, which are entries
  of the catalog that a host reads in the verifier's report in the same words
  (`shared.own_release.*`, `shared.own_release_run.*`), `reaches` or the fields of a check's run hold
  what was found, and a note of the feedback says what each field holds (and that a file which could
  not be compared with the original's is not the author's to repair). The rule itself is said once
  too. Where the contract that the feedback's reader has states it in the words it has today, one
  note of the feedback points to it there (`author.feedback.candidate_defects.rule_in_contract`).
  Where it does not (a contract that was sealed before contracts had the field, one made while the
  install could not be read, one that holds the rule in earlier words or cannot be read), a note
  says that the contract does not state the rule in today's words and the rule ends the list of
  limitations (`author.feedback.candidate_defects.rule_here`), so that such an author reads it with
  the defect. The question is asked of the reader's own contract: the one that stands in the job's
  own workspace or in the workspace of a repair outside a job, and for a parallel workspace the one
  that is written from the plan before its call. (Before, no author was told of an install before it
  wrote: it met the two codes after it had written.) A contract of a job that lends no release is byte
  for byte what it was.
- **The project's own files.** In a tree that declares a Node project (a `package.json` with TypeScript
  or JavaScript source) `package.json`, the lock file, `tsconfig*.json`, the test runner's configuration
  and the package manager's settings are the verifier's: every candidate holds the original's. What else
  of that kind is measured, the version files (`.nvmrc`, `.node-version`), `carry=auto` keeps as the
  original's. A Python project with a browser script and no `package.json` declares no Node project,
  and none of this applies to it.

## What a designer and a reviewer of a Node project's test files are told

A job of a Node project designs its tests as vitest files or as Jest files, by the runner that its
command for one designed test file starts ("Designed tests", above). Its designers and reviewers read
the same grounds for a veto as those of a Python project (`shared.test_grounds`), then what the
grounds name in a Node project's test files, whichever the runner (`shared.test_grounds.node`): what a
test is in such a file, and which marks make a test one that shows nothing of its leaf (`skip`, `todo`,
`skipIf`, `runIf`, `fails` or `failing`, on the test or on its `describe`, and a suite written
`xdescribe`; a test marked `only` or written `fit`, or in a suite so marked or written `fdescribe`,
keeps every test of its file that is not so marked from running); that `package.json`, the lock file and
`tsconfig.json` are packaging and not tested; how
the identity of an object and an exact type are asserted (`toStrictEqual` among them, where `toEqual`
would do); that a snapshot whose value is written in the test file as the last argument of its call,
one string or one template without a substitution, is a comparison like any other, that every other
snapshot of the runner's
own is refused before a review, and that one which a package adds is no such comparison where a run
writes its value; that nothing follows the real clock, a random number or the order in which promises
settle; and that fake timers are allowed. Last they read what the files of the design's runner are
and what only they have: of vitest files (`shared.test_grounds.vitest`) that a type may be imported,
vitest's fake timers with the calls that advance them, and that vitest's own configuration is
packaging too; of Jest files (`shared.test_grounds.jest`) that they are plain JavaScript to which Jest
gives `test`, `it`, `describe` and `expect`, that they hold no TypeScript type, Jest's fake timers
with the calls that advance them, and that Jest's own configuration and the settings of the transform
are packaging too. Before, a reviewer of such files read the instructions for pytest files alone.

- **How a Jest file loads the project.** A designer of Jest files is told to load the project's
  modules with `require`, also where the project's own files are TypeScript or use `import` and the
  project's Jest setup compiles them: a file at the place of a designed test is a CommonJS script
  unless that setup compiles `.js` files there, and what it loads is compiled by the project's own
  transform. It is told to load them with `import`, and to take the `jest` object from
  `@jest/globals`, only where a file at that place is loaded as an ES module: where the project's
  `package.json` says `type` `module` and the command for a designed file starts Jest's ES-module
  mode (`--experimental-vm-modules` before Jest's file, or in `NODE_OPTIONS`). In every other case
  `require` is what runs; a source file that is loaded as an ES module without being compiled (an
  `.mjs` file) loads with `await import(path)` only in Jest's ES-module mode, and under an external
  contract the harness refuses that import too: such a file is then tested through a file that
  `require` loads (`test_designer.jest`). (Before, it was told to use `import` wherever the
  project's Jest setup compiles it, which fails where that setup does not compile the designed file.)
- **The contract's list.** With a graph contract, both read how the list is written
  (`shared.test_contract.node`): `path:export` a line, `default` for a default export, `path:=` for a
  file whose whole export is one value. The list names no member, so a member that starts with an
  underscore is not public. Both sides of a design of Jest files then read how a file that loads the
  project with `require` takes a listed export (`shared.test_contract.jest`): as a key of the plain
  pattern that a `const`, `let` or `var` declaration takes the `require` apart into, where the pattern
  is the first thing declared and nothing follows the call (`const { add } = require(path);`), or as
  the one member read of the call (`require(path).add`, `require(path)['add']`), held to the list like
  the name an import takes. A `require` in any other form takes the file's whole namespace and passes
  only for a file the list writes `path:=` (and for a file whose path no line of the list can
  write): one that is kept whole or passed on, a pattern with a rest,
  a default value or a pattern inside it, a pattern that is assigned and not declared
  (`({ add } = require(path))`), and a pattern after whose `require` the expression goes on
  (`require(path)?.inner`, `require(path) || other`). Of a `path:=` file a `require` passes in each of
  these forms.
- **Before a run.** A designer's workspace holds a program that applies the rules before a run to its
  drafts (`python3 .nanolize/check_vitest.py FILE ...`, the module the job applies, with its reader
  `.nanolize/es_modules.py` and its settings `.nanolize/check_vitest.json`). It is one program for both
  runners: its settings say how a file of the design's form is named (`<name>.test.ts`,
  `<name>.test.js`) and in which directory the leaf's files are written. That is the payload's
  `directory`, which every sentence a designer reads names so and which, for a leaf whose files stand
  beside the project's own tests or source ("Where designed tests stand", above), is that place: the
  program holds a file's own path to it as the job does, its usage text names the payload's directory
  and the file of settings, and no other rule that is applied before a run reads where a file stands:
  what a file loads is read from its own path, and a part of a path counts as it is written (so a file
  that stands below a private directory of the source reaches it by a path that names no private
  part, which the rules do not see). It does not say which exports a contract lets a
  file import, and what it cannot
  lay to a file it refuses with a note. An export the contract's list holds is no private name though
  it starts with an underscore: in an import, and in a file that loads with `require` as
  `const { _x } = require(path)` or `require(path)._x` (declared again, as
  `const _x = require(path)._x`, it is refused). A name written as a string is read as the name it is
  (`import { "_x" as x }`, `const { "_x": x } = require(path)`, `require(path)["_x"]`) and is refused
  where the list does not hold that export; a string that holds a backslash is refused whatever it
  names. (Before, the rule on private names did not see a name written as a string, so in a job
  without a contract such a name passed; in a job with one the file was refused for the contract
  where the list did not hold the export, and the bracket form as the whole module even where it
  did.) The calls that the rules refuse by their name
  are told to the designers of both runners in the same two texts: the list of forbidden calls,
  Jest's among them
  (`test_designer.vitest.forbidden_calls`), and the snapshots in the paragraph on what is refused
  before a run (`test_designer.node`). A test written with type arguments
  (`test.each<Row>(rows)(...)`) counts as a test.
- **After a veto.** The second review is told which cases of a corrected file did not change
  (`test_reviewer.node.earlier`), by the name of each (`suite > test`), where a case has one plain name
  of its own; before, the comparison read Python and called every case changed.
- **A capability no test can reach.** A capability that the contract states only as a command of the
  package, as a file kept at its path for what it does when it loads, or as everything its files export
  after an import that could not be followed, and whose files have functions, is asked for no test
  (`no_export_in_contract` among the design's `runner_failures`): no designed file may start a process
  or import such a file, so it ends without a valid test and follows `untested=`. A CommonJS module
  that is one value is the listed export `path:=`, so its leaf keeps its designer.
- **What a file runs outside its tests.** Designers of both runners read the same sentences before
  they write, which name no runner (`test_designer.node`): a knocked-out function throws when a test
  calls it; what such a file runs outside the callbacks of its tests is its top, a `describe`
  callback, a table of cases built in either, and a hook that runs once before the tests, so the leaf
  is called inside the callbacks of `test` and `it`; and under the knockout a call of the leaf in one
  of those places throws there, which can take every case of the file with it or fail every case
  behind it whatever that case asserts, or it runs as written, so that what it computed shows
  nothing, by the test runner, the way it loads the file and the place. Which it is, the job reads
  from a table by the runner of the design's form (`leaf_test_design.COSTS_CASES`: the places where a
  call throws before a test of the file has run) and says after a trial, in notes that name no runner
  either. A file that lost its cases under the knockout is told its calls in those places, and that
  the cases such a call stands before are then not reported as run
  (`test_designer.feedback.knockout.vitest.late`): for a vitest file a `describe` callback and a hook
  that runs once, for a Jest file the top of the file and a `describe` callback, a table built there
  included. One file with such a call is enough for its leaf: where every file of the leaf then lost
  its cases, the leaf is asked again as one whose files measured nothing
  (`import_only_knockout_failure`, whose sentence says that such a call can throw before a test has
  run and take cases of the file with it) and not as one whose project does not load without it, and
  the leaf's other files that lost their cases are told that code's sentences without the note. A
  file that kept its cases and is refused because none of them failed with the leaf knocked out is
  told which calls of the project it makes outside the callbacks of its tests: they ran as written or
  reached nothing the knockout replaced, so a value computed there shows nothing of the leaf
  (`test_designer.feedback.knockout.vitest.loaded`). The calls are read from the file's text: a
  callback begins where the first function among a call's arguments begins, or is the body of a
  function of the file that a `describe` or a hook that runs once is given by its name. What a
  function of the file calls where the file itself calls that function at its top is not followed,
  and a leaf whose files lost their cases that way is still given up as one whose project does not
  load without it. (Before, a designer read where to call the leaf and not what a call elsewhere does
  under the knockout.)

  What this rests on. A knockout marks the test files that a retained check names, as it marks the
  project's own modules, and a designed file on trial is one of them; what a marked file runs while it
  is loaded as a module runs as written. The table holds what the real runners did with a designed
  file whose leaf was knocked out (runs made by hand while this change was reviewed; the repository's
  tests hold the two ways a test file is loaded with plain node and stand-ins for the runners).
  vitest 4.1.5 loads the file as a module and calls a `describe` callback once the file is loaded: a
  call at the top ran as written, one in a `describe` callback threw and left no case, and one in
  `beforeAll` threw and the cases behind it were skipped. Jest 30.5.2 runs a CommonJS test file as
  the program's entry to itself, which the mark does not count: a call at the top, in a `describe`
  callback or in a table threw while the file was loaded and left no case, and one in `beforeAll`
  threw and every case behind it was reported failed. Under both a call in `beforeEach` or in a
  test's callback gives a failed case. The same Jest in its ES-module mode opens the mark: there a
  call at the top and one in a `describe` callback ran as written. The table does not know that mode
  (it would have to be read from the command and the package) and reads such a file as a CommonJS
  one, so a leaf whose files of that mode all lost their cases for another cause is told its calls
  and asked again, and a file that kept its cases is told rightly. Not run: an older Jest, in which
  a CommonJS test file is not the entry to itself (there the mark would open too), a test file that
  a transform compiles, and hooks and tables in the ES-module mode. The validity record's note for a
  host (`limitations`) says that under Jest the bodies of `describe` blocks run as written: the runs
  with Jest 30.5.2 showed that for its ES-module mode and the opposite for a CommonJS test file.
- **Cases that expect an error.** A knocked-out function throws a plain `Error`, so a case that
  expects only that something is thrown (`toThrow()` without an argument or with `Error` itself)
  passes with the leaf knocked out. Where a file is refused because no case of it failed with the leaf
  knocked out (`no_behavioral_knockout_failure`), its designer is told which of its cases only expect
  some error, and to assert the error's class, the code of a system error, words of a message the
  project itself words, or a
  returned value. A case that expects an error by its words does fail with the leaf knocked out, an
  inline snapshot of the message among them (`toThrowErrorMatchingInlineSnapshot` with its value):
  it counts as a case that expects an error and not as one that expects a returned value. Where
  every case of a leaf's accepted files that the knockout made fail is of that kind, the leaf is
  asked once more for a case that returns a value: a note, never a refusal.
- **After a trial.** The notes after a trial or a knockout are the same for both runners and name
  none, but for one: where a repeated run of a file on the original did not end as the first one, the
  note names the fake timers of the design's runner. Which calls of a file the notes on a knockout
  name differs by runner (above); their words do not.
- **A later round.** A refused file of the design's own form (`<name>.test.ts`, `<name>.test.js`) is
  an earlier file of its leaf: a later session of the leaf starts from it (`earlier_files`), and a leaf
  that has its valid tests is asked to correct such a file where a round is left, as a leaf of a
  Python project is. Before, only a file named as a pytest file counted, so no session of a Node
  design ever had such files.
- **The project's own checks.** After the steps the harness takes with a file, every designer reads
  what a job does once the files are accepted (`test_designer.prompt`, so a designer of pytest files
  reads it too): after the review a job that keeps the original in a worktree of its own runs the
  checks it keeps of the project once more, with the designed files committed, and a check that
  passed without them and fails with them in every run takes designed files out again, since a type
  check, a lint, a build or a run of the whole suite reads files it was not told of. Out go,
  together, at least the designed files of every leaf whose file that check's output names, and those
  of every leaf where its output names no designed file or files of every leaf, or where a check
  still fails afterwards. ("At least" stands for one case more in which every leaf's files go, a
  design that also committed performance files: a session that is not asked for such files reads no
  word of them.) No round follows in which such a file could be corrected, and its leaf then stands
  without a designed test; so a file has to be one those checks accept, which no run of the file
  alone shows. A designer of vitest files reads one sentence more (`test_designer.vitest`): vitest
  takes the types out of a file before it runs it, so a file that passes there can still fail a type
  check the job keeps of the project, where that check reads the directory the file stands in, and
  its types have to be ones such a check accepts under the project's own settings. (A leaf whose
  files stand beside the project's own tests or source stands where such checks read.) No reviewer
  reads any of this: a reviewer cannot run the project's checks, no file is vetoed for it, and the
  grounds of a veto are what they were. The judge is the capture that follows a design
  ([the job's tools](job-tools.md), `capture_baseline`; `breaks_retained_check`). Only a job that
  keeps its original in a worktree of its own has it, which is a controller job (the same place
  says what a fixed job's capture does and how a later design call designs for a leaf whose files
  went). The designers of a job of the fixed strategy and of a design made outside a job read the
  sentences all the same, whose condition they cannot check. (Before, no designer was told: the files
  went after they had been accepted.)

## What a trial and a baseline say

A trial's import of each capability's modules and its count of checks without a runtime audit are
Python's. For a selection without Python source the summary counts only the checks that start a Python
interpreter and says so (`without_python`). A baseline of a selection whose source is all Node's that
finds skipped cases says that a case skipped without a reason is usually the project's own `it.skip` or
`it.todo`. A baseline whose checks only failed for a module that is not there, and one of any other
selection, says of the test environment what it always said.

**Knockouts.** The baseline knocks a leaf of TypeScript or JavaScript source out in the modules it alone
owns, against every check: every function of them throws, unless a module of the project that is being
loaded is on the call's stack. In a selection without Python source that is every leaf; in one with
Python source, the leaves that are Node's by their own source, and the record's `validity.limitations`
say both. For a graph-contract manifest the exports the contract assigns to the leaf in a file it shares
are replaced too. Where the plan is bound to a structure index and a store holds it, the functions of a
file that the index holds as the tree has it are the index's, and every other file is read by nanolize's
own reader; a pair that survived or was killed says which (`functions_from`: `structure_index`,
`reader`, `structure_index_and_reader`), and `partly_knocked_out` where it survived and code of the leaf
that could run was not replaced (its `unreplaced`).
