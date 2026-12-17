# A build shell for C and C++: `build_shells.cpp` of the manifest

Reference for [nanolize-run](../SKILL.md): what a host writes so that a job can design
tests, scenarios and benchmarks for capabilities written in C or C++, the two forms of
it with examples, what the job does with it, and how to try it before Submit.

## When one is needed

A designed file of a C or C++ capability is a C++ file that includes the project's
public headers. It cannot be handed to an interpreter: the job compiles it against the
tree it is to run in, the original and every candidate, with a runner of its own, and
runs the program that gives. How a C or C++ project is built is not read from the
tree: which library a test links, and where the project's build file lies, is the host's
knowledge. So the manifest says it, once for the language:

    "build_shells": {"cpp": {"kind": "cmake", "targets": ["llama"]}}

Write one whenever a selected capability is C or C++ source. Without it the job designs
nothing of their own language for those capabilities (where the job has a pytest command
it asks them for pytest files, as before a job designed for these languages, and else
they are verified by the project's own checks alone), no
knockout shows which check watches which capability, and with performance acceptance on
their claims end `no_build_shell`. A Rust crate and a Go module need no word here where
`Cargo.toml` or `go.mod` stands at the project's top: the job reads the shell from that
(the section on Rust and Go below says when one is written all the same).

The shell is not a check and names no command. It is the same for the original and for
every candidate, so it may name only what a candidate will still have: write it for the
edition the selection gives, and try it on the original and on a copy that holds what a
candidate will hold (below). A shell that names a target, an option or a directory
of a part that is not there fails on the candidate, and every designed check of the
language fails there with it.

## A project that builds with CMake: `"kind": "cmake"`

The whole shell of llama.cpp, for an edition that holds the library, and the shell of a
project that keeps its CMake files in a directory of their own (lz4):

    "build_shells": {"cpp": {
      "kind": "cmake",
      "targets": ["llama"]}}

    "build_shells": {"cpp": {
      "kind": "cmake",
      "subdirectory": "build/cmake",
      "targets": ["lz4_static"]}}

| field | what it is |
|---|---|
| `targets` | The library targets a designed file links: the first word of the project's `add_library(...)` (`llama`), not a file's name and not an executable. One at least. What a target links publicly (`ggml`) comes with it. |
| `subdirectory` | The directory that holds the `CMakeLists.txt` that a build of the whole project starts from, from the top of the tree (`"."` unless named). |
| `options` | Cache options of the project, each a word, a number, `true` or `false` (`{"LLAMA_BUILD_COMMON": "ON"}`). Needed where the project, added as a part of another build, would still build or look for something the edition or the machine does not have. A path among them is one inside the tree. |
| `configure` | Further cache entries for the configuration, each as `-DNAME=value` (`["-DCMAKE_BUILD_TYPE=Release"]` unless named). Name a build type that optimises: a slowdown shows nothing against a build without optimisation. |
| `generator` | `Ninja` or `Unix Makefiles`; unless named, Ninja where `ninja` is on the PATH, else Unix Makefiles. |

The job writes a small CMake project of its own below the tree's `.nanolize-compiled`
directory. It adds the tree with `add_subdirectory`, sets the options, and links each
program, the designed files of one check with the runner, to the targets. Only the
program's own target is built: the project's tools, examples and tests are not built
unless a target needs them. What a host has to know to write the shell:

- **The target.** Read the `add_library` whose sources are the selected capabilities'
  files (`grep -rn "add_library" CMakeLists.txt src/CMakeLists.txt`). A name the project
  does not define ends the configuration with that word.
- **The options, and often none.** Many projects see that they are a part of another
  build and leave their tools, tests and examples out by themselves (llama.cpp does;
  lz4 switches to building the library alone). Name an option only for what the
  configuration still reaches: a directory of a part that is left out, a package that
  is looked for, a download.
- **What the edition must still hold to configure.** First the build files themselves: the
  `CMakeLists.txt` the shell starts from, the one of every directory it adds, and the
  `.cmake` files they include. No capability owns them and no author is asked for them, so
  no candidate holds one unless the manifest carries it (`carry`) or it lies in a
  directory that is never read (the next point). Then every directory the build files add
  without a condition has to be in the candidate, also where no capability of the
  selection owns it: for llama.cpp `cmake/` beside `include/`, `ggml/` and `src/`. Keep
  such a directory as the original's (carry its files); a candidate without it fails with
  the place of the `add_subdirectory` that asks for it.
- **A directory named `build`, `dist`, `env`, `target` or `vendor` is never read.** No
  capability can own a file there and the manifest cannot carry one; the original's
  files there are in every candidate by themselves, unchanged. That is why llama.cpp's
  `vendor/` needs no word, and why lz4's `build/cmake/CMakeLists.txt` is in a candidate
  while the template beside its sources is not.
- **And every file the build files read.** A template that `configure_file` fills in, a
  version file, a list of sources: a file that no capability owns is in the original and
  in no candidate unless the manifest carries it. lz4's build file fills in
  `lib/liblz4.pc.in` whatever is built, so its manifest has `"carry": ["lib/liblz4.pc.in"]`.
  Without that every candidate would fail at `build/cmake/CMakeLists.txt:450` with
  `File lib/liblz4.pc.in does not exist`, the original's own code too. A job says so
  before it asks any designer: it builds a first file against the original and once
  more in a tree that holds what a candidate holds, and a build that fails only there
  ends the design of that language with `shell_fails_in_edition`, the place and the
  file to carry. The trial before Submit lists every such file in one answer (the
  last section).
- **A capability outside the main library** needs its target named too, and the option
  that builds it: a capability in llama.cpp's `common/` is
  `"targets": ["llama", "llama-common"], "options": {"LLAMA_BUILD_COMMON": "ON"}`.
- **Code for the processor at hand.** A project that builds for the processor of the
  machine it is built on (`-march=native`; llama.cpp's `GGML_NATIVE`, on by default)
  gives programs that run on that kind of machine alone. Switch the option off where
  the checks run on machines of several kinds.
- **The project configures as a subdirectory.** One that reads `CMAKE_SOURCE_DIR` as its
  own directory may not; `PROJECT_SOURCE_DIR` and `CMAKE_CURRENT_SOURCE_DIR` are fine.
- **A designed file includes the targets' public headers alone**: the include directories
  the targets declare as public are the ones it gets. Its C++ standard is C++17, or what
  the targets declare as their public standard where that is later.

Two things a project does to its own build are undone for the job's, and need no word:
a compiler cache in front of the compilers (`ccache`), which would answer without
compiling a file again that the job wants compiled otherwise, and sources that are
compiled several at a time (a unity build), which leaves no file to compile alone.
What stands in front of the compilers is the verifier's to set: a shell that names a
compiler launcher (`CMAKE_C_COMPILER_LAUNCHER` among its options) is refused.

## A project without CMake: `"kind": "sources"`

The shell of lz4 from its make file:

    "build_shells": {"cpp": {
      "kind": "sources",
      "sources": ["lib/*.c"],
      "include": ["lib"],
      "flags": ["-O3", "-DXXH_NAMESPACE=LZ4_"]}}

| field | what it is |
|---|---|
| `sources` | Patterns, from the top of the tree, of the source files that make the library (`*` within a directory, `**` across directories). Every C and C++ source file they name is compiled; a file with a `main` must not be among them. One pattern at least. |
| `include` | Directories given to the compiler with `-I`, for the project's files and for the designed files. Always name the directory of the public headers: where the machine has an installed version of the same library, a designed file would else read that version's header and be linked with the tree's code. |
| `flags` | Compiler options for the project's files (`["-O2"]` unless named): the optimisation level and the definitions the project's own build sets. The designed files get them too, without `-Werror`. A path among them (`-Ilib/include`) is one inside the tree; a compiler plugin, a wrapper and an output (`-fplugin`, `-B`, `-o`) are refused. |
| `std`, `cxx_std` | The standards of the C files (the compiler's own unless named) and of the C++ files and designed files (`c++17` unless named), as `-std=` takes them. |
| `link` | Options for the link (`["-lm", "-pthread"]`). |

The job compiles each file the patterns name with one compiler call, and the designed
files and the runner, and links them into one program. Take the list of files, the
definitions and the include directories from the project's own build file (what a
`Makefile` lists for its library), so that the library the designed files meet is the
one the project builds. A pattern that names files of a part the selection leaves out
names nothing on the candidate, which is no error there; a pattern that names no source
file of the original at all is a mistake of the shell.

## What the job does with it

- **It builds in the tree's `.nanolize-compiled` directory**, which is the verifier's: no
  file of a candidate, never counted, never committed. A tree is compiled once for its
  tests, scenarios and benchmarks, and a file is compiled again only when it, a file it
  includes or its command changed.
- **A designed file only registers** what the runner is to run, with the macros of the
  verifier's header `nanolize.h`; it defines no `main`, starts no process and opens no
  connection (a file that does is refused before any build). A C project's designed files
  are C++ files too; its headers go inside `extern "C" { }` where they do not say so
  themselves.
- **The verifier's header is the verifier's.** No file of a project is named `nanolize.h`,
  and no header of it defines one of that header's macros, or a word they are made of,
  again: a designed file whose checks would then check nothing is not compiled, and the
  candidate fails with the designed file's place. Nor may a build file of the tree change
  what the verifier's project builds (a command of CMake's defined again): the program is
  held against CMake's own record and refused.
- **The program is the project's code and the verifier's runner in one, and its link is
  the verifier's.** After the link the job reads what the program and the project's shared
  libraries define (`nm`): none may define a function that the runner calls from the C or
  C++ library (`write`, `_exit`, `clock_gettime`, `operator new` and `free`, `memcpy`,
  `strlen`, `open`, `read`, and the like). A project that replaces the allocator or brings
  its own string functions under the standard names, one that links the C or C++ runtime
  into the program (`-static`, `-static-libstdc++`), and one whose link strips the program
  are failed builds that name the functions: switch that off for the job's build with an
  option of the shell where the project has one. A link option that renames a symbol, puts
  another in its place or starts the program elsewhere is refused in a `sources` shell's
  `flags` and `link`, and where a target of the project hands one on to what links it:
  `--wrap`, `--defsym`, several definitions allowed, another entry, a linker script, no
  start files or no standard libraries, another dynamic linker, and `-u` of a name of the
  runner's.
- **A file that a designed file reads has to be in every tree**: a small model, a table,
  a sample. Name it by its path from the tree's top, and keep it as the original's (carry
  it): a candidate without it fails the cases that read it for a reason that is not its
  own.
- **A knockout changes no source.** To learn which test watches which capability, the
  job compiles the capability's own source files with a hook at the start of every
  function they define; a case that enters one while it runs is ended. What the library
  runs while the program is loaded runs as written. A capability that others are built on
  ends their tests too when it is knocked out: that is what its knockout shows, and no
  fault of those tests.
- **A slowdown changes no source either.** To learn whether a benchmark measures a
  capability, the job compiles the capability's own source files without optimisation;
  the benchmark has to get slower. A benchmark of a thin capability on large data spends
  its time in the capability below it and is not moved: such a benchmark is no evidence
  for the thin one.
- **Both are as fine as a source file.** A header is compiled into the files that include
  it, so a capability whose code is all in headers (templates, inline functions) has
  nothing to knock out or to slow, and the job says so instead of designing for it. A
  capability that shares a source file with another is not told apart from it, and a
  file that includes another source file as text (lz4hc.c includes lz4.c) holds its own
  copy of that code.
- **Both reach the files the shell builds, and no other.** Under a `sources` shell those
  are the files its patterns name. Under a `cmake` shell they are the files the configured
  build compiles as C or C++ into the designed programs: the sources of the shell's
  `targets` and of what those link. A file of a program beside the library (a tool, an
  example), of a back end that the options leave switched off, or of a target the shell
  does not name is not among them, nor is a CUDA source under any shell (another compiler
  compiles it), and a capability that owns only such files gets no
  designer of its language (`knockout_units_missing`, with the files): name the target
  that holds them among `targets`, or set the option that builds them. What a CMake build
  compiles is read from its own record, so it is known once the tree was built: the trial
  before Submit and the job's design step each ask again after their first build.
- **The machine of the checks needs the tools**: a C and a C++ compiler that knows C++17,
  `nm` (it comes with the compilers' binutils), and for a `cmake` shell `cmake` 3.14 or
  later and `ninja` or `make`. Where one is missing nothing is built, and the job names
  the missing program instead of a failed test.
- **The environment of the project's own checks is the build's.** The compilers and the
  build tool are looked for on the `PATH` of those checks' `env`, and run with it (`CC`,
  `CXX`, `CMAKE_PREFIX_PATH`); the built program runs with it too, so a library it loads
  from outside the tree is found through an `LD_LIBRARY_PATH` there.
- **A build has its own time**, outside the time limit of the check that runs the
  program: 1800 seconds. The first build of a tree is the project's own (llama.cpp's
  library takes about half a minute on sixteen processors); every later check of the tree compiles
  its own file and links.
- **What a preparation makes is no file to carry.** A header that a configuration step
  generates, a table a script builds: no commit holds it, every candidate makes it by the
  same preparation recipe, and the trees the job builds in are lent what the original's
  preparation left. The build shell may need it; the manifest's `carry` does not name it.

## Rust and Go: an entry only where the tree does not say it

Where `Cargo.toml` or `go.mod` stands at the project's top the job reads the shell from
it, and the manifest names none. Write one where that does not fit:

- `build_shells.rust` is `{"crate": "<the package's name in its Cargo.toml>", "path":
  "<the crate's directory>", "features": ["<a feature>"], "default-features": false}`.
  `path` is `"."` unless named. `features` are built beside the crate's default features;
  `"default-features": false` builds without those, and the field is left out otherwise.
  Write the entry where the crate lies below the top, where the top `Cargo.toml` is a
  workspace without a package of its own (name the member), where the designed files need
  a feature that is no default one, and where a leaf of Rust source also owns a Python
  script (the last point). The crate must have a library that a Rust program can be built
  against (`src/lib.rs` or its `[lib]` path, of the kind `lib` or `rlib`): an entry for a
  crate that is a program alone, a procedural macro, a `cdylib` or a `staticlib` is
  refused, and nothing of their own language is designed for its leaves.
- `build_shells.go` is `{"module": "<the module path of its go.mod>", "path": "<the
  module's directory>"}`; `path` is `"."` unless named. Write it where `go.mod` lies below
  the top, and where a leaf of Go source also owns a Python script.
- A leaf that owns a Python script beside its Rust or Go source is a Python leaf, as it
  always was, until the manifest names the shell here: the shell that is read from
  `Cargo.toml` or `go.mod` does not count for that. Naming the shell, and not a pytest
  `test_template`, is what has a job design files of Rust or Go for such a leaf and
  knock that code out under them, where Python is less than a tenth of the leaf's own
  source (with a tenth or more it stays a Python leaf, whatever the manifest names).

A field the toolkit does not know is refused with the manifest (`build_shells.rust: ...`).

## Try it before Submit

In the project's directory, with any designed file at hand, or a first one of three
lines (`tests/try_shell.cpp`):

```cpp
#include "nanolize.h"
#include "llama.h"
NANOLIZE_TEST(the_library_links) { NANOLIZE_CHECK(llama_max_devices() > 0); }
```

    python -m nanolize.compiled run --language cpp --kind test \
        --shell '{"kind": "cmake", "targets": ["llama"]}' \
        --report /tmp/try-shell.xml -- tests/try_shell.cpp

It ends with 0 when the file was built and its cases passed, 1 when a case failed, 2 when
the build failed (each place the compiler or CMake named is a line on standard error:
`file:line: word`) and 3 when a tool is missing. It builds below `.nanolize-compiled` in
the working directory; remove that directory and the trial file afterwards, since a job
exports the commit and neither is part of it.

That shows the shell on the original. A candidate holds less: the files of the selected
capabilities, what the manifest carries, the project's dependency files as its author
writes them, and the directories that stay by themselves; no other file of the original.
The trial before Submit builds the same kind of file in such a tree for you, adds each
file of the original that the build named and the tree lacked, and builds again until
the file builds: its record lists every one of them (`designed_tests.compiled`:
`edition.carry`). Put that list under the manifest's `carry` in one step and try again.

For llama.cpp the first build takes about half a minute on sixteen processors and a second
run of the command a fraction of a second; lz4 builds in three seconds.
