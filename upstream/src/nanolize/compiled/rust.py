# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Rust toolkit of nanolize.compiled: designed Rust files built against a tree's crate, slowed and knocked out.

What a designed file is (the interface a designer is taught; the verifier's runner, assets/rust/runner.rs, is
built with the files into one program, and each file is a module of that program, so it reaches the project
through the crate's public names alone):

- a benchmark file ``bench_<stem>.rs`` defines ``pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)>``.
  Each entry is one workload; the report's case is ``"bench_" + name``. What ``benches()`` builds before the
  closures is outside the timed part.
- a test file ``test_<stem>.rs`` defines ``pub fn tests() -> Vec<(&'static str, fn())>``. A case fails by
  panicking (``assert!``, ``assert_eq!``); the report's case is the file and ``"test_" + name``.
- a scenario file ``scenario_<stem>.rs`` defines ``pub fn scenarios() -> Vec<(&'static str, fn() -> String)>``.
  A case only gives inputs and returns a text; the report's case is ``"scenario_" + name``.

A case is written ``("name", ...)`` directly in the list the function returns (``vec![...]``), its name a
string literal, and the ``//`` comment lines directly above it are its sentence: ``cases`` reads both from the
file's text, and ``check_file`` says why a file is refused before anything is built. The program is built with
the names the text shows, and its runner holds the list it gets against them: a case the text does not show,
or one of the text that the list lacks, makes the file's list no list of cases (``unlisted_case``,
``missing_case``, told as an invalid name is). A name is an identifier
(ASCII letters, digits, underscores), once in its file (a test) or in the program (a benchmark, a scenario).
A list that breaks this at run time is no list of cases: a benchmark or scenario report then says that
nothing was loaded (``loaded`` false, ``error`` with the type ``invalid_case_name`` or
``duplicate_case_name``), a test report has one case ``tests()`` of that file that is an error, a line on
standard error says which name, and the program ends with 1.

The build shell (``check_shell``): ``{"crate": <package name>, "path": <the crate's directory in the tree, "."
by default>, "features": [...], "default-features": <false to build the crate without its default features>}``. ``build`` writes a small Cargo package (``shell/Cargo.toml``,
``shell/src/main.rs``) that has the tree's crate and the runner's crate as path dependencies, and an empty
``[workspace]`` table, so that a shell inside a tree that is a workspace is no member of it. The tree's own
profiles are not read (cargo reads the profiles of the package it builds): the program is built with
``opt-level = 3``. Where the tree has a Cargo.lock, the shell starts from a copy of it, so that the versions
the tree was locked to are the ones the program is built with.

One build directory (``out``) serves a tree: ``out/target`` is cargo's target directory for every build
there (``out/target-knocked`` for the slowed and the knocked ones), so the tree's crate and the runner are compiled once,
and ``out/runner`` is the runner's crate. What one call of ``build`` makes stands in a directory of its own,
``out/b/<digest of the kind, the files, the shell and what is changed>``: the shell and ``program``, a copy of
what cargo built. A second call with the same arguments builds there again; a call with others leaves it
alone. The builds of one ``out`` are made one after another: they share the target directories and the one
knocked copy of the tree.

Nothing is written into the tree: no Cargo.lock, no target directory; where ``out`` is inside the tree
(``.nanolize-compiled/rust-<kind>``) it is all there is.

The tree does not configure the verifier's build. Cargo is started in a directory that is not below the tree,
so the tree's own cargo configuration (``.cargo/config.toml``) is not read: a tree cannot name another crate in
the runner's place (``paths``), a program in the compiler's or the linker's (``build.rustc-wrapper``,
``build.rustc``, ``target.*.linker``, ``target.*.runner``), flags, an environment, or a profile. What a build
needs of that file is handed to cargo by the toolkit (CARRIED): where the tree's dependencies come from
(``[source.*]``, with a directory made absolute: a vendored registry), the index of a registry it names
(``[registries.*] index``) and ``[net] offline``, ``git-fetch-with-cli``, ``retry``. A toolchain file of the
tree (``rust-toolchain.toml``, ``rust-toolchain``) gives its channel alone, as ``RUSTUP_TOOLCHAIN`` where the
environment names none; a toolchain by a path of the tree is not taken. What stays is what a build of the
tree's own code is: its build script and its procedural macros run inside the verifier's build. So the
verifier's own sources (the shell, the runner) cannot be written while cargo runs, and are held against what
was written when it has ended: a build during which one changed has failed, at the place ``the build shell``.
(A build script can still put a file back before the build ends, or write what was compiled in the target
directory: that takes a tree written against this toolkit, and reading a candidate's build files for a reach
to the verifier's names is the job's.)

A build belongs to the tree's content, not to its files' times. Cargo itself takes a file for changed only
where its time is later than its last build's; a tree restored from a copy that keeps times has new bytes
under old times. So what the compiler read of the tree at the last build of a target directory is kept by
its digests (``<target directory>.inputs.json``, from the compiler's own lists of what it read), and where a
file's bytes are others now, the crate it is of is built again whatever the times say.

``--offline`` is passed where nothing has to be fetched: the shell's crate and every crate it reaches through
``path`` dependencies (the ``dependencies`` and ``build-dependencies`` tables of their Cargo.toml, also below
``[target.*]``; an entry with ``workspace = true`` is read from the workspace's table) name no dependency
without a ``path``, which is one from a registry or from git. An optional one counts only where a list of
features names it. ``dev-dependencies`` are not read: cargo does not resolve them for a dependency. A manifest
that cannot be read counts as one that needs the network. The rule reads manifests alone, never the network.
Where something would have to be fetched, ``--offline`` is still passed if the environment says that there is
no network (``CARGO_NET_OFFLINE`` true: cargo then builds from what ``CARGO_HOME`` holds, or says what is
missing); otherwise cargo is left to try.

A slowdown (``build(slow=[files], factor=1.0)``) is by file, as a knockout is. Where the body of every function
of a slowed file starts, a value is put whose end tells the runner that the function is left: by a return, by
``?`` and by an unwind alike. The runner takes the time of the outermost call into the slowed files and spends
``factor`` times that again, by working, before the call returns; a call below the outermost one is part of
it and does nothing else (one mark for the whole process: what another thread calls meanwhile counts as below
too). The time is the seconds that passed, and where more than a millisecond passed the processor time the
process used meanwhile, never more than those seconds: a function that only waits is not slowed. What marking
itself takes on an outermost call beyond what the call's own two readings of the clock see is measured once
when the program starts and counted with the call's time, so that also a function of nanoseconds takes
``1 + factor`` times what it takes marked. A spending of a twentieth of a millisecond or more goes on until
the process has used that much processor time (a machine that keeps the process from running meanwhile takes
nothing off it); a shorter one ends with the steady clock, and the reading of the clock that its loop goes on
beyond its end is taken off the next one, so that many short calls together spend what they owe. With
``factor`` 0 everything is marked and measured and nothing is spent: the control, which differs from a slowed
program by the factor alone. Generic and ``#[inline]`` functions are slowed like any other: the statement is in
their body wherever they are compiled.
The files are rewritten in the kept copy, never in the tree, and the factor is the program's: the shell hands
it to the runner when the program starts, as text that the runner reads then. No compiler sees the factor as a
number: the marked functions and the runner are the same code for every factor, and a build that differs from
the last in the factor alone compiles the shell and nothing else. ``units`` says which of a leaf's files have
a function to slow.

``build(unoptimised=[crates])`` is the other, coarser tool: a crate named there is built without optimisation
(``[profile.release.package.<crate>] opt-level = 0`` in the shell), and no source is changed. It reaches only
what is compiled in that crate: not its generic and inline functions, which are compiled where they are called.

A knockout (``knock`` rewrites an export in place; ``build(knock=...)`` leaves the tree as it is and keeps
one knocked copy of it below ``out``, brought up to date in place for each call) puts one statement where the body
of every function of a file starts: the call of a function of the runner's that, while a case runs, writes
``nanolize: knocked out`` to standard error and ends the process with status 86 (it panics nothing: a project
that catches panics would keep such a case alive). The bodies are found without a parser, by the tokenizer below; a caller that has
the structure index's places of the file's functions gives them. ``const fn`` is left (it may run at compile
time), and so is whatever the tokenizer cannot place; ``left`` names both. A function written inside a macro
(an invocation, or what a ``macro_rules!`` rule becomes) is knocked out too; where a macro refuses the
statement, ``build`` leaves the functions inside macros and builds once more. A knocked build caps the lints
(``--cap-lints allow``): a crate that forbids ``unsafe`` or denies warnings would refuse the statement.

Every program is started through ``execute`` (``build``'s parameter): cargo is the only one. Nothing here
calls a compiler or a built program otherwise.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import tomllib
from bisect import bisect_left, bisect_right
from pathlib import Path, PurePosixPath

from . import common

NAME = "rust"
PROGRAMS = ("cargo", "rustc", "cc")  # cc: rustc links with it
# kind: (the function a designed file defines, what it returns, the runner's name for one case of it)
KINDS = {
    "benchmark": ("benches", "Vec<(&'static str, Box<dyn FnMut()>)>", "Bench"),
    "test": ("tests", "Vec<(&'static str, fn())>", "Test"),
    "scenario": ("scenarios", "Vec<(&'static str, fn() -> String)>", "Scenario"),
}
SHELL = "nanolize_shell"  # a shell's package is this and the digest of its build
RUNNER = "nanolize_runner"  # the runner's crate
SWITCH = "nanolize_knocked"  # the runner's function a knocked-out function calls first
OWN = ("nanolize_knocked", "nanolize_slow", "nanolize_runner")  # what only the verifier's statements and shell name
KNOCKED = 86  # the status a case's process ends with when it enters knocked-out code (every toolkit's)
# What is put where a function's body starts: the call of a function of the runner's that, while a case runs, says
# so on standard error and ends the process. No panic: nothing the project does with one keeps the case alive.
GUARD = ' { extern "C" { fn nanolize_knocked(); } unsafe { nanolize_knocked() } }'
# From the 2024 edition on a block of foreign declarations is written `unsafe extern`; before it, older compilers
# do not read that.
GUARD_2024 = GUARD.replace('{ extern "C"', '{ unsafe extern "C"')
# What is put there for a slowdown: a value that lives as long as the body runs. Making it tells the runner that the
# function is entered, and its end (a return, `?`, an unwind) that it is left. It needs nothing of the crate it is in.
SLOW = (' let _nanolize_slow = { extern "C" { fn nanolize_slow_enter() -> u8; fn nanolize_slow_leave(outer: u8); } '
        'struct NanolizeSlow(u8); impl Drop for NanolizeSlow { fn drop(&mut self) { unsafe { nanolize_slow_leave(self.0) } } } '
        'NanolizeSlow(unsafe { nanolize_slow_enter() }) };')
SLOW_2024 = SLOW.replace('{ extern "C"', '{ unsafe extern "C"')
MAX_PLACES = common.MAX_PLACES  # compiler errors a build's result names
MAX_WORD = common.MAX_WORD      # characters of one error's message
LOG_TAIL = common.TAIL          # characters kept of a build's output
MAX_NAMES = 20       # function names one entry of ``left`` lists
# What a build takes of the tree's own cargo configuration: {table: the keys of each of its entries (None: the
# table's own keys follow)}. Where dependencies come from, and nothing that names a program, a flag or a path
# that cargo would build or start.
CARRIED = {"source": ("replace-with", "directory", "registry", "local-registry", "git", "branch", "tag", "rev"),
           "registries": ("index",)}
CARRIED_NET = ("offline", "git-fetch-with-cli", "retry")
# What a file of a tree reaches for when it names the verifier's own (reach): the runner's crate, the switch
# of the knockout, the marks and the counts of the slowdown, the program's own names, the build directory; a
# symbol of the verifier's or of the system's that the runner calls, defined by the tree for the whole
# program; in a build file the verifier's crates and build directory.
_OWN_SYMBOLS = (r"nanolize_\w+|clock_gettime|_exit|write|kill|close|fcntl|socketpair|getppid|prctl|mmap|getrlimit|"
                r"setrlimit")
_REACH = (
    ("the verifier's crate nanolize_runner", re.compile(r"\bnanolize_runner\b")),
    ("the knockout's switch nanolize_knocked", re.compile(r"\bnanolize_knocked\b")),
    ("the slowdown's marks nanolize_slow_enter and nanolize_slow_leave",
     re.compile(r"\bnanolize_slow_(?:enter|leave)\b|\bNanolizeSlow\b|\b_nanolize_slow\b")),
    ("the slowdown's counts NANOLIZE_SLOW_COUNTS", re.compile(r"NANOLIZE_SLOW_COUNTS")),
    ("the names of the verifier's program (nanolize_shell, designed_N)", re.compile(r"\bnanolize_shell\w*|\bdesigned_\d+\b")),
    ("the build directory .nanolize-compiled", re.compile(r"\.nanolize-compiled")),
    ("a symbol the runner calls, defined for the whole program", re.compile(
        r"#\s*\[\s*(?:unsafe\s*\(\s*)?no_mangle\b[^\]]*\]\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\s*\([^)]*\))?\s+)?(?:unsafe\s+)?"
        r"(?:extern\s+\"[^\"]*\"\s+)?(?:fn|static(?:\s+mut)?)\s+(?:%s)\b"
        r"|\b(?:export_name|link_name)\s*=\s*\"(?:%s)\"" % (_OWN_SYMBOLS, _OWN_SYMBOLS))),
)
_REACH_BUILD = (
    ("a crate nanolize_runner or nanolize_shell", re.compile(r"\bnanolize_runner\b|\bnanolize_shell\w*")),
    ("the build directory .nanolize-compiled", re.compile(r"\.nanolize-compiled")),
)
_LISTS = tuple(above + below for above in ("release/", "*/release/")
               for below in ("deps/*.d", "build/*/*.d", "build/*/*/*.d", "build/*/*/out/*.d"))
BUILD_SHELL = "the build shell"  # the place of a build whose verifier's own files were changed while it ran
_CHANNEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")  # a toolchain's name
_CRATE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FEATURE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_+.-]{0,63}(?:/[A-Za-z0-9_][A-Za-z0-9_+.-]{0,63})?")
_ERROR = re.compile(r"^[ \t]*(?P<file>[^\s:][^:\n]*):(?P<line>\d{1,7}):\d{1,7}: error(?:\[E\d+\])?: (?P<word>.*)$", re.M)
# What cargo says of a slowed crate that is no crate of the build.
_UNMATCHED = re.compile(r"profile package spec `([^`\n]+)` in profile `release` did not match any packages")
# An absolute path in a compiler's word: all of it but its last part is the machine's.
_ABSOLUTE = re.compile(r"(?<![\w.<>-])/(?:[^\s/:'\"`<>|,;()\[\]{}]+/)+(?=[^\s/:'\"`<>|,;()\[\]{}])")
_QUALIFIERS = frozenset({"const", "async", "unsafe", "extern", "default", "safe", "gen"})
# Why a function is left as it is.
CONST = "const fn: it may run at compile time"
IN_PATTERN = "inside the pattern of a macro_rules! rule: its text is matched, not compiled"
UNFOLLOWED = "a signature the tokenizer cannot follow"
NAKED = "a naked function: its body is assembly alone"
HANDLER = "a panic handler: it is no code of a case"
NOT_INDEXED = "not a function the structure index names"
NO_FUNCTION = "a place that is not at a function the tokenizer finds"
IN_MACRO = "inside a macro, where the statement did not compile"
CLOSURE = "a closure that is the value of a static or a constant: no function with a name holds it"
LINKED = ("a file of a crate that a build script or a procedural macro of the tree is built with: the statement's "
          "function is not there when that is linked")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,149}")  # a case's name, as the runner holds it
_PREFIX = {"benchmark": "bench_", "scenario": "scenario_", "test": "test_"}  # of a case's name in a report
_SPAWNS = frozenset({"fork", "vfork", "system", "popen", "posix_spawn", "posix_spawnp", "daemon"})
# What opens a connection or asks the network for a name; the address types of `std::net` open nothing.
_SOCKETS = frozenset({"TcpStream", "TcpListener", "UdpSocket", "UnixStream", "UnixListener", "UnixDatagram", "ToSocketAddrs"})
_SOCKET_CALLS = frozenset({"socket", "socketpair", "connect", "bind", "listen", "accept"})
_FOREIGN = frozenset({"no_mangle", "export_name", "link_name", "link_section", "link"})  # attributes of foreign items


def available(env=None):
    """Which of the programs a build needs are on PATH (``env``'s, by default this process's)."""
    path = (os.environ if env is None else env).get("PATH", "")
    found = {name: shutil.which(name, path=path) for name in PROGRAMS}
    missing = [name for name in PROGRAMS if not found[name]]
    return {"ok": not missing, "programs": {name: place for name, place in found.items() if place}, "missing": missing}


def default_shell(tree):
    """The shell of a tree whose manifest names none: the package of ``<tree>/Cargo.toml``, or None where there
    is none (no manifest, or a workspace's root without a package: then the manifest has to name the member)
    or where the package has no library a program can be built against (``_unlinkable``)."""
    name = _package(_manifest(tree))
    return {"crate": name, "path": ".", "features": []} if name and _CRATE.fullmatch(name) and not _unlinkable(tree) else None


def _unlinkable(directory):
    """Why the crate in ``directory`` has no library that a designed file's program can be built against, in
    a few words; None where it has one. A designed file reaches the project through the crate's library: a
    crate that is a program alone, a procedural macro, or a library of a kind only other languages link
    (``cdylib``, ``staticlib``) has none."""
    manifest = _manifest(directory) or {}
    library = manifest.get("lib") if isinstance(manifest.get("lib"), dict) else {}
    if library.get("proc-macro") is True or library.get("proc_macro") is True:
        return "it is a procedural macro"
    kinds = library.get("crate-type", library.get("crate_type"))
    if isinstance(kinds, list) and not {"lib", "rlib"} & set(kinds):
        return "its library is of the kind " + ", ".join(map(str, kinds)) + ", which no Rust program is built against"
    source = library.get("path") if isinstance(library.get("path"), str) else "src/lib.rs"
    if not (Path(directory) / source).is_file():
        return "it has no library (no %s)" % source
    return None


def check_shell(spec):
    """``spec`` normalized ({"crate", "path", "features"}, and "default-features": false where the crate's
    default features are not wanted); ValueError says what is wrong with it."""
    if not isinstance(spec, dict):
        raise ValueError("the rust build shell must be an object with crate, path and features")
    unknown = sorted(set(spec) - {"crate", "path", "features", "default-features"})
    if unknown:
        raise ValueError("the rust build shell has no field " + ", ".join(map(str, unknown)))
    crate = spec.get("crate")
    if not isinstance(crate, str) or not _CRATE.fullmatch(crate):
        raise ValueError("the rust build shell's crate must be a package name (letters, digits, - and _)")
    if crate.replace("-", "_") == RUNNER or crate.replace("-", "_").startswith(SHELL):
        raise ValueError("the rust build shell's crate cannot be named %s: that is a name of the verifier's own program" % crate)
    if not isinstance(spec.get("default-features", True), bool):
        raise ValueError("the rust build shell's default-features must be true or false")
    path = spec.get("path", ".")
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path or path.startswith("/") \
            or ".." in PurePosixPath(path).parts:
        raise ValueError("the rust build shell's path must be a directory inside the tree, written relative to it")
    features = spec.get("features", [])
    if not isinstance(features, list) or not all(isinstance(item, str) and _FEATURE.fullmatch(item) for item in features) \
            or len(set(features)) != len(features):
        raise ValueError("the rust build shell's features must be a list of distinct feature names")
    return {"crate": crate, "path": PurePosixPath(path).as_posix(), "features": list(features),
            **({} if spec.get("default-features", True) else {"default-features": False})}


def check_tree(tree, spec):
    """What ``check_shell`` cannot say without the tree: ValueError where the shell's directory holds no crate
    of the shell's name, or a crate without a library that a program can be built against."""
    spec = check_shell(spec)
    name = _package(_manifest(Path(tree) / spec["path"]))
    if name != spec["crate"]:
        raise ValueError("the rust build shell names the crate %s in %s, where the tree has %s"
                         % (spec["crate"], spec["path"], "the crate " + name if name else "no crate"))
    why = _unlinkable(Path(tree) / spec["path"])
    if why:
        raise ValueError("the rust build shell names the crate %s, and no designed file can be built against it: %s"
                         % (spec["crate"], why))


def units(tree, spec, files, execute=None):
    """Of a leaf's own ``files`` (relative to ``tree``): {"slow": the files a slowdown can change, "knock": the
    files a knockout rewrites, "unslowable": the leaf's other files, "reasons": {file: why it is unslowable}}.

    A file is in ``slow`` where it holds at least one function that the slowdown's statement can be put into:
    the same functions a knockout marks, found the same way. Every other given file is ``unslowable``, and
    ``reasons`` says why in a few words: ``no Rust file``, ``no such file``, ``a build script``, ``a procedural
    macro's crate`` (both run when something is compiled), ``a file of a crate that a build script or a
    procedural macro of the tree is built with`` (the statement cannot be linked there), ``cannot be read``,
    ``only const fn``, ``declarations only`` (no function with a body), or what else kept every function of
    it from being marked. ``knock`` is
    every given ``.rs`` file that exists. The names are the files as given, in POSIX form from the tree: the
    same names a build's ``slowed`` has. No crate is asked: a leaf is told from the other leaves of its crate
    by its files. ``execute`` is not used: the answer is read from texts, and nothing is started."""
    spec = check_shell(spec)
    top = Path(tree)
    linked = _linked(top, top / spec["path"])
    found = {"slow": [], "knock": [], "unslowable": [], "reasons": {}}
    for file in files:
        relative = _relative(file)
        if relative in found["slow"] or relative in found["unslowable"]:
            continue
        if relative.endswith(".rs") and (top / relative).is_file():
            found["knock"].append(relative)
        why = _unmarked(top, relative, linked)
        found["slow" if why is None else "unslowable"].append(relative)
        if why is not None:
            found["reasons"][relative] = why
    return found


def reach(text, build_file=False):
    """Why a file of a tree is one that reaches for the verifier's machinery: a list of what it names, [] for a
    file that names none of it. ``text`` is the file's text: a Rust file, or with ``build_file`` a ``build.rs``,
    a ``Cargo.toml`` or a cargo configuration (a build script is a Rust file too: ask both ways). What every
    toolkit has is said in every toolkit's words (the slowdown's counts, the build directory). A candidate's
    file that does is a
    fault of the candidate, as a Python candidate's that names the test machinery is: a tree that calls the
    runner's functions can tell a knocked or a slowed run from another, one that defines a symbol the runner
    calls stands in for it in the whole program, and a build file that names the verifier's crates or its
    build directory can build the program its own way. A designed file is asked by ``check_file``; this is
    asked of the tree's other files. Read from the text, comments and strings too: a name of the verifier's
    has no place in a tree."""
    return [what for what, pattern in (_REACH_BUILD if build_file else _REACH) if pattern.search(text)]


def _unmarked(top, relative, linked=()):
    """Why no function of the file ``relative`` of the tree can be given the slowdown's statement, in a few
    words; None where one can. ``linked``: see ``_marked``."""
    _, note = _marked(top, [relative], None, True, (SLOW, SLOW_2024), linked)
    if note["guarded"].get(relative):
        return None
    whole = next((item["reason"].split(":")[0] for item in note["left"] if "functions" not in item), None)
    if whole is not None:
        return {"not a Rust source file": "no Rust file", "not a text in UTF-8": "cannot be read",
                "a file of a procedural macro's crate": "a procedural macro's crate"}.get(whole, whole)
    left = [item["reason"].split(":")[0] for item in note["left"]]
    return "declarations only" if not left else "only const fn" if left == ["const fn"] else \
        "no function that can be marked (" + "; ".join(left) + ")"


def build(tree, spec, kind, files, out, *, slow=(), knock=(), unoptimised=(), factor=1.0, jobs=None, env=None,
          timeout=None, execute=None):
    """Build the designed ``files`` (relative to ``tree``) of one ``kind`` with the runner into one program
    below ``out``: {"status": "built" | "failed" | "timed_out" | "unavailable", "program", "seconds",
    "log_tail", "places", "slowed", "knocked", "unoptimised", "env"} (and, where it is "unavailable", "missing":
    the programs that are not on PATH, or "not_started": the program that could not be started).

    ``out`` is one tree's build directory and takes any number of calls: ``out/target`` is cargo's target
    directory for all of them (``out/target-knocked`` for those with ``slow`` or ``knock``, whose compiler
    flags are others; the tree's crate and the runner, ``out/runner``, are compiled once for each), and each
    call has a directory of its own, ``out/b/<digest>``, named by its kind, files, shell, ``slow`` with its
    ``factor``, ``knock`` and ``unoptimised``: the shell, cargo's output (``build.log``) and ``program``,
    which is the result's. The same call again builds in the same place; another call's program is left
    alone: two calls that differ in the factor alone are two programs. Nothing is written outside ``out``.
    Two calls into one ``out`` at a time follow each other (a lock on ``out/b``): they share the target
    directories and the one changed copy.

    ``slow``: files of the tree whose functions are slowed (the module's text says how); ``factor``: how many
    times the time of a call into them is spent again (0 or more; 0 marks and measures and spends nothing).
    ``knock``: files of the tree that are knocked out. A file is in one of the two lists, not in both. The
    tree is not written: ``out/knocked-tree`` is one kept copy of it (without ``.git``, cargo's ``target``
    directories and the verifier's own directories) that every slowed and every knocked build of ``out`` is
    built against, with the lints capped. (What a build reads of the tree is compared by its bytes at every
    call; the tree's other files are copied once and read again only where their size or time is another.) Each call brings it up to date in place: a file is written only
    where its bytes differ from what this call wants there (the tree's, or the text with the statements for
    a file of ``slow`` or ``knock``), so a file that did not change keeps its time, a file changed by the
    last call and not by this one is as the tree has it again, and a file gone from the tree goes. Cargo then
    compiles again only the crates whose files changed; a build that differs from the last in the factor
    alone compiles the shell alone.
    Cargo knows a changed file by its time alone, and only by a time later than its last build's: so what a
    call writes (a file of the copy, the shell's ``main.rs`` where a designed file's text is another than at
    the last build) gets a time after the last build of the target directory, for which the call waits where
    the file system keeps whole seconds (at most about one).
    What the rewriting found is written to ``slowed.json`` and ``knocked.json`` beside the program. Where
    the build fails in a rewritten file while statements stand inside macros (an invocation, or what a
    ``macro_rules!`` rule becomes), the functions inside macros are left and it is built once more.
    ``unoptimised``: crates built without optimisation (no source is changed; see the module's text for what
    that reaches).

    The result's ``slowed``, ``knocked`` and ``unoptimised`` say what was built so, not what was asked: a
    file of ``slow`` or ``knock`` that got no statement (no Rust file, a build script, a file without a
    function that can be marked) is in neither, and a crate of ``unoptimised`` that is no crate of the build
    (cargo says so) is left out. The files are named as ``units`` names them.

    Cargo runs in a directory that is not below the tree, with the shell's manifest named: the tree's own
    ``.cargo/config.toml`` is not read (the module's text says what of it is handed on, CARRIED, and what a
    toolchain file gives). The shell starts from the tree's Cargo.lock and carries the ``[patch]`` and
    ``[replace]`` tables of the tree's root manifest (cargo reads them only in the package it builds), their
    paths made absolute.
    A build belongs to the tree's bytes: where a file the compiler read at the last build of the target
    directory holds other bytes now, its crate is built again also where the file's time says nothing (cargo
    goes by times alone). Not covered: what a build script reads beyond its own source.
    While cargo runs, the shell's and the runner's sources cannot be written; where one of them is another
    when cargo has ended (a build script of the tree wrote it), the build has failed: one place, ``the build
    shell``, and no program.
    ``env``: the environment cargo runs in (default: this process's). Three things are changed in it:
    ``TMPDIR`` is a directory below ``out`` that is emptied when cargo has ended; ``RUSTUP_TOOLCHAIN`` is the
    channel of the tree's toolchain file where the environment has none; and for a slowed or knocked build
    the compiler's flags get ``--cap-lints allow`` (added to ``RUSTFLAGS`` or ``CARGO_ENCODED_RUSTFLAGS``).
    ``timeout`` seconds for the whole call. ``execute(argv, *, cwd, env, timeout)`` starts cargo, the only
    program of a build (default: common.execute).

    ``places``: at most MAX_PLACES compiler errors as {"file", "line", "word"}: the file relative to the tree
    where it is the tree's or the copy's, any other by its name alone. An error at the place where the
    program takes a designed file's list (the function is missing, or returns something else) is named at
    that file; an error in a file of the verifier's own is no place. A word holds no path of the machine: the
    tree is ``<root>`` there, another absolute path its last part. ``log_tail``: the end of cargo's output.
    ``env``: what the program needs in its environment to run: nothing, a Rust program holds its libraries.
    A build that failed because the verifier's own files were changed has the one place ``{"file": "the
    build shell", "line": 1, "word": ...}``.
    "unavailable": cargo, rustc or the linker is not on the environment's PATH (nothing was written;
    ``missing`` names them), or the caller's ``execute`` could not start cargo (it answered
    ``execution_failed``: ``not_started`` is then the program's name, ``cargo``, and ``log_tail`` what the
    runner said; every toolkit's result has that key for that case)."""
    started = time.monotonic()
    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    spec = check_shell(spec)
    files = [_relative(file) for file in files]
    slow = list(dict.fromkeys(_relative(file) for file in slow))
    knocked = list(dict.fromkeys(_relative(file) for file in knock))
    unoptimised = sorted(set(unoptimised))
    if not files or len(set(files)) != len(files):
        raise ValueError("build takes the designed files, each once")
    if set(slow) & set(knocked):
        raise ValueError("a file is slowed or knocked out, not both: " + ", ".join(sorted(set(slow) & set(knocked))))
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 <= factor < float("inf"):
        raise ValueError("factor must be a number of 0 or more")
    if not all(isinstance(name, str) and _CRATE.fullmatch(name) for name in unoptimised):
        raise ValueError("unoptimised names crates")
    if jobs is not None and (isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1):
        raise ValueError("jobs must be a positive number")
    environment = dict(os.environ if env is None else env)
    result = {"status": "unavailable", "program": None, "seconds": 0.0, "log_tail": "", "places": [],
              "slowed": [], "knocked": [], "unoptimised": [], "env": {}}

    def ended(status, **more):
        return {**result, **more, "status": status, "seconds": round(time.monotonic() - started, 3)}

    found = available(environment)
    if not found["ok"]:
        return ended("unavailable", log_tail="not on PATH: " + ", ".join(found["missing"]), missing=found["missing"])
    top, out = Path(os.path.abspath(tree)), Path(os.path.abspath(out))
    missing = [file for file in files if not (top / file).is_file()]
    if missing:
        return ended("failed", places=[{"file": file, "line": 1, "word": "the designed file does not exist"} for file in missing],
                     log_tail="no such designed file: " + ", ".join(missing))
    changed = {"slowed": (slow, (SLOW, SLOW_2024)), "knocked": (knocked, (GUARD, GUARD_2024))}
    with common.locked(out / "b"):
        return ended(**_built(top, spec, kind, files, out, changed, float(factor) if slow else None, unoptimised, jobs,
                              environment, None if timeout is None else started + timeout, execute or common.execute,
                              found["programs"]["cargo"]))


def _built(top, spec, kind, files, out, changed, factor, unoptimised, jobs, environment, deadline, run, cargo):
    """build, once what it was asked is checked and the directory is held: the fields of its result.
    ``changed``: {"slowed" | "knocked": (the files, the statement and its 2024 form)}; ``factor``: the
    slowdown's, None for a build that slows no file."""
    rewritten = any(listed for listed, _ in changed.values())
    digest = common.digest(kind, files, spec, changed["slowed"][0], factor, changed["knocked"][0], unoptimised)
    # A changed build has other flags: in a target directory of its own it never rebuilds what a plain build made.
    place, target, package = out / "b" / digest, out / ("target-knocked" if rewritten else "target"), SHELL + "_" + digest
    shell, copy, program, runner = place / "shell", out / "knocked-tree", place / "program", out / "runner"
    stamp = out / (target.name + ".stamp")  # written when a build of the target directory has ended
    record = out / (target.name + ".inputs.json")  # what the compiler read of the tree at that directory's last builds
    # The verifier's own sources: {file: what it is called}. They are closed to writing while cargo runs.
    own = {runner / "Cargo.toml": "the runner's manifest", runner / "src" / "lib.rs": "the runner's source",
           shell / "Cargo.toml": "the program's manifest", shell / "src" / "main.rs": "the program's main.rs"}
    _closed(own, False, shell)  # a call that was ended while cargo ran left them closed
    (shell / "src").mkdir(parents=True, exist_ok=True)
    written = _runner(runner)  # what this call writes that cargo knows as changed by its time
    built_from, roots = (copy, [top, copy]) if rewritten else (top, [top])
    if rewritten:
        environment.update(_capped(environment))
    channel = _toolchain(top, spec["path"])
    if channel and not environment.get("RUSTUP_TOOLCHAIN"):
        environment["RUSTUP_TOOLCHAIN"] = channel  # the tree's toolchain file is not read where cargo is started
    lock = _lock(top, spec["path"])
    if lock is not None:
        shutil.copyfile(lock, shell / "Cargo.lock")  # the versions the project builds with; never written back
    main, lines = _main(kind, top, files, roots, factor, [_listed(kind, top / file) for file in files], bool(changed["knocked"][0]))
    # A designed file is a module of the shell that cargo reads at its place in the tree: where its text is another
    # than at the last build of this shell, main.rs is given a new time, so that the shell is compiled again.
    texts = json.dumps({file: hashlib.sha256((top / file).read_bytes()).hexdigest() for file in files}, sort_keys=True)
    if _write(shell / "src" / "main.rs", main) | _write(place / "designed.json", texts):
        written.append(shell / "src" / "main.rs")
    _write(shell / "Cargo.toml", _cargo_toml(package, runner, top, built_from, spec, unoptimised))
    carried = _configuration(top, spec["path"])
    _write(place / "config.toml", carried)
    _, fetch, optional, asked = _reach(top, top / spec["path"])
    asked |= set(spec["features"])
    offline = not (fetch or any(_named(name, asked) for name in optional)) \
        or environment.get("CARGO_NET_OFFLINE", "").strip().lower() in ("true", "1")
    where = ["--manifest-path", str(shell / "Cargo.toml"), "--target-dir", str(target), *(["--offline"] if offline else []),
             *(["--config", str(place / "config.toml")] if carried else [])]
    command = [cargo, "build", "--release", "--color", "never", "--message-format", "short", *where,
               *(["-j", str(jobs)] if jobs is not None else [])]
    scratch = out / "tmp"  # what the compiler leaves in its temporary directory when it is ended is removed with it
    environment["TMPDIR"] = str(scratch)
    outside = _outside(top)  # no directory of the tree: cargo reads its configuration from where it is started, upward

    def started(argv):
        return run(argv, cwd=outside, env=environment, timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))

    macros, notes, touched = True, {}, None
    linked = _linked(top, top / spec["path"]) if rewritten else ()
    try:
        while True:
            if rewritten:
                texts = {}
                for name, (listed, statements) in changed.items():
                    if listed:
                        found, notes[name] = _marked(top, listed, None, macros, statements, linked)
                        texts.update(found)
                        _write(place / (name + ".json"), json.dumps(notes[name], indent=1, sort_keys=True) + "\n")
                written += _sync(top, copy, out, texts, _read(target, copy))
            # Bytes, not times: what the compiler read of the tree last time and is another now is built again.
            before = _recorded(record)
            stale, mine = _stale(before, top, package)
            if mine and shell / "src" / "main.rs" not in written:
                written.append(shell / "src" / "main.rs")
            scratch.mkdir(parents=True, exist_ok=True)
            if stale:
                named = sorted(name for name in stale if name)
                cleaned = started([cargo, "clean", "--release", "--color", "never", *where,
                                   *(word for name in named for word in ("-p", name))]) if len(named) == len(stale) else {}
                if cleaned.get("status") != "passed":
                    # No package to name, or cargo does not know it: nothing of this directory counts as built.
                    shutil.rmtree(target, ignore_errors=True)
            _later(written, stamp)
            held = _held(own)
            _closed(own, True, shell)
            try:
                done = started(command)
            finally:
                _closed(own, False, shell)
            stamp.write_bytes(b"")
            common.write_json(record, _inputs(target, top, out, before))
            written = []
            log = common.said(done)
            _write(place / "build.log", log)
            touched = _touched(own, held, log, runner, shell)
            places = _places(log, top, copy, shell, files, lines, kind)
            if touched is None and done.get("status") == "failed" and macros and any(note["macros"] for note in notes.values()) \
                    and any(found["file"] in note["files"] for found in places for note in notes.values()):
                macros = False  # once more, with the functions inside macros as they were
                continue
            break
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    unmatched = set(_UNMATCHED.findall(log))
    said = {"log_tail": common.tail(log, LOG_TAIL), "unoptimised": [name for name in unoptimised if name not in unmatched],
            **{name: [file for file in listed if notes.get(name, {}).get("guarded", {}).get(file)]
               for name, (listed, _) in changed.items()}}
    made = _made(target, package)
    if touched is None and done.get("status") == "passed" and made is not None:
        temporary = place / "program.new"
        shutil.copy2(made, temporary)
        os.replace(temporary, program)
        return {**said, "status": "built", "program": str(program)}
    if program.is_file():
        program.unlink()  # of an earlier call: not what this one made
    if touched is not None:
        # What was compiled is not what the verifier wrote: no program, whatever cargo said, and no place of the tree.
        return {**said, "status": "failed", "places": [{"file": BUILD_SHELL, "line": 1, "word": touched}],
                "log_tail": common.tail(log + "\nnanolize: " + touched + "\n", LOG_TAIL)}
    if done.get("status") == "execution_failed":
        # The caller's runner could not start the program: nothing was built, and nothing is wrong with the tree.
        return {**said, "status": "unavailable", "not_started": "cargo", "places": []}
    return {**said, "status": "timed_out" if done.get("status") == "timed_out" else "failed", "places": places}


def _listed(kind, path):
    """The names of the cases the designed file at ``path`` shows in its text, as its list gives them (without
    the kind's word): what ``cases`` reads. None where the list cannot be read that way (``check_file`` refuses
    such a file; a build of it holds the program's list against nothing)."""
    try:
        found, _, unreadable = _registered(kind, Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None
    return None if unreadable else [case["name"][len(_PREFIX[kind]):] for case in found]


def _outside(top):
    """Where cargo is started: a directory that is not the tree nor below it, so that cargo, which reads its
    configuration from the directory it is started in and those above it, reads none of the tree's. The root
    of the file system: nothing is above it."""
    return str(Path(os.path.abspath(top)).anchor or os.sep)


def _configuration(top, path):
    """The text of the cargo configuration a build is given of the tree's own: the tables and keys of CARRIED
    and CARRIED_NET from the ``.cargo/config.toml`` (or ``.cargo/config``) files between the crate's directory
    ``path`` and the tree's root, a nearer file's value before a farther one's, as cargo merges them. A
    ``directory`` or ``local-registry`` is written from the directory that holds ``.cargo`` and made absolute
    here. Empty where there is nothing to carry. Nothing else of those files reaches the build."""
    root, place, found, net = os.path.realpath(top), os.path.realpath(Path(top) / path), {}, {}
    while True:
        said = None
        for name in ("config.toml", "config"):
            try:
                with open(os.path.join(place, ".cargo", name), "rb") as stream:
                    said = tomllib.load(stream)
                break
            except (OSError, ValueError, RecursionError):
                continue
        for table, keys in CARRIED.items():
            entries = said.get(table) if isinstance(said, dict) else None
            for entry, values in entries.items() if isinstance(entries, dict) else ():
                for key in keys:
                    value = values.get(key) if isinstance(values, dict) else None
                    if isinstance(value, str) and (table, entry, key) not in found:
                        found[(table, entry, key)] = os.path.normpath(os.path.join(place, value)) \
                            if key in ("directory", "local-registry") else value
        values = said.get("net") if isinstance(said, dict) else None
        for key in CARRIED_NET:
            value = values.get(key) if isinstance(values, dict) else None
            if isinstance(value, (bool, int)) and key not in net:
                net[key] = value
        parent = os.path.dirname(place)
        if place == root or parent == place:
            break
        place = parent
    lines = ["# Written by nanolize.compiled.rust: what a build takes of the tree's own cargo configuration."] if found or net else []
    for table, entry in dict.fromkeys((table, entry) for table, entry, _ in sorted(found)):
        lines += ["", "[%s.%s]" % (table, _toml(entry)),
                  *("%s = %s" % (key, _toml(value)) for (one, other, key), value in sorted(found.items()) if (one, other) == (table, entry))]
    if net:
        lines += ["", "[net]", *("%s = %s" % (key, str(value).lower()) for key, value in sorted(net.items()))]
    return "\n".join(lines) + "\n" if lines else ""


def _toolchain(top, path):
    """The channel the tree's toolchain file names: the nearest ``rust-toolchain.toml`` or ``rust-toolchain``
    from the crate's directory ``path`` upward to the tree's root, as rustup would find it for a build started
    there. Only a channel's name is taken: a toolchain by a ``path`` is a compiler the tree would name. None
    where no file names one."""
    root, place = os.path.realpath(top), os.path.realpath(Path(top) / path)
    while True:
        for name in ("rust-toolchain", "rust-toolchain.toml"):  # rustup's order where a directory has both
            try:
                said = Path(place, name).read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue
            try:
                table = tomllib.loads(said).get("toolchain")
                channel = table.get("channel") if isinstance(table, dict) else None
            except (ValueError, RecursionError):
                channel = said.strip() if name == "rust-toolchain" else None  # the old form: the name alone
            return channel if isinstance(channel, str) and _CHANNEL.fullmatch(channel) else None
        parent = os.path.dirname(place)
        if place == root or parent == place:
            return None
        place = parent


def _beside(own, shell):
    """{a directory of the verifier's own sources ``own``: the names that may be in it}. The shell's directory
    may also hold the shell's Cargo.lock, which cargo writes."""
    allowed = {shell: {"Cargo.lock"}}
    for path in own:
        allowed.setdefault(path.parent, set()).add(path.name)
        if path.parent.name == "src":
            allowed.setdefault(path.parent.parent, set()).add("src")
    return allowed


def _closed(own, closed, shell):
    """Close the verifier's own sources ``own`` ({file: its name}) to writing, or open them again: the files,
    and their directories, in which nothing is made or renamed while they are closed. The shell's directory
    alone stays open: cargo writes the shell's Cargo.lock there. Before they are closed, whatever else lies
    beside them is removed: it is nothing of the verifier's."""
    allowed = _beside(own, shell)
    if closed:
        for directory, names in allowed.items():
            for name in sorted(set(os.listdir(directory)) - names):
                beside = directory / name
                shutil.rmtree(beside) if beside.is_dir() and not beside.is_symlink() else beside.unlink()
    for file in own:
        if file.is_file() and not file.is_symlink():
            os.chmod(file, 0o444 if closed else 0o644)
    for directory in allowed:
        if directory.is_dir() and directory != shell:
            os.chmod(directory, 0o555 if closed else 0o755)


def _held(own):
    """{file: the digest of its bytes} of the verifier's own sources, before cargo runs."""
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in own}


def _touched(own, held, log, runner, shell):
    """What became of the verifier's own sources while cargo ran, in a sentence; None where they are as they
    were written. A build script or a procedural macro of the tree runs inside the build and may write them."""
    for file, name in own.items():
        if _sha(file) != held[file]:
            return name + " was changed while the build ran: something the tree's build starts wrote it"
    for directory, names in _beside(own, shell).items():
        if set(os.listdir(directory)) - names:
            return "a file was put beside the verifier's own sources while the build ran"
    for place in re.findall(r"^\s*Compiling %s v\S+ \((.*)\)\s*$" % RUNNER, log, re.M):
        if os.path.realpath(place) != os.path.realpath(runner):
            return "the runner was built from another place than the verifier's"
    return None


def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _recorded(record):
    """What ``_inputs`` wrote at the last build of a target directory; {} where there is none to read."""
    try:
        found = json.loads(Path(record).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {name: entry for name, entry in found.items() if isinstance(entry, dict) and isinstance(entry.get("files"), dict)} \
        if isinstance(found, dict) else {}


def _inputs(target, top, out, before):
    """What the compiler read of the tree for what stands in the target directory: {the compiler's list of
    what it read for one crate or build script (a ``.d`` file, named from ``target``): {"mark": the list's
    time and size, "files": {a file of the tree: the digest of its bytes}}}. A list that is as it was in
    ``before`` (the last record) keeps its entry: its crate was not compiled again, and what it was compiled
    from is what the entry says. A new or rewritten list is read now. Files outside the tree and inside the
    build directory (the kept copy, which is compared by its bytes anyway) are left out."""
    root, apart, found = os.path.realpath(top) + os.sep, os.path.realpath(out) + os.sep, {}
    # Where cargo keeps the lists: beside what it compiled, in the layout of its version (one directory for all
    # crates, or one for each), below `release` or below a target's name and `release`.
    for pattern in _LISTS:
        for listed in sorted(Path(target).glob(pattern)):
            try:
                status, said = listed.stat(), listed.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            name, mark = listed.relative_to(target).as_posix(), [status.st_mtime_ns, status.st_size]
            if before.get(name, {}).get("mark") == mark:
                found[name] = before[name]
                continue
            files = {real: _sha(real) for real in _named_by(said) if real.startswith(root) and not real.startswith(apart)}
            if files:
                found[name] = {"mark": mark, "files": files}
    return found


def _named_by(said):
    """The files that one of the compiler's lists, the text ``said``, names by their whole paths (resolved)."""
    for line in said.splitlines():
        if not line.startswith("#") and ": " in line:
            for source in re.split(r"(?<!\\) ", line.split(": ", 1)[1]):
                if os.path.isabs(source):
                    yield os.path.realpath(source.replace("\\ ", " "))


def _read(target, copy):
    """The files of the kept copy that the compiler read for what stands in the target directory, as paths
    from the copy (which are the tree's): from the compiler's own lists."""
    root, found = os.path.realpath(copy) + os.sep, set()
    for pattern in _LISTS:
        for listed in Path(target).glob(pattern):
            try:
                said = listed.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found.update(os.path.relpath(real, root).replace(os.sep, "/") for real in _named_by(said) if real.startswith(root))
    return found


def _stale(before, top, package):
    """Of the record ``before``: (the packages of the tree of which a file the compiler read holds other bytes
    now, None among them for a file of no package; whether that is so of the shell ``package`` itself, whose
    designed files may include files of the tree). Another shell's files are its own build's matter."""
    stale, mine, root = set(), False, os.path.realpath(top)
    for name, entry in before.items():
        if all(_sha(path) == digest for path, digest in entry["files"].items()):
            continue
        crate = os.path.basename(name)[:-2]  # the list is named by the crate, in an older cargo with a digest behind it
        if crate.startswith(SHELL + "_"):
            mine = mine or crate == package or crate.startswith(package + "-")
            continue
        crates = (_crate(top, Path(os.path.relpath(path, root)).as_posix()) for path in entry["files"])
        stale.add(next((_package(_manifest(Path(top) / crate)) for crate in crates if crate is not None), None))
    return stale, mine


def _made(target, package):
    """The program cargo made of the shell ``package`` in the target directory: in ``release``, or below the
    directory of a target the tree's cargo configuration names; the newest where there are several, None
    where there is none."""
    name = package + (".exe" if os.name == "nt" else "")
    found = [path for path in (target / "release" / name, *target.glob("*/release/" + name)) if path.is_file()]
    return max(found, key=lambda path: path.stat().st_mtime_ns, default=None)


def knock(tree, files, places=None, execute=None):
    """Knock out ``files`` of ``tree`` in place (the caller gives an export, never a worktree): one statement
    where the body of each function starts, which ends a running case (GUARD; GUARD_2024 in a crate of
    the 2024 edition or a later one). {"mode": "rewritten", "files": the files that were rewritten,
    "functions": how many bodies got the statement, "left": [{"file", "reason", ...}]}.

    ``places``: {file: [place, ...]} for the files of which the caller knows the functions; the tokenizer
    (``functions``) then only says where a body starts, and a function it finds that no place names is left.
    A place is where the structure index says a function or method starts, ``(line, column)`` or ``(line,
    column, name)`` with lines from one and columns from zero, in bytes (es_knockout.index_places' shape), or a
    whole number: the offset, in the bytes of the file, of the ``{`` that opens a function's body.

    ``left``: a file that is not rewritten at all ({"file", "reason"}: no Rust source, not there, not UTF-8, a
    build script or a file of a procedural macro's crate, which run when something is compiled; in a build,
    which knows the shell, also a file of a crate that a build script or a procedural macro of the tree is
    built with, LINKED), and for a
    rewritten file the functions that were left, by reason ({"file", "reason", "functions": how many, "names":
    the first MAX_NAMES}): ``const fn``, a function in the pattern of a ``macro_rules!`` rule, a signature the
    tokenizer cannot follow, a naked function, a panic handler, a function the given places do not name. A
    declaration without a body (a trait's method, a foreign function) has nothing to knock out and is not
    named. A function inside a macro invocation (``cfg_if! { ... }``) or in what a ``macro_rules!`` rule
    becomes is knocked out like any other: a crate's functions are often written that way. (A statement that
    such a macro then refuses is a matter of ``build``, which knows that the build failed.)
    ``execute`` is not used: the files are rewritten here, and nothing is started."""
    texts, found = _marked(tree, files, places, True, (GUARD, GUARD_2024))
    for relative, text in texts.items():
        _write(Path(tree) / relative, text)
    return {key: found[key] for key in ("mode", "files", "functions", "left")}


def _marked(tree, files, places, macros, statements, linked=()):
    """What putting a statement where each function's body starts makes of ``files`` of the tree, which is
    not written: ({file: its text with the statements}, what ``knock`` returns and "macros": how many of the
    statements stand inside macros, "guarded": {file: how many statements it got}). ``statements``: the
    statement (a knockout's, a slowdown's) and its form for a crate of the 2024 edition or a later one.
    ``macros`` false: the functions inside macros are left. ``linked``: the directories of the crates that
    the build itself is built with (``_linked``): their files are left, with the reason."""
    top = Path(tree)
    texts, count, inside, left, guarded = {}, 0, 0, [], {}
    for file in files:
        relative = _relative(file)
        path, crate, text = top / relative, None, None
        why = None if relative.endswith(".rs") else "not a Rust source file"
        if why is None and (path.is_symlink() or not path.is_file()):
            why = "no such file"
        if why is None:
            crate = _crate(top, relative)
            manifest = _manifest(top / crate) if crate is not None else None
            package, library = (manifest or {}).get("package"), (manifest or {}).get("lib")
            script = package.get("build", "build.rs") if isinstance(package, dict) else None
            if isinstance(script, str) and os.path.normpath(os.path.join(crate, script)) == os.path.normpath(relative):
                why = "a build script: it runs when the crate is built"
            elif isinstance(library, dict) and (library.get("proc-macro") is True or library.get("proc_macro") is True):
                why = "a file of a procedural macro's crate: it runs when the crates that use it are compiled"
            elif crate is not None and os.path.realpath(top / crate) in linked:
                why = LINKED
        if why is None:
            try:
                text = path.read_bytes().decode("utf-8")  # as it is written: its line ends stay what they are
            except (OSError, UnicodeDecodeError):
                why = "not a text in UTF-8"
        if why is not None:
            left.append({"file": relative, "reason": why})
            continue
        guard = statements[1] if _edition(top, crate) >= 2024 else statements[0]
        texts[relative], placed, reasons = knocked_text(text, guard, None if places is None else places.get(relative),
                                                        macros=macros)
        count += placed["functions"]
        inside += placed["macros"]
        guarded[relative] = placed["functions"]
        left.extend({"file": relative, "reason": reason, "functions": len(names), "names": names[:MAX_NAMES]}
                    for reason, names in reasons.items())
    return texts, {"mode": "rewritten", "files": list(texts), "functions": count, "left": left, "macros": inside,
                   "guarded": guarded}


# ---- the tokenizer: where the bodies of a Rust file's functions start

def _tokens(text):
    """The tokens of the Rust source ``text`` as (kind, start, end), comments and white space left out: "word"
    (an identifier or a keyword, also a raw identifier), "string" (any string literal: plain, byte, C, raw),
    "char", "life" (a lifetime or a label), "number", and "punct": one character, or ``->`` and ``=>``, whose
    ``>`` closes nothing."""
    found, at, size = [], 0, len(text)
    while at < size:
        character = text[at]
        if character.isspace():
            at += 1
        elif character == "/" and text.startswith("//", at):
            end = text.find("\n", at)
            at = size if end < 0 else end
        elif character == "/" and text.startswith("/*", at):
            depth, at = 1, at + 2  # block comments nest
            while at < size and depth:
                if text.startswith("/*", at):
                    depth, at = depth + 1, at + 2
                elif text.startswith("*/", at):
                    depth, at = depth - 1, at + 2
                else:
                    at += 1
        elif character == '"':
            end = at + 1
            while end < size and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            end = min(size, end + 1)
            found.append(("string", at, end))
            at = end
        elif character == "'":
            if text.startswith("\\", at + 1):  # an escaped character: '\n', '\'', '\u{1F600}'
                end = text.find("'", at + 3)
                end = size if end < 0 else end + 1
                found.append(("char", at, end))
            elif at + 2 < size and text[at + 2] == "'" and text[at + 1] != "'":  # one character: 'a', '"', '{'
                end = at + 3
                found.append(("char", at, end))
            else:  # a lifetime or a label: 'a, 'static, '_
                end = at + 1
                while end < size and (text[end] == "_" or text[end].isalnum()):
                    end += 1
                found.append(("life" if end > at + 1 else "punct", at, max(end, at + 1)))
                end = max(end, at + 1)
            at = end
        elif character == "_" or character.isalpha():
            end = at + 1
            while end < size and (text[end] == "_" or text[end].isalnum()):
                end += 1
            kind = "word"
            if text[at:end] in ("r", "br", "cr") and end < size and text[end] in '"#':
                hashes = end
                while hashes < size and text[hashes] == "#":
                    hashes += 1
                if hashes < size and text[hashes] == '"':  # a raw string: r"..", r#".."#, br##".."##
                    close = text.find('"' + "#" * (hashes - end), hashes + 1)
                    end, kind = (size if close < 0 else close + 1 + hashes - end), "string"
                elif text[at:end] == "r" and hashes == end + 1 and hashes < size \
                        and (text[hashes] == "_" or text[hashes].isalpha()):  # a raw identifier: r#type
                    end = hashes + 1
                    while end < size and (text[end] == "_" or text[end].isalnum()):
                        end += 1
            found.append((kind, at, end))
            at = end
        elif character.isdigit():
            end = at + 1
            while end < size and (text[end] == "_" or text[end].isalnum()
                                  or text[end] == "." and end + 1 < size and text[end + 1].isdigit()):
                end += 1
            found.append(("number", at, end))
            at = end
        else:
            end = at + 2 if text.startswith(("->", "=>"), at) else at + 1
            found.append(("punct", at, end))
            at = end
    return found


class _Source:
    """A Rust source's tokens, and what the functions below ask of them."""

    def __init__(self, text):
        self.text = text
        self.tokens = _tokens(text)

    def said(self, index):
        """The text of token ``index``, "" beyond either end."""
        if not 0 <= index < len(self.tokens):
            return ""
        _, start, end = self.tokens[index]
        return self.text[start:end]

    def kind(self, index):
        return self.tokens[index][0] if 0 <= index < len(self.tokens) else None

    def punct(self, index, characters):
        return self.kind(index) == "punct" and self.said(index) in characters

    def closing(self, index):
        """The token that closes the bracket at ``index`` (any of ``( [ {``), or the number of tokens where
        nothing does."""
        depth = 0
        for at in range(index, len(self.tokens)):
            if self.punct(at, "([{"):
                depth += 1
            elif self.punct(at, ")]}"):
                depth -= 1
                if depth == 0:
                    return at
        return len(self.tokens)

    def opening(self, index):
        """The token that opens the bracket closed at ``index``, or -1."""
        depth = 0
        for at in range(index, -1, -1):
            if self.punct(at, ")]}"):
                depth += 1
            elif self.punct(at, "([{"):
                depth -= 1
                if depth == 0:
                    return at
        return -1

    def name(self, index):
        """Of the ``fn`` at token ``index``: (the function's name, how many tokens it takes), or (None, 0)
        where no name follows (the type ``fn(u8) -> u8``). A name is a word; in what a ``macro_rules!`` rule
        becomes it may be one of the rule's own (``fn $name``), or put together there (``fn [<get_ $name>]``)."""
        if self.kind(index + 1) == "word":
            return self.said(index + 1), 1
        if self.punct(index + 1, "$") and self.kind(index + 2) == "word":
            return "$" + self.said(index + 2), 2
        if self.punct(index + 1, "[") and self.punct(index + 2, "<"):
            closed = self.closing(index + 1)
            if closed < len(self.tokens) and self.punct(closed - 1, ">"):
                return self.text[self.tokens[index + 1][1]:self.tokens[closed][2]], closed - index
        return None, 0

    def body(self, index, named=1):
        """Of the function whose ``fn`` is token ``index`` (its name follows, in ``named`` tokens): (the token
        of the ``{`` that opens its body, None); (None, None) for a declaration without one; (None,
        UNFOLLOWED) where the signature cannot be followed to either.

        Where the bracket around the function closes before a body came, see ``closed``.

        Between the name and the body stand the generic parameters, the parameters, the returned type and the
        ``where`` clause. Inside ``(`` and ``[`` nothing is looked at: brackets are balanced there. Outside
        them ``<`` and ``>`` are the brackets of generic arguments (an arrow's ``>`` is part of its token), a
        ``{`` between them is a constant expression (``Foo<{ N + 1 }>``) and is passed over with what it
        holds, and so is the ``{`` of a macro in a type (``mac! { .. }``). The first ``{`` outside all of them
        opens the body; a ``;`` there ends a declaration."""
        round_, angle, at, size = 0, 0, index + 1 + named, len(self.tokens)
        while at < size:
            if self.kind(at) == "punct":
                character = self.said(at)
                if character in "([":
                    round_ += 1
                elif character in ")]":
                    round_ -= 1
                    if round_ < 0:
                        return self.closed(at)
                elif round_ == 0:
                    if character == "<":
                        angle += 1
                    elif character == ">":
                        angle -= 1
                        if angle < 0:
                            return None, UNFOLLOWED
                    elif character == "{":
                        if angle == 0 and not (self.punct(at - 1, "!") and self.kind(at - 2) == "word"):
                            return at, None
                        at = self.closing(at)
                    elif character == ";":
                        return (None, None) if angle == 0 else (None, UNFOLLOWED)
                    elif character == "}":
                        return self.closed(at)
            elif round_ == 0 and angle == 0 and self.said(at) == "fn" and self.name(at)[0] is not None:
                return None, UNFOLLOWED  # the next function begins: this one's body is no text of the file (`$body`)
            at += 1
        return None, UNFOLLOWED

    def closed(self, at):
        """Of a signature that the bracket around it closes at token ``at`` before any body came: a declaration
        without one, (None, None), as a macro is given them (``link!("x.dll" fn name(a: u32) -> u32);``);
        unless the last thing before the bracket is a name of a macro's rule, which is the body the macro's
        caller gives (``fn f() $body``): that cannot be followed."""
        return (None, UNFOLLOWED) if self.kind(at - 1) == "word" and self.punct(at - 2, "$") else (None, None)

    def head(self, index):
        """Of the function whose ``fn`` is token ``index``: (the first token of the function: its attributes,
        its visibility and what qualifies it; the qualifiers; the words of its attributes)."""
        at, qualifiers, words = index - 1, [], set()
        while at >= 0 and (self.kind(at) == "word" and self.said(at) in _QUALIFIERS
                           or self.kind(at) == "string" and self.said(at - 1) == "extern"):
            if self.kind(at) == "word":
                qualifiers.append(self.said(at))
            at -= 1
        if self.punct(at, ")"):  # pub(crate), pub(in a::b)
            opened = self.opening(at)
            if opened > 0 and self.said(opened - 1) == "pub":
                at = opened - 2
        elif self.kind(at) == "word" and self.said(at) == "pub":
            at -= 1
        while self.punct(at, "]"):  # #[inline], #[cfg_attr(..)]
            opened = self.opening(at)
            if opened < 1 or not self.punct(opened - 1, "#"):
                break
            words.update(self.said(inner) for inner in range(opened + 1, at) if self.kind(inner) == "word")
            at = opened - 2
        return at + 1, qualifiers, words

    def insert(self, body):
        """Where the statement goes in the body opened at token ``body``: behind the ``{``, and behind the
        inner attributes and inner documentation that have to come first in a block."""
        at, place = body + 1, self.tokens[body][2]
        while True:
            following = self.tokens[at][1] if at < len(self.tokens) else len(self.text)
            if "//!" in self.text[place:following] or "/*!" in self.text[place:following]:
                place = following
            if self.punct(at, "#") and self.punct(at + 1, "!") and self.punct(at + 2, "["):
                closed = self.closing(at + 2)
                if closed >= len(self.tokens):
                    return place
                at, place = closed + 1, self.tokens[closed][2]
            else:
                return place


def functions(text):
    """The functions of the Rust source ``text`` that have a name (``fn name``), in the order of the file, each
    {"name", "at": the offset of its ``fn``, "start": where the function starts (its attributes, visibility and
    qualifiers), "after": the end of the token before that, "body": the offset of the ``{`` of its body or
    None, "insert": where a statement at the start of the body goes, "left": why it is left as it is or None,
    "macro": whether it stands inside a macro: an invocation, or what a ``macro_rules!`` rule becomes}.
    Offsets count characters.

    Found by reading tokens, without a parser: strings (raw ones too), characters, lifetimes and comments
    (nested ones too) are told apart, so that a brace or an ``fn`` inside them is none. What is no function is
    not listed: the type ``fn(u8) -> u8``, and ``fn`` before anything but a name. A function whose name a
    macro gives (``fn $name``, ``fn [<get_ $name>]`` in what a ``macro_rules!`` rule becomes) is one like any
    other there, named as it is written. A function without a body (a trait's method, a foreign declaration)
    has "body" None and nothing left. ``left`` is CONST for a ``const fn``, IN_PATTERN in the pattern of a
    ``macro_rules!`` rule, UNFOLLOWED where the signature cannot be followed to its body, NAKED and HANDLER
    for what an attribute says.

    Code that no function with a name holds is listed too, so that it is named among what was left: a closure
    that is the value of a ``static`` or of a ``const`` item (also one of several in a table) is listed by
    the item's name, with "body" None and "left" CLOSURE. It runs when a case calls it, and no statement is
    put into it."""
    source = _Source(text)
    tokens, found, at, patterns, macros = source.tokens, [], 0, [], []
    for index in range(len(tokens)):
        if tokens[index][0] == "word" and source.punct(index + 1, "!"):
            opened = index + 3 if source.kind(index + 2) == "word" else index + 2
            if not source.punct(opened, "([{"):
                continue
            closed = source.closing(opened)
            if source.said(index) != "macro_rules":
                macros.append((opened, closed))
                continue
            inner = opened + 1  # the rules of a definition: a pattern, `=>`, what it becomes
            while inner < closed:
                if source.punct(inner, "([{"):
                    end = source.closing(inner)
                    (macros if source.said(inner - 1) == "=>" else patterns).append((inner, end))
                    inner = end
                inner += 1
    while at < len(tokens):
        name, named = source.name(at) if tokens[at][0] == "word" and source.said(at) == "fn" else (None, 0)
        if name is not None and not (named > 1 and any(opened < at < closed for opened, closed in patterns)):
            first, qualifiers, words = source.head(at)
            body, why = source.body(at, named)
            if any(opened < at < closed for opened, closed in patterns):
                body, why = None, IN_PATTERN
            elif "const" in qualifiers and body is not None:
                why = CONST
            elif "naked" in words and body is not None:
                why = NAKED
            elif words & {"panic_handler", "alloc_error_handler"} and body is not None:
                why = HANDLER
            found.append({
                "name": name, "at": tokens[at][1], "start": tokens[first][1],
                "after": tokens[first - 1][2] if first > 0 else 0,
                "body": None if body is None else tokens[body][1],
                "insert": None if body is None else source.insert(body), "left": why,
                "macro": any(opened < at < closed for opened, closed in macros)})
        elif tokens[at][0] == "word" and source.said(at) in ("static", "const") and not source.punct(at - 1, "<,"):
            # An item `static NAME: T = value;` or `const NAME: T = value;` (not a parameter of a generic list).
            item = at + 2 if source.said(at + 1) == "mut" else at + 1
            if source.kind(item) == "word" and source.punct(item + 1, ":"):
                inner, depth, value = item + 2, 0, None
                while inner < len(tokens):
                    if source.punct(inner, "([{"):
                        depth += 1
                    elif source.punct(inner, ")]}"):
                        depth -= 1
                        if depth < 0:
                            break
                    elif depth == 0 and source.punct(inner, ";"):
                        break
                    elif depth == 0 and value is None and source.punct(inner, "=") and not source.punct(inner + 1, "="):
                        value = inner
                    elif value is not None and source.punct(inner, "|") and (
                            source.punct(inner - 1, "=,([{;&") or source.said(inner - 1) in ("move", "return")):
                        found.append({"name": source.said(item), "at": tokens[inner][1], "start": tokens[at][1],
                                      "after": tokens[at - 1][2] if at > 0 else 0, "body": None, "insert": None,
                                      "left": CLOSURE, "macro": False})
                        break
                    inner += 1
        at += 1
    return found


def knocked_text(text, guard=GUARD, places=None, macros=True):
    """``text`` with ``guard`` where the body of each of its functions starts: (the text, {"functions": how
    many bodies have the statement, "macros": how many of them inside macros}, {reason: the names of the
    functions that were left}). ``places``: see ``knock``. ``macros`` false: a function inside a macro is
    left (IN_MACRO). A body that has the statement already is not given a second."""
    found = functions(text)
    reasons, chosen, extra = {}, [], []

    def leave(reason, name):
        reasons.setdefault(reason, []).append(name)

    if places is None:
        chosen = found
    else:
        encoded = text.encode("utf-8")
        plain = len(encoded) == len(text)
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        heads = [function["at"] for function in found]
        named = set()
        for place in places:
            if isinstance(place, int) and not isinstance(place, bool):
                offset = place if plain else len(encoded[:max(0, place)].decode("utf-8", "ignore"))
                index = next((index for index, function in enumerate(found) if function["body"] == offset), None)
                if index is None and 0 <= offset < len(text) and text[offset] == "{":
                    before = bisect_left(heads, offset) - 1  # a body the tokenizer did not reach: its function is the one before
                    if before >= 0 and found[before]["body"] is None and found[before]["left"] in (None, UNFOLLOWED):
                        named.add(before)
                        extra.append((offset + 1, found[before]))
                        continue
                if index is None:
                    leave(NO_FUNCTION, "offset %d" % place)
                else:
                    named.add(index)
            else:
                line, column = int(place[0]), int(place[1])
                if not 1 <= line < len(starts):
                    leave(NO_FUNCTION, "%d:%d" % (line, column))
                    continue
                written = text[starts[line - 1]:starts[line]]
                offset = starts[line - 1] + (column if plain else len(written.encode("utf-8")[:column].decode("utf-8", "ignore")))
                index = bisect_left(heads, offset)
                if index < len(found) and found[index]["after"] <= offset:
                    named.add(index)
                else:
                    leave(NO_FUNCTION, "%d:%d" % (line, column))
        for index, function in enumerate(found):
            if index in named:
                chosen.append(function)
            elif function["body"] is not None and function["left"] is None:
                leave(NOT_INDEXED, function["name"])
    inserts, taken = [], {id(function) for _, function in extra}
    for function in chosen:
        if id(function) in taken:
            continue
        if function["left"] is not None:
            leave(function["left"], function["name"])
        elif function["body"] is not None:
            inserts.append((function["insert"], function))
    counts = {"functions": 0, "macros": 0}
    for offset, function in sorted(inserts + extra, key=lambda item: item[0], reverse=True):
        if function["macro"] and not macros:
            leave(IN_MACRO, function["name"])
            continue
        if not text.startswith(guard, offset):
            text = text[:offset] + guard + text[offset:]
        counts["functions"] += 1
        counts["macros"] += function["macro"]
    return text, counts, {reason: names[::-1] if reason == IN_MACRO else names for reason, names in reasons.items()}


# ---- manifests: a file's crate, a crate's own files, what a crate reaches

def _relative(file):
    """``file`` as a path inside the tree, with forward slashes; ValueError for one that is not."""
    return common.relative(str(file) if isinstance(file, os.PathLike) else file, "a file")


def _manifest(directory):
    """The Cargo.toml of ``directory`` as tomllib reads it, or None."""
    try:
        with open(Path(directory) / "Cargo.toml", "rb") as stream:
            return tomllib.load(stream)
    except (OSError, ValueError, RecursionError):
        return None


def _package(manifest):
    package = manifest.get("package") if isinstance(manifest, dict) else None
    name = package.get("name") if isinstance(package, dict) else None
    return name if isinstance(name, str) and name else None


def _crate(top, relative):
    """The directory (relative to the tree, "." for the tree itself) of the crate the file ``relative`` is
    of: the nearest one above it whose Cargo.toml has a package; None where there is none."""
    for directory in PurePosixPath(relative).parents:
        if _package(_manifest(Path(top) / directory)):
            return directory.as_posix()
    return None


def _workspace(directory, top):
    """The manifest and the directory of the workspace the crate in ``directory`` is of: the nearest
    Cargo.toml with a ``[workspace]`` table from it upward, not above the tree; (None, None) where there is
    none."""
    top, place = os.path.realpath(top), os.path.realpath(directory)
    while True:
        manifest = _manifest(place)
        if isinstance(manifest, dict) and isinstance(manifest.get("workspace"), dict):
            return manifest, place
        parent = os.path.dirname(place)
        if place == top or parent == place:
            return None, None
        place = parent


def _edition(top, crate):
    """The edition of the crate in the directory ``crate`` of the tree, as a number; 2015 where none is said."""
    package = (_manifest(Path(top) / crate) or {}).get("package") if crate is not None else None
    edition = package.get("edition") if isinstance(package, dict) else None
    if isinstance(edition, dict) and edition.get("workspace") is True:
        shared = (_workspace(Path(top) / crate, top)[0] or {}).get("workspace", {}).get("package")
        edition = shared.get("edition") if isinstance(shared, dict) else None
    return int(edition) if isinstance(edition, str) and edition.isdigit() else 2015


def _reach(top, start):
    """What the crate in the directory ``start`` is built from: ({the resolved directory: the package's name}
    of it and of every crate it reaches through path dependencies, whether a dependency has to be fetched,
    the optional dependencies that would have to be, every feature a manifest on the way names). A directory
    without a readable package counts as something to fetch and has the name None."""
    crates, fetch, optional, asked, waiting = {}, False, [], set(), [os.path.realpath(start)]
    while waiting:
        directory = waiting.pop()
        if directory in crates:
            continue
        manifest = _manifest(directory)
        crates[directory] = _package(manifest)
        if crates[directory] is None:
            fetch = True
            continue
        features = manifest.get("features")
        for listed in features.values() if isinstance(features, dict) else ():
            asked.update(item for item in listed if isinstance(item, str)) if isinstance(listed, list) else None
        tables = [manifest, *(table for table in (manifest.get("target") or {}).values() if isinstance(table, dict))] \
            if isinstance(manifest.get("target", {}), dict) else [manifest]
        for table in tables:
            for key in ("dependencies", "build-dependencies", "build_dependencies"):
                entries = table.get(key)
                for name, entry in entries.items() if isinstance(entries, dict) else ():
                    base = directory
                    if isinstance(entry, dict) and entry.get("workspace") is True:
                        shared, base = _workspace(directory, top)
                        named = (shared or {}).get("workspace", {}).get("dependencies")
                        common = named.get(name) if isinstance(named, dict) else None
                        if common is None:
                            fetch = True
                            continue
                        if isinstance(common, dict) and isinstance(common.get("features"), list):
                            asked.update(item for item in common["features"] if isinstance(item, str))
                        entry = {**(common if isinstance(common, dict) else {"version": common}),
                                 **{field: value for field, value in entry.items() if field != "workspace"}}
                    if isinstance(entry, dict):
                        if isinstance(entry.get("features"), list):
                            asked.update(item for item in entry["features"] if isinstance(item, str))
                        if isinstance(entry.get("path"), str):
                            waiting.append(os.path.realpath(os.path.join(base, entry["path"])))
                            continue
                        if entry.get("optional") is True:
                            optional.append(name)
                            continue
                    fetch = True
    return crates, fetch, optional, asked


def _path_dependencies(manifest, directory, top, keys):
    """The directories (resolved) of the path dependencies that ``manifest``, the crate's in ``directory``,
    names in its tables ``keys`` (also below ``[target.*]``; an entry with ``workspace = true`` is read from
    the workspace's table)."""
    tables = [manifest, *(table for table in (manifest.get("target") or {}).values() if isinstance(table, dict))] \
        if isinstance(manifest.get("target", {}), dict) else [manifest]
    found = []
    for table in tables:
        for key in keys:
            entries = table.get(key)
            for name, entry in entries.items() if isinstance(entries, dict) else ():
                base = directory
                if isinstance(entry, dict) and entry.get("workspace") is True:
                    shared, base = _workspace(directory, top)
                    named = (shared or {}).get("workspace", {}).get("dependencies")
                    entry = named.get(name) if isinstance(named, dict) else None
                if isinstance(entry, dict) and isinstance(entry.get("path"), str) and base is not None:
                    found.append(os.path.realpath(os.path.join(base, entry["path"])))
    return found


def _linked(top, start):
    """The directories (resolved) of the crates of the tree that the build itself is built with, from the
    crate in ``start`` on: what a crate on the way names as a build dependency (its build script is linked
    with it), what a procedural macro's crate depends on, and what those depend on in turn. A statement in
    such a crate calls a function of the runner's, and the runner is no part of a build script or of a
    procedural macro: the build would fail at their link, with nothing that says why."""
    normal, build, macro, waiting = {}, {}, set(), [os.path.realpath(start)]
    while waiting:
        directory = waiting.pop()
        manifest = _manifest(directory)
        if directory in normal or not isinstance(manifest, dict):
            continue
        normal[directory] = _path_dependencies(manifest, directory, top, ("dependencies",))
        build[directory] = _path_dependencies(manifest, directory, top, ("build-dependencies", "build_dependencies"))
        library = manifest.get("lib")
        if isinstance(library, dict) and (library.get("proc-macro") is True or library.get("proc_macro") is True):
            macro.add(directory)
        waiting += normal[directory] + build[directory]
    linked, waiting = set(), [crate for crates in build.values() for crate in crates] \
        + [crate for directory in macro for crate in normal[directory]]
    while waiting:
        directory = waiting.pop()
        if directory not in linked:
            linked.add(directory)
            waiting += normal.get(directory, [])
    return linked


def _named(name, asked):
    """Whether a list of features names the optional dependency ``name``: by its own name, as ``dep:name``, or
    with one of its features (``name/feature``)."""
    return any(item in (name, "dep:" + name) or item.startswith(name + "/") for item in asked)


def _lock(top, path):
    """The Cargo.lock that holds for the crate in ``path`` of the tree: the nearest from it upward, or None."""
    place, top = os.path.realpath(Path(top) / path), os.path.realpath(top)
    while True:
        if os.path.isfile(os.path.join(place, "Cargo.lock")):
            return os.path.join(place, "Cargo.lock")
        parent = os.path.dirname(place)
        if place == top or parent == place:
            return None
        place = parent


# ---- what a designed file registers, read from its text

def cases(kind, text):
    """What the designed file ``text`` of ``kind`` registers, read without compiling: [{"name", "sentence",
    "line"}] in the order of the file. ``name`` is the case as a report has it (``bench_<name>``,
    ``scenario_<name>``, a test's name as its JUnit case has it), ``line`` the line of the registration (from
    one), ``sentence`` the ``//`` comment lines directly above that line, without their marks, joined by line
    breaks ("" where there is none, or where a blank line stands between; a benchmark's may hold ``claim:
    <id>`` lines, which are kept as lines). Of two registrations on one line the first has the sentence.

    A registration is a tuple ``("name", ...)`` whose name is a plain string literal and which stands
    directly in a list (``vec![...]``, ``[...]``) or in a ``push((...))`` in the body of the file's ``pub fn
    benches()`` / ``tests()`` / ``scenarios()`` at the top level of the file, outside every brace inside that
    body: a tuple inside a case's closure is none, nor is one in a comment or a string. What cannot be read
    this way is not listed, and ``check_file`` says so."""
    return _registered(kind, text)[0]


def check_file(kind, text):
    """Why the designed file ``text`` of ``kind`` is refused before any build, as sentences; [] where nothing
    was found against it. It registers nothing (no ``pub fn`` of the kind, an empty list, or a list that
    cannot be read: ``cases``); a case's name is no identifier or is registered twice; it defines ``fn
    main``; a benchmark file hands no result to ``std::hint::black_box`` (a workload whose result is dropped may
    be compiled to nothing); it starts a process (``std::process::Command``, ``libc::fork`` and the like); it
    opens a socket
    (``TcpStream``, ``TcpListener``, ``UdpSocket``, ``ToSocketAddrs``, the ``Unix`` ones, all of ``std::net`` by
    a ``*``, ``libc::socket`` and the like; the address types of ``std::net`` open nothing and pass); it names
    what is the runner's alone (the
    knockout's switch ``nanolize_knocked``, the slowdown's ``nanolize_slow_enter`` and ``nanolize_slow_leave``,
    the runner's crate), or declares foreign items of its own (``extern "C"``, ``#[no_mangle]``), one of
    which could stand in for them. What else it imports is not looked at here.

    The sentences are entries of the catalog (test_designer.feedback.static.rust.*: a test designer reads them
    as the reasons of a file refused before any build), taken when a file is checked."""
    from .. import prompts  # read when the function runs: importing the toolkit reads no catalog

    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    collector, returned, _ = KINDS[kind]
    found, public, unreadable = _registered(kind, text)
    reasons = []
    if public is None:
        reasons.append(prompts.render("test_designer.feedback.static.rust.no_collector", collector=collector, returned=returned))
    else:
        if not public:
            reasons.append(prompts.render("test_designer.feedback.static.rust.not_public", collector=collector))
        if unreadable:
            reasons.append(prompts.render("test_designer.feedback.static.rust.unreadable_list", collector=collector))
        elif not found:
            reasons.append(prompts.render("test_designer.feedback.static.rust.empty_list", collector=collector))
    names = [case["name"][len(_PREFIX[kind]):] for case in found]
    for name in dict.fromkeys(names):
        if not _NAME.fullmatch(name):
            reasons.append(prompts.render("test_designer.feedback.static.rust.invalid_case_name", name=json.dumps(name)))
        elif names.count(name) > 1:
            reasons.append(prompts.render("test_designer.feedback.static.rust.duplicate_case_name", name=name))
    source = _Source(text)
    if kind == "benchmark" and public is not None and not any(
            source.kind(index) == "word" and source.said(index) == "black_box" for index in range(len(source.tokens))):
        reasons.append(prompts.text("test_designer.feedback.static.rust.no_black_box"))
    if any(function["name"] == "main" for function in functions(text)):
        reasons.append(prompts.text("test_designer.feedback.static.rust.defines_main"))
    paths = _paths(source)
    spawning = next((path for path in paths if any(
        one == "process" and (other.startswith("Command") or other == "*")
        or one in ("libc", "nix", "unistd") and (other in _SPAWNS or other.startswith("exec"))
        for one, other in zip(path, path[1:]))), None)
    if spawning:
        reasons.append(prompts.render("test_designer.feedback.static.rust.starts_process", path="::".join(spawning)))
    socket = next((path for path in paths if any(segment in _SOCKETS for segment in path) or any(
        (one, other) == ("net", "*") or one == "libc" and other in _SOCKET_CALLS for one, other in zip(path, path[1:]))), None)
    if socket:
        reasons.append(prompts.render("test_designer.feedback.static.rust.opens_socket", path="::".join(socket)))
    tokens = source.tokens
    named = next((name for index in range(len(tokens)) for name in OWN if name in source.said(index)), None)
    if named:
        reasons.append(prompts.render("test_designer.feedback.static.rust.verifier_name", name=named))
    foreign = any(source.said(index) == "extern" and source.kind(index) == "word"
                  and (source.kind(index + 1) == "string" or source.punct(index + 1, "{") or source.said(index + 1) == "fn")
                  for index in range(len(tokens)))
    for index in range(len(tokens)):
        if source.punct(index, "#") and (source.punct(index + 1, "[") or source.punct(index + 1, "!") and source.punct(index + 2, "[")):
            opened = index + 1 if source.punct(index + 1, "[") else index + 2
            foreign = foreign or any(source.kind(inner) == "word" and source.said(inner) in _FOREIGN
                                     for inner in range(opened + 1, min(source.closing(opened), len(tokens))))
    if foreign:
        reasons.append(prompts.text("test_designer.feedback.static.rust.foreign_items"))
    return reasons


def _registered(kind, text):
    """(what ``cases`` gives; whether the function that registers is public, None where the file has none;
    whether its list holds what cannot be read as a registration)."""
    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    source = _Source(text)
    tokens, depth, place = source.tokens, 0, None
    for index, (token, start, end) in enumerate(tokens):
        if token == "punct":
            depth += (text[start:end] == "{") - (text[start:end] == "}")
        elif depth == 0 and token == "word" and text[start:end] == "fn" and source.said(index + 1) == KINDS[kind][0]:
            body = source.body(index)[0]
            if body is not None:
                place = (index, body)
                break
    if place is None:
        return [], None, False
    index, body = place
    public = any(source.said(at) == "pub" for at in range(source.head(index)[0], index))
    # The lists of the body, each by its `[` (all pushes are one): [the registrations read, how many tuples were not].
    stack, lists, at, close = [], {}, body + 1, source.closing(body)
    while at < close:
        if source.kind(at) == "punct":
            character = source.said(at)
            if character == "#" and (source.punct(at + 1, "[") or source.punct(at + 1, "!") and source.punct(at + 2, "[")):
                at = source.closing(at + 1 if source.punct(at + 1, "[") else at + 2) + 1  # an attribute
                continue
            if character == "(" and stack and not any(opened == "{" for opened, _ in stack):
                opened, where = stack[-1]
                key = where if opened == "[" and source.punct(at - 1, "[,") else \
                    "push" if opened == "(" and where == at - 1 and source.said(where - 1) == "push" else None
                if key is not None:
                    name = source.said(at + 1)
                    entry = lists.setdefault(key, [[], 0])
                    if source.kind(at + 1) == "string" and name.startswith('"') and "\\" not in name and source.punct(at + 2, ","):
                        entry[0].append((name[1:-1], tokens[at][1]))
                    else:
                        entry[1] += 1
            if character in "([{":
                stack.append((character, at))
            elif character in ")]}" and stack:
                stack.pop()
        at += 1
    read = sorted((item for registrations, _ in lists.values() for item in registrations), key=lambda item: item[1])
    unreadable = any(others and (registrations or not read) for registrations, others in lists.values())
    starts = [0]
    for line in text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    begins = [token[1] for token in tokens]

    def comment(offset):
        """Whether ``offset`` is outside every token: a ``//`` there starts a comment, and stands in no string."""
        before = bisect_right(begins, offset) - 1
        return before < 0 or tokens[before][2] <= offset

    found, last = [], None
    for name, offset in read:
        line = bisect_right(starts, offset)
        said, above = [], line - 2
        while above >= 0 and line != last:
            written = text[starts[above]:starts[above + 1]]
            if not written.strip().startswith("//") or not comment(starts[above] + len(written) - len(written.lstrip())):
                break
            said.append(re.sub(r"^//[/!]*[ \t]?", "", written.strip()))
            above -= 1
        found.append({"name": _PREFIX[kind] + name, "sentence": "\n".join(reversed(said)), "line": line})
        last = line
    return found, public, unreadable


def _paths(source):
    """Every path of the source as its segments: ``a::b::c``, each branch of a group (``a::{b, c::d}`` is
    ``a::b`` and ``a::c::d``), a glob as ``*``; a module ``process`` taken under another name ends with ``*``
    too (what is then asked of that name is not seen as the module's)."""
    tokens, found = source.tokens, []

    def colons(at):
        return source.punct(at, ":") and source.punct(at + 1, ":") and tokens[at][2] == tokens[at + 1][1]

    def walk(at, end, prefix):
        while at < end:
            if source.kind(at) != "word":
                at += 1
                continue
            path = [*prefix, source.said(at)]
            at += 1
            while path is not None and colons(at):
                if source.kind(at + 2) == "word":
                    path.append(source.said(at + 2))
                    at += 3
                elif source.punct(at + 2, "*"):
                    path.append("*")
                    at += 3
                    break
                elif source.punct(at + 2, "{"):
                    closed = source.closing(at + 2)
                    walk(at + 3, min(closed, end), tuple(path))
                    at, path = closed + 1, None
                else:
                    break
            if path is not None:
                if source.said(at) == "as" and [segment for segment in path if segment != "self"][-1:] == ["process"]:
                    path.append("*")
                found.append(tuple(path))

    walk(0, len(tokens), ())
    return found


# ---- the shell and its build

def _toml(text):
    """``text`` as a basic string of TOML."""
    escapes = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
    return '"' + "".join(escapes.get(character) or ("\\u%04x" % ord(character) if character < " " or character == "\x7f" else character)
                         for character in text) + '"'


def _rust(text):
    """``text`` as a string literal of Rust."""
    return '"' + "".join("\\" + character if character in '"\\' else "\\u{%x}" % ord(character) if character < " " else character
                         for character in text) + '"'


def _runner(directory):
    """The runner's crate at ``directory``: the verifier's source as its library. Written once: a file that
    holds its text already is not touched, so cargo compiles it once for a target directory. Gives the files
    it wrote."""
    (directory / "src").mkdir(parents=True, exist_ok=True)
    _write(directory / "Cargo.toml", "\n".join([
        "[package]", "name = " + _toml(RUNNER), 'version = "0.0.0"', 'edition = "2021"', "publish = false", "build = false", "",
        "[workspace]", ""]))
    source = (Path(__file__).with_name("assets") / "rust" / "runner.rs").read_text(encoding="utf-8")
    return [directory / "src" / "lib.rs"] if _write(directory / "src" / "lib.rs", source) else []


def _cargo_toml(package, runner, top, built_from, spec, unoptimised):
    """The shell's manifest: the runner and the crate (in ``built_from``: the tree, or its knocked copy) as
    path dependencies, the profile, and what the tree's root manifest says that cargo reads only in the
    package it builds."""
    lines = ["[package]", "name = " + _toml(package), 'version = "0.0.0"', 'edition = "2021"', "publish = false", "build = false",
             "", "[workspace]", "", "[dependencies]",
             "%s = { path = %s }" % (RUNNER, _toml(str(runner))),
             "%s = { path = %s, features = [%s]%s }" % (
                 spec["crate"], _toml(str(Path(built_from) / spec["path"])), ", ".join(_toml(item) for item in spec["features"]),
                 "" if spec.get("default-features", True) else ", default-features = false"),
             "", "[profile.release]", "opt-level = 3", "debug = false"]
    for crate in unoptimised:
        lines += ["", "[profile.release.package.%s]" % crate, "opt-level = 0"]
    return "\n".join(lines + _carried(top, built_from, spec)) + "\n"


def _carried(top, built_from, spec):
    """The lines that carry the ``[patch]`` and ``[replace]`` tables of the tree's root manifest (its
    workspace's, else the crate's own) into the shell: cargo honours them only in the package it builds, so
    without them the program would be built against other code than the project's own build. A path there
    is written from the root manifest's directory; here it is made absolute, in ``built_from``."""
    manifest, directory = _workspace(Path(top) / spec["path"], top)
    if manifest is None:
        manifest, directory = _manifest(Path(top) / spec["path"]) or {}, os.path.realpath(Path(top) / spec["path"])
    base = os.path.normpath(os.path.join(built_from, os.path.relpath(directory, os.path.realpath(top))))

    def entry(value):
        if isinstance(value, str):
            return _toml(value)
        if not isinstance(value, dict):
            return None
        fields = []
        for name, item in value.items():
            if name == "path" and isinstance(item, str):
                item = os.path.normpath(os.path.join(base, item))
            written = _toml(item) if isinstance(item, str) else str(item).lower() if isinstance(item, bool) else \
                "[%s]" % ", ".join(_toml(part) for part in item) if isinstance(item, list) and all(isinstance(part, str) for part in item) \
                else str(item) if isinstance(item, int) else None
            if written is not None:
                fields.append("%s = %s" % (_toml(name), written))
        return "{ %s }" % ", ".join(fields)

    lines = []
    tables = [("patch." + _toml(source), table) for source, table in (manifest.get("patch") or {}).items()] \
        if isinstance(manifest.get("patch"), dict) else []
    tables += [("replace", manifest["replace"])] if isinstance(manifest.get("replace"), dict) else []
    for name, table in tables:
        entries = [(key, entry(value)) for key, value in table.items()] if isinstance(table, dict) else []
        if any(written is not None for _, written in entries):
            lines += ["", "[%s]" % name, *("%s = %s" % (_toml(key), written) for key, written in entries if written is not None)]
    return lines


def _main(kind, top, files, roots, factor, names, knocked):
    """The text of a shell's main.rs for the designed ``files`` of ``kind``, and {line: index of the designed
    file whose module or list that line takes}. ``factor``: the slowdown's, which the program hands to the
    runner when it starts, as text (the runner reads the number then, so that no compiler builds anything
    for one factor); None for a program without slowed files. ``names``: for each file the names of the cases
    its text shows (``cases``), None where its list cannot be read: the runner holds the list the program
    gets against them. ``knocked``: whether files are knocked out in this build."""
    collector, returned, variant = KINDS[kind]
    paths = [str(root) for root in roots]  # as cargo is given them; the program adds its working directory, resolved
    written, lines = ["// Written by nanolize.compiled.rust for one build: the designed files as modules, and their cases."], {}
    for index, file in enumerate(files):
        lines[len(written) + 1] = index
        written.append("#[path = %s] mod designed_%d;" % (_rust(str(Path(top) / file)), index))
    written += ["fn designed(index: usize) -> Vec<(&'static str, %s::Run)> {" % RUNNER, "    match index {"]
    for index in range(len(files)):
        lines[len(written) + 1] = index
        written.append("        %d => { let cases: %s = designed_%d::%s(); cases.into_iter().map(|(name, run)| (name, %s::Run::%s(run))).collect() }"
                       % (index, returned, index, collector, RUNNER, variant))
    written += ["        _ => Vec::new(),", "    }", "}", "fn main() {",
                "    %s::main(%s::Shell {" % (RUNNER, RUNNER),
                "        kind: %s," % _rust(kind),
                "        files: &[%s]," % ", ".join(_rust(file) for file in files),
                "        roots: &[%s]," % ", ".join(_rust(path) for path in dict.fromkeys(paths)),
                "        factor: %s," % ("None" if factor is None else "Some(%s)" % _rust(repr(float(factor)))),
                "        names: &[%s]," % ", ".join("None" if listed is None else "Some(&[%s])" % ", ".join(_rust(name) for name in listed)
                                                    for listed in names),
                "        knocked: %s," % ("true" if knocked else "false"),
                "        designed,", "    })", "}"]
    return "\n".join(written) + "\n", lines


def _write(path, text):
    """The file at ``path`` holds ``text``; one that does already is not touched, so that cargo sees no change.
    Whether it was written."""
    path, data = Path(path), text.encode("utf-8")
    try:
        if path.read_bytes() == data:
            return False
    except OSError:
        pass
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        if path.exists():
            shutil.copymode(path, temporary)
        else:
            os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return True


def _later(paths, stamp):
    """Give the files ``paths``, which this call wrote, a time after the time of ``stamp`` (a file written when
    the last build of the target directory ended), where they do not have one. Cargo takes a file for changed
    only where its time is later than that of its last build, and a file system may keep times in whole
    seconds: a file written in the second of the last build would pass for the one that was built. So this
    waits until the file system's time has moved on (a second at most where it keeps seconds, nothing where it
    keeps finer times) and then gives the files the time of that moment."""
    try:
        bound = os.stat(stamp).st_mtime_ns
    except OSError:
        return  # no build yet
    early = [path for path in paths if os.path.lexists(path) and os.stat(path).st_mtime_ns <= bound]
    if not early:
        return
    probe, patience = str(stamp) + ".now", time.monotonic() + 5
    try:
        while True:
            Path(probe).write_bytes(b"")
            now = os.stat(probe).st_mtime_ns
            if now > bound or time.monotonic() > patience:
                break
            time.sleep(0.02)
    finally:
        if os.path.exists(probe):
            os.unlink(probe)
    later = now if now > bound else bound + 1_000_000_000  # a clock that stood still: a second ahead, whatever it keeps
    for path in early:
        os.utime(path, ns=(later, later))


def _sync(top, copy, out, texts, read=frozenset()):
    """Bring the kept copy of the tree at ``copy`` up to date in place: it holds what the tree holds (without
    ``.git``, without the directory ``out`` and the verifier's own directories where they are inside the tree,
    and without cargo's ``target`` directories: a directory of that name beside a Cargo.toml), but for the
    files of ``texts`` ({file: text}), which hold that text. A file is written only where its bytes differ
    from what it is to hold, so that cargo, which goes by the files' times, compiles again what changed and
    nothing else; what the tree no longer has is removed. Links are kept as links. Gives the files it wrote.

    What a build reads is compared by its bytes at every call: a Rust file, a manifest, a lock file, a file
    with a text of its own in ``texts``, and what the compiler read at the last changed build (``read``:
    paths from the tree). Any other file (data, pictures, binaries: a tree may hold hundreds of megabytes of
    them) is not read again where the tree's file has the size and the time it had when it was last copied:
    a record beside the copy (``<copy>.json``) keeps the two."""
    outside, root, written = os.path.realpath(out), os.path.realpath(top), []
    record = Path(str(copy) + ".json")
    try:
        before = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    before, kept_as = before if isinstance(before, dict) else {}, {}

    def gone(path):
        if os.path.islink(path) or not os.path.isdir(path):
            os.unlink(path)
        else:
            shutil.rmtree(path)

    for directory, names, files in os.walk(top):
        here, beside = os.path.realpath(directory), "Cargo.toml" in files
        links = [name for name in names if os.path.islink(os.path.join(directory, name))]
        names[:] = sorted(name for name in names if name not in links and not (
            name == ".git" or name == "target" and beside or os.path.join(here, name) == outside
            or name in (".nanolize-compiled", ".nanolize-checks") and here == root))
        relative = os.path.relpath(directory, top)
        place = os.path.normpath(os.path.join(copy, relative))
        if os.path.islink(place) or os.path.exists(place) and not os.path.isdir(place):
            os.unlink(place)
        os.makedirs(place, exist_ok=True)
        held = set(names)
        for name in sorted([*files, *links]):
            source, kept = os.path.join(directory, name), os.path.join(place, name)
            if os.path.islink(source):
                held.add(name)
                if not (os.path.islink(kept) and os.readlink(kept) == os.readlink(source)):
                    if os.path.lexists(kept):
                        gone(kept)
                    os.symlink(os.readlink(source), kept)
                continue
            if not os.path.isfile(source):
                continue  # a socket, a pipe: nothing a build reads
            held.add(name)
            path = Path(relative, name).as_posix()
            text, status = texts.get(path), os.stat(source)
            if text is None and not name.endswith((".rs", ".toml", ".lock")) and path not in read:
                # No source of a build as far as anyone knows: the tree's file is read only where it is another.
                kept_as[path] = [status.st_size, status.st_mtime_ns]
                if before.get(path) == kept_as[path] and os.path.isfile(kept) and not os.path.islink(kept) \
                        and os.path.getsize(kept) == status.st_size:
                    continue
            wanted = Path(source).read_bytes() if text is None else text.encode("utf-8")
            if os.path.islink(kept) or os.path.isdir(kept):
                gone(kept)
            try:
                same = os.path.getsize(kept) == len(wanted) and Path(kept).read_bytes() == wanted
            except OSError:
                same = False
            if not same:
                # Through a file beside it: the copy's file may be one that cannot be written (the tree's mode).
                descriptor, temporary = tempfile.mkstemp(dir=place, prefix=".nanolize-")
                try:
                    with os.fdopen(descriptor, "wb") as stream:
                        stream.write(wanted)
                    shutil.copymode(source, temporary)
                    os.replace(temporary, kept)
                except BaseException:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                    raise
                written.append(kept)
            elif stat.S_IMODE(os.stat(kept).st_mode) != stat.S_IMODE(os.stat(source).st_mode):
                shutil.copymode(source, kept)  # the same bytes under another mode: the mode alone, which is no change to cargo
        for name in os.listdir(place):
            if name not in held:
                gone(os.path.join(place, name))
    common.write_json(record, kept_as)
    return written


def _capped(environment):
    """The variable that adds ``--cap-lints allow`` to the flags rustc is given: to the flags ``environment``
    has in a variable (``CARGO_ENCODED_RUSTFLAGS``, ``RUSTFLAGS``, ``CARGO_BUILD_RUSTFLAGS``, as cargo ranks
    them), else in ``RUSTFLAGS``. (The tree's own cargo configuration is not read by a build, so it has no
    flags to keep. Flags that only a target's variable or the machine's own cargo configuration names are
    put out of force by this in a changed build.)"""
    encoded = environment.get("CARGO_ENCODED_RUSTFLAGS")
    if encoded is not None:
        return {"CARGO_ENCODED_RUSTFLAGS": "\x1f".join([*([encoded] if encoded else []), "--cap-lints", "allow"])}
    # Cargo takes the flags of one place alone: RUSTFLAGS before CARGO_BUILD_RUSTFLAGS. The second's are taken
    # along, so that a changed build has the flags a plain one has.
    given = environment.get("RUSTFLAGS")
    return {"RUSTFLAGS": ((environment.get("CARGO_BUILD_RUSTFLAGS") or "" if given is None else given) + " --cap-lints allow").strip()}


def _places(log, top, copy, shell, files, lines, kind):
    """The compiler's errors in cargo's output ``log`` (``--message-format short``: ``file:line:column: error[E..]:
    message``, also where the line is indented) as places, at most MAX_PLACES. A file of the tree or of its
    knocked copy is named from the tree; an error where the shell takes a designed file's list is that file's;
    an error in another file of the verifier's (the shell, the runner) is no place, and a file elsewhere is
    named by its name alone. A word names the tree as ``<root>`` and any other absolute path by its last part."""
    bases = [os.path.realpath(base) for base in (copy, top)]
    own = os.path.realpath(Path(shell).parent.parent.parent)  # the build directory: nothing an author wrote, but the copy
    main = os.path.realpath(Path(shell) / "src" / "main.rs")
    found = []
    for match in _ERROR.finditer(log):
        if len(found) >= MAX_PLACES:
            break
        printed, line, word = match["file"], int(match["line"]), match["word"].strip()
        # Cargo names a file of the package it builds from that package's directory, any other by its whole path.
        real = os.path.realpath(next((path for path in (os.path.join(shell, printed), os.path.join(top, printed))
                                      if os.path.exists(path)), os.path.join(shell, printed)))
        for path in sorted({str(copy), bases[0], str(top), bases[1]}, key=len, reverse=True):
            word = word.replace(path, "<root>")
        word = _ABSOLUTE.sub("", word)
        file = os.path.basename(printed)
        if real == main and line in lines:
            # Where the program takes a designed file's list: what is wrong is that file's.
            file = files[lines[line]]
            collector, returned, _ = KINDS[kind]
            try:
                written = (Path(top) / file).read_text(encoding="utf-8", errors="replace")
            except OSError:
                written = ""
            defined = re.search(r"^.*\bfn\s+%s\b" % collector, written, re.M)
            line = written.count("\n", 0, defined.start()) + 1 if defined else 1
            word = "the file must define `pub fn %s() -> %s`: %s" % (collector, returned, word)
        elif real == bases[0] or real.startswith(bases[0] + os.sep):
            file = os.path.relpath(real, bases[0]).replace(os.sep, "/")
        elif real == own or real.startswith(own + os.sep):
            continue
        elif real == bases[1] or real.startswith(bases[1] + os.sep):
            file = os.path.relpath(real, bases[1]).replace(os.sep, "/")
        found.append({"file": file, "line": line, "word": common.tellable(word)})  # one line, no control character, bounded
    return found
