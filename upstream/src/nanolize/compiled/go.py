# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Go toolkit of the compiled generators: a build shell, the verifier's runners, a slowdown and
a knockout by file.

**Who calls.** The job's own process calls ``build`` before a run, outside the run's time, and
then runs the program it returns as a check: ``[program, "--report", path, ...]`` in the tree. A
build is incremental in ``out``: the job gives one ``out`` to a tree, and each call keeps what
belongs to it in a directory of its own there (named by the kind, the files and the arm), beside
the build cache all calls share, so the programs of several designed files stand side by side.
Every program a build starts (``go``, the verifier's own helper programs) is started through
``execute`` (the job's confined runner; without one, a plain process with a limit of processes
and the time limit). A Go program is linked statically: it needs nothing in its environment
(the result's ``env`` is empty) and writes nothing but its report.

**The shell.** A tree is a Go module (``{"module": <its path in go.mod>, "path": <its directory in
the tree>}``; ``default_shell`` reads it from ``go.mod``). ``build`` makes a small module of the
verifier's outside the tree's sources, below the directory the caller gives: it requires the
tree's module and replaces it by the tree's directory, so nothing of the tree is written and the
tree's own packages are compiled as its own build compiles them. Go honours ``replace`` and
``exclude`` directives only in the module that is built, which here is the shell: the tree's
are carried over (a path made absolute), and so are the modules a workspace file of the tree
names, so the program is built against the code the project builds against. The tree's
``go.sum`` is taken over, so the modules the tree needs are the ones it pinned; they come from
the module cache or the proxy the environment names, as in the tree's own build. A ``vendor``
directory of the tree is not used (Go reads one only for the module that is built).

**What a designed file is.** Its first line is ``//go:build nanolize``: the verifier's shell
sets that tag, and the project's own ``go build ./...``, ``go vet ./...`` and ``go test ./...``
pass the file over where it is committed in the project's tree.

- A benchmark file (``bench_<stem>.go``) and a scenario file (``scenario_<stem>.go``) are each a
  package of their own, of any name but ``main``, that imports the verifier's package
  ``nanolize`` under its own name and registers its cases from an ``init`` function:
  ``nanolize.Bench("parse", func() { ... })`` (a workload: it asserts nothing; the report calls
  it ``bench_parse``) and ``nanolize.Scenario("urn", func() string { ... })`` (it gives inputs
  and returns a text; ``scenario_urn``). A name is an identifier, written as a string literal.
  What should not be timed is built in ``init`` or in a package variable.
- A test file is Go's own (``<stem>_test.go``, any package name, its own ``TestMain`` allowed).
  Its cases are its top-level ``Test`` functions; a case passed when its process ended with
  success and Go's own line said that the test passed.

The ``//`` comment directly above a registration or a test function is its sentence (``cases``).
Each designed file is a package of its own in the shell, under a name of the verifier's, so two
files never share a name and a file's own name means nothing to the build (Go reads a name such
as ``bench_windows.go`` as a constraint).

**The programs.** One program a build, with the options every compiled runner takes:
``<program> --report <path> [--calls <json>] [--only a,b] [--case name]``, exit 0 when
everything ran (a test: every case passed), 1 otherwise. The benchmark program writes
``benchmark_runner.py``'s report and the scenario program ``scenario_runner.py``'s (each case in
a process of its own: ``returned`` is the text the function gave back, or ``raised`` says how
the process ended: ``panic`` with the panic's text, ``exit`` with its status, ``signal``). The
test program is a small program of the verifier's that starts the compiled test binary once for
every test the verifier read in the file's text (``cases``; nothing a binary prints makes a
case) and writes one JUnit file (``classname`` the designed file, ``name`` the test), so a case
that dies ends itself alone. A test or scenario case is the head of a process group that is
ended with it, or when it takes longer than ``--case-seconds``. The working directory of every
case is the directory the program is started in (the tree).

**Slowdown.** By file, as the knockout is: ``build(slow=[files], factor=1.0)`` puts one statement
where every function body of those files starts, a deferred call into a small package of the
verifier's that the build is given beside the tree's own (both as an overlay: the tree is not
written). The first function of the slowed files that is entered takes the time; one entered
below it does nothing else; when the first is left, the time that passed is spent again
``factor`` times by working (bounded by the processor time the process used where more than a
millisecond passed, so a function that only waits is not slowed). The slowed code takes
``1 + factor`` times its time, a generic function as any other, and a leaf is told from its
neighbours in the same package. The mark itself costs a small function its place in its caller
(a function with a deferred call is not built in), whatever the factor: so the unslowed arms
of a comparison are built with ``factor=0``, which marks every function and spends nothing, and
the arms differ by the factor alone. ``units`` names the files of a leaf that hold a function
body the statement can be put into.

What the statements decided is counted, for a reader that wants to know what the slowdown did
and not what a clock made of it: a program that is started with ``NANOLIZE_SLOW_COUNTS`` naming
a file keeps its counts in that file (``slow_counts`` reads them, the common layer's: the outermost calls whose time
was taken, the calls below them that were passed over, the nanoseconds that were counted and the
nanoseconds it set out to spend again, and more). They are the same on every machine. Times are
not: two programs that differ in more than the factor differ in where the compiler put their
code, which on some processors is a factor of two for the same loop, in either direction.

The older tool stays: ``build(unoptimised=[packages])`` compiles whole packages without
optimisation and without inlining (``-gcflags=<package>=-N -l``); it tells no leaf from its
neighbours in a package and does not reach generic functions (``unoptimisable``).

**Knockout.** By file: a statement is put where every function body of the file starts, which
ends the process with status 86 once ``NANOLIZE_ARMED`` is set in the process's environment (it
does not panic: a ``recover`` of the project would take that for an error of its own). The
verifier's side sets the variable when initialisation is over: a scenario's process right
before its function is called; a test binary in an ``init`` of a file the verifier adds to the
test package, and only in a process that runs a case. That file's name sorts after the name the
verifier gives the designed file, and the Go tool presents a package's files by name, so it
runs after every package the tests import and after the designed file's own ``init``
functions, and before any test. The bodies are found by Go's own parser, in
a small program of the verifier's that is built once into the build directory.
``build(knock=[...])`` leaves the tree as it is (the knocked copies are given to the build as an
overlay); ``knock`` rewrites the files of an export in place. A file that uses cgo, an assembly
file and a function marked ``//go:nosplit`` are left and named.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from . import common

NAME = "go"
ARMED = "NANOLIZE_ARMED"  # in a process's environment: a knocked-out function panics when it is entered
KNOCKED = "nanolize: knocked out"  # what such a function writes to standard error before it ends the process
KNOCKED_STATUS = 86  # the status it ends the process with (every compiled toolkit's)
RUNNING = "NANOLIZE_CASE"  # in a test binary's environment: this process runs a case (the test program sets it)
KINDS = ("test", "scenario", "benchmark")
SLOW_COUNTS = common.SLOW_COUNTS  # in a program's environment: the file its slowdown keeps its counts in
SLOW_COUNTED = common.SLOW_COUNTED  # the counts by name, in the file's order (the common layer's words say what each is)
TAG = "nanolize"  # the build tag of a designed file: the shell sets it, the project's own build does not
CONSTRAINT = "//go:build " + TAG
PROGRAMS = ("go",)
MAX_PLACES = common.MAX_PLACES  # compiler places a build's result names
MAX_WORD = common.MAX_WORD  # characters of the compiler's word at one place
LOG_TAIL = common.TAIL  # characters kept of a build's output (its end)
MAX_NAME = 180  # characters of a registered name (a reader takes a report's names up to 200 with their prefix)
BUILD_SECONDS = 1800  # a build's limit where the caller names none
MIN_VERSION = (1, 21)  # the Go language version the verifier's own sources need
ASSETS = Path(__file__).with_name("assets") / "go"
_MODULE = re.compile(r"^\s*module\s+(\"[^\"]+\"|\S+)", re.M)
_VERSION = re.compile(r"^\s*go\s+(\d+)\.(\d+)", re.M)
_PACKAGE = re.compile(r"^[ \t]*package[ \t]+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_PATH = re.compile(r"^[A-Za-z0-9._~/\-]+$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# A compiler's line for one place: the file, the line, a column where it gives one, and its word.
_PLACE = re.compile(r"^[ \t]*(?P<file>[^\s:][^:\n]*\.go):(?P<line>\d+)(?::\d+)?: (?P<word>.+)$", re.M)
_ABSOLUTE = re.compile(r"(?<![\w.])/(?:[^\s/:()\"']+/)+([^\s/:()\"']*)")  # an absolute path in a compiler's word
# A module path that says its major version: example.com/m/v2 (2 and above), gopkg.in/m.v3 (any).
_MAJOR = re.compile(r"(?:/v([2-9]\d*|1\d+)|^gopkg\.in/.*\.v(\d+))$")
# A function with a body that takes type parameters, or a method of a type that does: func Name[T any](...) {.
_GENERIC = re.compile(r"^func[ \t]+(?:\([^)]*\[[^)]*\)[ \t]*\w+|\w+[ \t]*\[)", re.M)
_FUNCTION = re.compile(r"^func\b", re.M)
_REGISTERED = {"benchmark": ("Bench", "bench_"), "scenario": ("Scenario", "scenario_")}
# A top-level test as Go's testing takes it: Test, then no lower-case letter, and one parameter of *testing.T.
_TEST = re.compile(r"^func[ \t]+(Test(?:[^a-z\W]\w*)?)[ \t]*\([ \t]*\w+[ \t]+\*[ \t]*testing[ \t]*\.[ \t]*T[ \t]*\)", re.M)
# Packages whose import means a socket; net/url, net/netip, net/mail and net/textproto only read and write texts.
_SOCKETS = re.compile(r"^(net|net/http(/.*)?|net/rpc(/.*)?|net/smtp)$")
_IMPORT = re.compile(r"^[ \t]*import\b", re.M)
# What a file of a tree names when it reaches for the verifier's machinery (reach).
_REACH = (
    ("the verifier's package nanolize", re.compile(r'"nanolize(?:/[^"]*)?"')),
    ("the slowdown's package nanolizeslow", re.compile(r"\bnanolizeslow\b|internal/nanolizeslow")),
    ("the knockout's switch NANOLIZE_ARMED", re.compile(r"NANOLIZE_ARMED")),
    ("the test program's mark NANOLIZE_CASE", re.compile(r"NANOLIZE_CASE")),
    ("the scenario program's descriptor NANOLIZE_RETURNED_FD", re.compile(r"NANOLIZE_RETURNED_FD")),
    ("the slowdown's counts NANOLIZE_SLOW_COUNTS", re.compile(r"NANOLIZE_SLOW_COUNTS")),
    ("the build tag nanolize", re.compile(r"^//go:build\b.*\bnanolize\b|^// \+build\b.*\bnanolize\b", re.M)),
    ("the build directory .nanolize-compiled", re.compile(r"\.nanolize-compiled")),
)
_REACH_BUILD = (
    ("a module nanolize", re.compile(r"^\s*(?:module|require|replace)?\s*\(?\s*nanolize(?:/\S*)?(?:\s|$)", re.M)),
    ("the build directory .nanolize-compiled", re.compile(r"\.nanolize-compiled")),
)


# ---- what is there ---------------------------------------------------------------------------

def available(env=None):
    """Which of the programs the toolkit starts are on PATH (the environment's, or this
    process's): ``{"ok", "programs": {name: path}, "missing": [name]}``."""
    path = (os.environ if env is None else env).get("PATH", "")
    found = {name: shutil.which(name, path=path) for name in PROGRAMS}
    return {"ok": all(found.values()), "programs": {name: place for name, place in found.items() if place},
            "missing": sorted(name for name, place in found.items() if not place)}


def _module(directory):
    """(module path, (major, minor) of its ``go`` line or None) of the ``go.mod`` in ``directory``,
    or None where there is none that names a module."""
    try:
        text = (Path(directory) / "go.mod").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = re.sub(r"//[^\n]*", "", text)
    named = _MODULE.search(text)
    if named is None:
        return None
    version = _VERSION.search(text)
    return named.group(1).strip('"'), (int(version.group(1)), int(version.group(2))) if version else None


def default_shell(tree):
    """The shell of a tree whose root is a Go module, from its ``go.mod``; None where it has none."""
    found = _module(tree)
    return None if found is None else {"module": found[0], "path": "."}


def check_shell(spec):
    """``spec`` normalized (``{"module", "path"}``); ValueError says what is wrong with it."""
    if not isinstance(spec, dict):
        raise ValueError("The Go build shell must be an object with module and path")
    unknown = sorted(set(spec) - {"module", "path"})
    if unknown:
        raise ValueError("The Go build shell has fields it does not know: " + ", ".join(unknown))
    module, path = spec.get("module"), spec.get("path", ".")
    if not isinstance(module, str) or not module or not _PATH.match(module) or module.startswith(("/", ".", "-")):
        raise ValueError("The Go build shell's module must be the module path of the tree's go.mod")
    if not isinstance(path, str) or not path:
        raise ValueError("The Go build shell's path must be the module's directory in the tree ('.' for its root)")
    parts = Path(path).parts
    if Path(path).is_absolute() or ".." in parts:
        raise ValueError("The Go build shell's path must lie inside the tree: " + path)
    return {"module": module, "path": Path(path).as_posix() if parts else "."}


def check_tree(tree, spec):
    """What only the tree shows of the normalized shell ``spec``: ValueError where its directory
    holds no ``go.mod``, or that file names another module."""
    found = _module(Path(tree) / spec["path"])
    if found is None:
        raise ValueError("the directory %r of the tree has no go.mod that names a module" % spec["path"])
    if found[0] != spec["module"]:
        raise ValueError("the go.mod in %r names the module %s, not %s" % (spec["path"], found[0], spec["module"]))


def _go_files(directory):
    """The Go files of one directory that are no tests: what a package there is made of."""
    try:
        return sorted(entry.name for entry in Path(directory).iterdir()
                      if entry.is_file() and entry.name.endswith(".go") and not entry.name.endswith("_test.go"))
    except OSError:
        return []


def _package(root, directory):
    """The path of ``directory`` below the module's ``root`` where the go command takes it as a
    package of that module, else None: not outside the module, not in a module of its own below
    it, not under ``testdata`` or ``vendor`` or a directory whose name begins with ``_`` or
    ``.`` (the go command passes those over)."""
    try:
        inside = Path(directory).relative_to(root)
    except ValueError:
        return None
    if any(part in ("testdata", "vendor") or part.startswith(("_", ".")) for part in inside.parts):
        return None
    for depth in range(len(inside.parts), 0, -1):
        if (Path(root).joinpath(*inside.parts[:depth]) / "go.mod").is_file():
            return None
    return inside


def _all_generic(directory, names):
    """Whether the package made of the files ``names`` in ``directory`` has functions and every
    one of them takes type parameters (or is a method of a type that does): Go compiles such a
    function where it is called with its types, so compiling the package without optimisation
    changes nothing of it."""
    generic = plain = 0
    for name in names:
        try:
            view = _view((Path(directory) / name).read_text(encoding="utf-8", errors="replace"))[0]
        except OSError:
            return False
        every = len(_FUNCTION.findall(view))
        some = len(_GENERIC.findall(view))
        generic, plain = generic + some, plain + every - some
    return generic > 0 and plain == 0


def _holds_a_body(view):
    """Whether a Go file (its code alone, _view) holds a function with a body: a declaration or a
    function literal, not only declarations without one (a function written in assembly)."""
    chunks = re.split(r"^(?=(?:func|var|type|const|import|package)\b)", view, flags=re.M)
    return any("{" in chunk for chunk in chunks if re.match(r"func\b", chunk) or re.search(r"\bfunc[ \t]*[\[(]", chunk))


def units(tree, spec, files, *, execute=None):
    """Of a leaf's own ``files`` (relative to ``tree``): ``{"slow": [file], "knock": [file],
    "unslowable": [file], "reasons": {file: reason}}``. ``slow`` are the Go files that hold a
    function body the slowdown's statement can be put into; ``unslowable`` the leaf's other
    source files, each with its reason: ``assembly`` (no body to mark), ``cgo`` (its functions
    are reached from C as well, and are left), ``no function body`` (declarations only), ``no
    package of the shell's module`` (outside it, a module of its own, ``testdata``, ``vendor``,
    a name that begins with ``_`` or ``.``: the verifier's package cannot be reached from
    there). ``knock`` is every Go file of the leaf that is no test and is there. A test file
    and a file that is not there are in none of them. The answer is read from the tree's files
    (the build's own parser decides in the end: its ``slowed``); no program is started, and
    ``execute`` is taken only so that every toolkit is called alike."""
    spec, tree = check_shell(spec), Path(tree)
    root = (tree / spec["path"]).resolve()
    own = sorted({Path(name).as_posix() for name in files if isinstance(name, str)})
    code = [name for name in own if name.endswith(".go") and not name.endswith("_test.go") and (tree / name).is_file()]
    slow, reasons = [], {name: "assembly" for name in own if name.endswith((".s", ".S")) and (tree / name).is_file()}
    for name in code:
        path = (tree / name).resolve()
        if _package(root, path.parent) is None:
            reasons[name] = "no package of the shell's module"
            continue
        try:
            view, strings = _view(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            reasons[name] = "it cannot be read"
            continue
        if "C" in _imports(view, strings):
            reasons[name] = "cgo"
        elif not _holds_a_body(view):
            reasons[name] = "no function body"
        else:
            slow.append(name)
    return {"slow": slow, "knock": code, "unslowable": sorted(reasons), "reasons": reasons}


def unoptimisable(tree, spec, files):
    """The packages (import paths) that ``build(unoptimised=...)`` can compile without
    optimisation for a leaf alone: those whose Go files that are no tests are all among ``files``,
    that are packages of the shell's module, and whose functions are not all generic (Go compiles
    a generic function where it is called with its types: _all_generic)."""
    spec, tree = check_shell(spec), Path(tree)
    root = (tree / spec["path"]).resolve()
    by_directory = {}
    for name in sorted({Path(name).as_posix() for name in files if isinstance(name, str)}):
        if name.endswith(".go") and not name.endswith("_test.go") and (tree / name).is_file():
            by_directory.setdefault((tree / name).resolve().parent, []).append(Path(name).name)
    found = []
    for directory, names in sorted(by_directory.items()):
        inside = _package(root, directory)
        if inside is not None and sorted(names) == _go_files(directory) and not _all_generic(directory, sorted(names)):
            found.append(spec["module"] + ("/" + inside.as_posix() if inside.parts else ""))
    return sorted(found)


# ---- what a designed file says, read from its text -------------------------------------------

def _view(text):
    """``text`` as its code alone: comments and the insides of string and rune literals are
    blanks (every offset and every line stays where it was), and the string literals with their
    places: ``(view, [(start, end, value or None)])``, ``start`` and ``end`` around the quotes,
    the value of a literal without an escape (None for one with)."""
    out, strings, index, size = list(text), [], 0, len(text)

    def blank(start, end):
        for place in range(start, min(end, size)):
            if out[place] != "\n":
                out[place] = " "
    while index < size:
        char = text[index]
        if text.startswith("//", index):
            end = text.find("\n", index)
            end = size if end < 0 else end
            blank(index, end)
            index = end
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            end = size if end < 0 else end + 2
            blank(index, end)
            index = end
        elif char == "`":
            end = text.find("`", index + 1)
            end = size if end < 0 else end + 1
            strings.append((index, end, text[index + 1:end - 1]))
            blank(index + 1, end - 1)
            index = end
        elif char in "\"'":
            end, escaped = index + 1, False
            while end < size and text[end] != char and text[end] != "\n":
                if text[end] == "\\":
                    escaped, end = True, end + 1
                end += 1
            end = min(end + 1, size)
            if char == '"':
                strings.append((index, end, None if escaped else text[index + 1:end - 1]))
            blank(index + 1, end - 1)
            index = end
        else:
            index += 1
    return "".join(out), strings


def _sentence(lines, number):
    """The ``//`` comment directly above line ``number`` (1-based): its lines without their marks,
    one below the other; the empty text where the line above is no such comment. A line that
    constrains the build is no sentence."""
    found, at = [], number - 2
    while at >= 0 and lines[at].strip().startswith("//") and not lines[at].strip().startswith("//go:"):
        said = lines[at].strip()[2:]
        found.append(said[1:] if said.startswith(" ") else said)
        at -= 1
    return "\n".join(reversed(found))


def _registrations(kind, text):
    """What ``text`` registers of ``kind``: ``([(name or None, line)], view, strings)``; the name
    as the file writes it, None where it is no plain string literal."""
    view, strings = _view(text)
    line = lambda offset: text.count("\n", 0, offset) + 1
    if kind == "test":
        return [(match.group(1), line(match.start())) for match in _TEST.finditer(view)], view, strings
    literal = {start: value for start, _, value in strings}
    found = []
    for match in re.finditer(r"\bnanolize[ \t]*\.[ \t]*%s[ \t\n]*\(" % _REGISTERED[kind][0], view):
        at = match.end()
        while at < len(view) and view[at] in " \t\n":
            at += 1
        found.append((literal.get(at), line(match.start())))
    return found, view, strings


def cases(kind, text):
    """What a designed file of ``kind`` registers, read from its text without compiling:
    ``[{"name", "sentence", "line"}]`` in the order of the file. ``name`` is the name a report
    has (``bench_<name>``, ``scenario_<name>``, a test function's name), ``line`` where it is
    registered, ``sentence`` the ``//`` comment directly above it (its lines one below the other;
    a benchmark's may hold ``claim: <id>`` lines). A registration whose name is no plain string
    literal cannot be read and is not listed (``check_file`` says so)."""
    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    lines = text.splitlines()
    prefix = "" if kind == "test" else _REGISTERED[kind][1]
    return [{"name": prefix + name, "sentence": _sentence(lines, line), "line": line}
            for name, line in _registrations(kind, text)[0] if name is not None]


def _imports(view, strings):
    """The import paths of a file, from its import declarations."""
    found = []
    for match in _IMPORT.finditer(view):
        at = match.end()
        while at < len(view) and view[at] in " \t":
            at += 1
        end = view.find(")", at) if at < len(view) and view[at] == "(" else view.find("\n", at)
        end = len(view) if end < 0 else end
        found += [value for start, _, value in strings if at <= start < end and value is not None]
    return found


def check_file(kind, text):
    """Why a designed file of ``kind`` is refused before any build, as sentences; none where
    nothing is held against it. Held against it: a first line that is not the build constraint
    (the project's own build would compile the file); a package ``main`` or a function ``main``;
    no registration, a name that is no plain string literal, no identifier or twice in the file;
    starting a process; opening a socket; naming the knockout's switch or clearing the
    environment that holds it. What else it imports is not looked at here.

    The sentences are entries of the prompt catalog (test_designer.feedback.static.go.*): a test designer
    reads them after the code of a refusal before any build. The catalog is read here, when a file is
    checked, and not when the toolkit is imported."""
    from .. import prompts

    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    reasons = []
    if text.split("\n", 1)[0].strip() != CONSTRAINT:
        reasons.append(prompts.render("test_designer.feedback.static.go.first_line", constraint=CONSTRAINT))
    registered, view, strings = _registrations(kind, text)
    package = _PACKAGE.search(view)
    if package is None:
        reasons.append(prompts.text("test_designer.feedback.static.go.no_package"))
    elif package.group(1) == "main":
        reasons.append(prompts.text("test_designer.feedback.static.go.package_main"))
    if re.search(r"^func[ \t]+main[ \t]*\(", view, re.M):
        reasons.append(prompts.text("test_designer.feedback.static.go.function_main"))
    if not registered:
        if kind == "benchmark":
            reasons.append(prompts.text("test_designer.feedback.static.go.no_benchmark"))
        elif kind == "scenario":
            reasons.append(prompts.text("test_designer.feedback.static.go.no_scenario"))
        else:
            reasons.append(prompts.text("test_designer.feedback.static.go.no_test"))
    names = [name for name, _ in registered]
    if any(name is None for name in names):
        reasons.append(prompts.text("test_designer.feedback.static.go.name_not_literal"))
    for name in sorted({name for name in names if name is not None}):
        if not _NAME.match(name) or len(name) > MAX_NAME:
            reasons.append(prompts.render("test_designer.feedback.static.go.name_no_identifier",
                                          name=repr(name), limit=str(MAX_NAME)))
        elif names.count(name) > 1:
            reasons.append(prompts.render("test_designer.feedback.static.go.name_twice", name=repr(name)))
    imported = _imports(view, strings)
    if "os/exec" in imported or re.search(r"\b(os[ \t]*\.[ \t]*StartProcess|syscall[ \t]*\.[ \t]*(ForkExec|Exec|StartProcess))\b", view):
        reasons.append(prompts.text("test_designer.feedback.static.go.starts_process"))
    sockets = sorted({path for path in imported if _SOCKETS.match(path)})
    if sockets:
        reasons.append(prompts.render("test_designer.feedback.static.go.opens_socket", imports=", ".join(sockets)))
    elif re.search(r"\bsyscall[ \t]*\.[ \t]*(Socket|Connect|Bind)\b", view):
        reasons.append(prompts.text("test_designer.feedback.static.go.opens_socket.syscall"))
    if ARMED in text or re.search(r"\b(os|syscall)[ \t]*\.[ \t]*Clearenv\b", view):
        reasons.append(prompts.render("test_designer.feedback.static.go.names_switch", switch=ARMED))
    return reasons


def reach(text, build_file=False):
    """Why a file of a tree is one that reaches for the verifier's machinery: a list of what it
    names, [] for a file that names none of it. ``text`` is the file's text: a Go file, or with
    ``build_file`` a ``go.mod`` or ``go.work``. A candidate's file that does is a fault of the
    candidate: code under the verifier's build tag is compiled in the verifier's build alone, a
    file that reads the knockout's switch can tell a knocked run from another, and one that
    names the verifier's packages can stand in their place. A designed file names the package
    and the tag by its form; this is asked of the tree's other files."""
    return [what for what, pattern in (_REACH_BUILD if build_file else _REACH) if pattern.search(text)]


# ---- running a program -----------------------------------------------------------------------

def _environment(env, out):
    """The environment of the toolkit's ``go`` calls: the caller's (or this process's), with the
    build cache inside the build directory unless the caller names one (a check's home may not be
    writable), the go command's temporary directory there too (``build`` empties it), the
    toolchain that is installed and no other, no workspace file of a directory above (the tree's
    own is carried into the shell: _go_mod), and no version control stamp (the shell is no
    repository)."""
    found = dict(os.environ if env is None else env)
    found.setdefault("GOCACHE", str(Path(out) / "go-cache"))
    found["GOTMPDIR"] = str(Path(out) / "go-tmp")  # the go command's work directories: a build that is ended leaves one
    found.setdefault("GOTOOLCHAIN", "local")
    found["GOWORK"] = "off"
    flags = [flag for flag in found.get("GOFLAGS", "").split() if not flag.startswith(("-mod=", "-buildvcs="))]
    found["GOFLAGS"] = " ".join([*flags, "-mod=mod", "-buildvcs=false"])
    return found


@contextlib.contextmanager
def _temporary(environment):
    """The go command's temporary directory (the environment's ``GOTMPDIR``, below the build
    directory) for the time of the toolkit's calls: made before, and gone after with what a go
    command that was ended left in it."""
    directory = Path(environment["GOTMPDIR"])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _executor(execute):
    """The runner of the toolkit's programs: the caller's, else the compiled generators' common
    one (a plain process under a limit of processes, its session ended with it)."""
    return execute if execute is not None else common.execute


def _said(done):
    return (done.get("stdout") or "") + (done.get("stderr") or "")


def _tool(name, out, env, timeout, run):
    """The verifier's own Go program ``name`` (its source is under the assets), built once into
    the build directory ``out``: its path, or None with what the build said. It is put in its
    place whole, so that two builds that need it at once both find a program."""
    target = Path(out) / "tools" / name
    if target.is_file():
        return target, ""
    source = Path(out) / "tools" / ("%s-source-%d" % (name, os.getpid()))
    shutil.rmtree(source, ignore_errors=True)
    shutil.copytree(ASSETS / name, source)
    made = source / name
    done = run(["go", "build", "-o", str(made), "."], cwd=str(source), env=env, timeout=timeout)
    if done["status"] == "passed" and made.is_file():
        os.replace(made, target)
    shutil.rmtree(source, ignore_errors=True)
    return (target if target.is_file() else None), _said(done)


def _places(output, copies, tree, shell):
    """The compiler's places in ``output``: ``[{"file", "line", "word"}]``, at most MAX_PLACES. A
    file of the shell that is a copy of a designed file is named as the designed file, a file of
    the tree relative to the tree; a place in another file of the shell (the verifier's own) is
    no place an author or a designer could act on and is left out. A word names no path of the
    machine: the tree is ``<root>``, any other absolute path its last part."""
    tree, shell, found = Path(tree).resolve(), Path(shell).resolve(), []

    def word(text):
        text = text.strip().replace(str(tree), "<root>")
        return _ABSOLUTE.sub(lambda match: match.group(1) or "/", text)[:MAX_WORD]
    for match in _PLACE.finditer(output):
        written = match.group("file")
        path = Path(written)
        path = (path if path.is_absolute() else shell / path)
        try:
            path = path.resolve()
        except OSError:
            pass
        if str(path) in copies:
            name = copies[str(path)]
        else:
            try:
                name = path.relative_to(tree).as_posix()
            except ValueError:
                name = None
            if name is None or shell == path or shell in path.parents:
                if shell == path or shell in path.parents:
                    continue
                name = Path(written).name
        place = {"file": name, "line": int(match.group("line")), "word": word(match.group("word"))}
        if place not in found:
            found.append(place)
        if len(found) >= MAX_PLACES:
            break
    return found


# ---- the build -------------------------------------------------------------------------------

def _result(status, started, output="", **more):
    return {"status": status, "program": None, "seconds": round(time.monotonic() - started, 3),
            "log_tail": output[-LOG_TAIL:], "places": [], "slowed": [], "knocked": [], "unoptimised": [], "env": {}, **more}


def _required(module):
    """The version the shell requires the tree's module at. The go command wants it to agree with
    the major version a module path names (``example.com/m/v2``, ``gopkg.in/m.v3``); the tree's
    directory stands for the module whatever the number says."""
    major = _MAJOR.search(module)
    return "v%s.0.0" % (major.group(1) or major.group(2)) if major else "v0.0.0"


def _directives(root, tree, spec, run, environment, timeout):
    """The lines the shell's ``go.mod`` needs so that the build list is the tree's own: the
    tree's ``replace`` and ``exclude`` directives (the go command honours them only in the module
    that is built; a directory made absolute), and a ``replace`` for every other module that a
    workspace file of the tree names (``go.work`` in the module's directory or one above it in
    the tree, its ``use`` directories and its own ``replace`` lines). They are read by the go
    command itself (``go mod edit -json``, ``go work edit -json``), which writes nothing."""
    lines, seen = [], {spec["module"]}

    def replaced(item, base):
        old, new = item.get("Old") or {}, item.get("New") or {}
        key = old.get("Path", "") + "@" + old.get("Version", "")
        if not old.get("Path") or key in seen or old["Path"] in seen:
            return
        seen.add(key)
        target = new.get("Path", "")
        if not new.get("Version"):  # a directory, not a module at a version
            target = json.dumps(str((Path(base) / target).resolve()))
        lines.append("replace %s => %s" % (" ".join(filter(None, [old["Path"], old.get("Version")])),
                                             " ".join(filter(None, [target, new.get("Version")]))))

    def asked(argv, cwd):
        done = run(argv, cwd=str(cwd), env=environment, timeout=timeout)
        try:
            return json.loads(done.get("stdout") or "") if done["status"] == "passed" else {}
        except ValueError:
            return {}
    own = asked(["go", "mod", "edit", "-json"], root)
    for item in own.get("Replace") or []:
        replaced(item, root)
    for item in own.get("Exclude") or []:
        if item.get("Path") and item.get("Version"):
            lines.append("exclude %s %s" % (item["Path"], item["Version"]))
    tree = Path(tree).resolve()
    for directory in [root, *root.parents]:
        work = directory / "go.work"
        if work.is_file():
            told = asked(["go", "work", "edit", "-json", str(work)], directory)
            for used in told.get("Use") or []:
                place = (directory / str(used.get("DiskPath") or "")).resolve()
                named = _module(place)
                if named is not None and place != root and named[0] not in seen:
                    seen.add(named[0])
                    lines.append("replace %s => %s" % (named[0], json.dumps(str(place))))
            for item in told.get("Replace") or []:
                replaced(item, directory)
            break
        if directory == tree or tree not in directory.parents:
            break
    return lines


def _go_mod(shell, spec, tree, run, environment, timeout):
    """The shell's ``go.mod`` and ``go.sum``: the tree's module required (_required) and replaced
    by its directory, the tree's own directives (_directives), the Go version the tree names
    where it is newer than the verifier's own sources need, and the tree's checksums."""
    root = (Path(tree) / spec["path"]).resolve()
    found = _module(root)
    version = max(found[1] or MIN_VERSION, MIN_VERSION) if found else MIN_VERSION
    (shell / "go.mod").write_text(
        "module nanolize\n\ngo %d.%d\n\nrequire %s %s\n\nreplace %s => %s\n%s"
        % (*version, spec["module"], _required(spec["module"]), spec["module"], json.dumps(str(root)),
           "".join(line + "\n" for line in _directives(root, tree, spec, run, environment, timeout))), encoding="utf-8")
    if (root / "go.sum").is_file():
        shutil.copyfile(root / "go.sum", shell / "go.sum")


def _unoptimised(root, spec, unit):
    """Whether ``unit`` (an import path) is a package of the shell's module that compiling
    without optimisation changes: a directory the go command takes as a package of it, with Go
    files, whose functions are not all generic."""
    module = spec["module"]
    if unit != module and not unit.startswith(module + "/"):
        return False
    directory = root / unit[len(module):].strip("/")
    names = _go_files(directory)
    return bool(names) and _package(root, directory) is not None and not _all_generic(directory, names)


def build(tree, spec, kind, files, out, *, slow=(), knock=(), factor=1.0, unoptimised=(), jobs=None, env=None,
          timeout=None, execute=None):
    """Build the designed ``files`` (relative to ``tree``) of one ``kind`` with the verifier's
    runner into one program below ``out``:

    ``{"status": "built" | "failed" | "timed_out" | "unavailable", "program", "seconds",
    "log_tail", "places": [{"file", "line", "word"}], "slowed": [file], "knocked": [file],
    "unoptimised": [package], "env": {}}``. "unavailable": ``go`` is not on PATH, or a program of
    the build could not be started (the runner answered ``execution_failed``: ``not_started`` names
    the program and ``log_tail`` has the runner's words): no build was judged, which is another
    thing than a build that failed.

    ``slow``: files of the tree whose every function takes ``1 + factor`` times its time (the
    module's words say how); ``factor`` 0 marks them and spends nothing. ``knock``: files of the
    tree whose every function ends the process while a case runs. Neither writes the tree: the
    changed copies are in ``out`` and given to the build as an overlay, with the verifier's
    slowdown package. ``slowed`` and ``knocked`` name the files that got a statement: not a file
    the rewrite leaves (cgo, assembly, a test file, one without a function body). A file cannot
    be slowed and knocked at once. ``unoptimised``: packages (import paths, ``unoptimisable``)
    compiled without optimisation, the older tool; the result names those of them that are
    packages of the shell's module it changes (_unoptimised).

    What one call makes stands in ``out/b/<a digest of the kind, the files and the arm>/`` (the
    shell, the overlay, the program), so calls for other files or another arm leave an earlier
    call's program where it is; the build cache (``out/go-cache``, unless the caller's
    environment names one) and the verifier's helper programs (``out/tools``) are shared, so a
    second call compiles only what is new. Two builds into one ``out`` at once follow each other
    (a lock of the toolkit's own below ``out``). ``execute`` starts every program (the common
    runner's shape); ``timeout`` is the whole build's: no step is started with more than what is
    left of it, and a step that would start with none is given a second."""
    started = time.monotonic()
    if kind not in KINDS:
        raise ValueError("kind must be one of " + ", ".join(KINDS))
    spec, tree, out = check_shell(spec), Path(tree).resolve(), Path(out).resolve()
    names = [Path(name).as_posix() for name in files]
    if not names:
        raise ValueError("No designed file to build")
    root = (tree / spec["path"]).resolve()
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0 <= factor < float("inf"):
        raise ValueError("factor must be a number of 0 or more")
    plain = [unit for unit in (str(unit) for unit in unoptimised) if _unoptimised(root, spec, unit)]
    # A Go file that is no test, in a directory the go command takes as a package of the shell's module: only
    # such a file is part of the build, so only such a file is ever named as slowed or knocked.
    marked = lambda names, what: [name for name in (common.relative(str(name), what) for name in names)
                                  if name.endswith(".go") and not name.endswith("_test.go")
                                  and _package(root, (tree / name).resolve().parent) is not None]
    wanted, slow = marked(knock, "a file to knock out"), marked(slow, "a file to slow")
    if set(wanted) & set(slow):
        raise ValueError("A file cannot be slowed and knocked out at once: " + ", ".join(sorted(set(wanted) & set(slow))))
    environment, run = _environment(env, out), _executor(execute)
    if not available(environment)["ok"]:
        return _result("unavailable", started, "go is not on PATH")
    limit = BUILD_SECONDS if timeout is None else timeout
    with common.locked(out / "b"), _temporary(environment):  # not the directory the common layer holds while it calls this
        return _built(tree, spec, kind, names, out, slow, float(factor), wanted, plain, jobs, environment, run, started, limit)


def _built(tree, spec, kind, names, out, slow, factor, wanted, plain, jobs, environment, run, started, limit):
    """build's work, with its place in ``out`` held."""
    left = lambda: max(1.0, limit - (time.monotonic() - started))
    unstarted, inner = [], run

    def run(argv, **more):  # the caller's runner, with what it could not start remembered
        done = inner(argv, **more)
        if done.get("status") == "execution_failed":
            unstarted.append(Path(str(argv[0])).name)
        return done

    def ended(done, output, **more):
        """The result of a build that gave no program: a program that could not be started is no failed build."""
        if unstarted:
            return _result("unavailable", started, output, not_started=unstarted[0])
        return _result("timed_out" if done is not None and done["status"] == "timed_out" else "failed", started, output, **more)
    place = out / "b" / common.digest(kind, names, sorted(plain), sorted(wanted), sorted(slow), factor if slow else None)
    shutil.rmtree(place, ignore_errors=True)
    shell = place / "shell"
    shell.mkdir(parents=True)
    _go_mod(shell, spec, tree, run, environment, left())
    copies = {}  # the shell's copy of a designed file -> the designed file
    packages = []
    for index, name in enumerate(names):
        # Under a name of the verifier's: the go command reads a file's own name as a constraint
        # (bench_windows.go, parse_arm64.go), and the file that arms a test binary must sort after it.
        target = (shell / ("tests" if kind == "test" else "designed") / ("d%d" % index)
                  / ("designed_test.go" if kind == "test" else "designed.go"))
        target.parent.mkdir(parents=True)
        try:
            text = (tree / name).read_text(encoding="utf-8", errors="surrogateescape")
        except OSError as error:
            return _result("failed", started, "The designed file %s cannot be read: %s" % (name, error.strerror or error))
        target.write_text(text, encoding="utf-8", errors="surrogateescape")
        copies[str(target.resolve())] = name
        packages.append((name, target, text))
    flags = ["-tags", TAG, *("-gcflags=%s=-N -l" % unit for unit in plain)]
    if jobs:
        flags += ["-p", str(int(jobs))]
    # The files that are knocked out or slowed, as copies with their statements, and for a slowdown the verifier's
    # package inside the tree's module: all of it an overlay of the build, nothing of it in the tree.
    replaced, got = {}, {}
    helper = spec["module"] + "/internal/nanolizeslow"
    for label, listed, more in (("knocked", wanted, []), ("slowed", slow, ["-slow", helper])):
        got[label] = []
        if not listed:
            continue
        tool, said = _tool("knock", out, environment, left(), run)
        if tool is None:
            return ended(None, said)
        done = run([str(tool), "-overlay", str(place / label), *more, *(str(tree / name) for name in listed)],
                   cwd=str(tree), env=environment, timeout=left())
        if done["status"] != "passed":
            return ended(done, _said(done))
        told = json.loads(done["stdout"])
        got[label] = [name for name, item in zip(listed, told["files"]) if item.get("target")]
        replaced.update(json.loads(Path(told["overlay"]).read_text(encoding="utf-8"))["Replace"])
    knocked, slowed = got["knocked"], got["slowed"]
    if slowed:
        package = place / "slow-package"
        shutil.copytree(ASSETS / "slow", package)
        # A value the program reads when it starts, not a constant of the build: the compiler then makes the same
        # code of the package and of every marked function whatever the factor, and arms differ by the factor alone.
        (package / "factor.go").write_text(
            "package nanolizeslow\n\nimport \"strconv\"\n\n// How often a slowed call's time is spent again.\n"
            "var factor, _ = strconv.ParseFloat(%s, 64)\n" % json.dumps(repr(factor)), encoding="utf-8")
        root = (tree / spec["path"]).resolve()
        replaced.update({str(root / "internal" / "nanolizeslow" / item.name): str(item) for item in sorted(package.iterdir())})
    if replaced:
        common.write_json(place / "overlay.json", {"Replace": replaced})
        flags.append("-overlay=" + str(place / "overlay.json"))
    output, program = "", place / "program"
    if kind == "test":
        binaries = []
        for index, (name, target, text) in enumerate(packages):
            package = _PACKAGE.search(_view(text)[0])
            if package is None:
                return _result("failed", started, "%s has no package clause" % name,
                               places=[{"file": name, "line": 1, "word": "no package clause"}])
            # After every init of the designed file (the go command presents a package's files by name, and
            # the designed file's name here is the verifier's): from here on a knocked-out function ends the
            # process, in a process that runs a case. Initialisation ran without that.
            (target.parent / "zz_nanolize_armed_test.go").write_text(
                "package %s\n\nimport nanolizearmedos \"os\"\n\nfunc init() {\n\tif nanolizearmedos.Getenv(%s) != \"\" {\n"
                "\t\tnanolizearmedos.Setenv(%s, \"1\")\n\t}\n}\n"
                % (package.group(1), json.dumps(RUNNING), json.dumps(ARMED)), encoding="utf-8")
            binary = place / "tests" / ("t%d.test" % index)
            binary.parent.mkdir(parents=True, exist_ok=True)
            # Without go vet: it is the go command's check of a project's own tests, and it asks for the directory
            # of every package, which a package that is an overlay alone does not have.
            done = run(["go", "test", "-c", "-vet=off", *flags, "-o", str(binary), "./tests/d%d" % index],
                       cwd=str(shell), env=environment, timeout=left())
            output += _said(done)
            if done["status"] != "passed" or not binary.is_file():
                return ended(done, output, places=_places(output, copies, tree, shell))
            binaries.append({"file": name, "binary": os.path.relpath(binary, place),
                             "cases": [case["name"] for case in cases("test", text)]})
        tool, said = _tool("testrun", out, environment, left(), run)
        if tool is None:
            return ended(None, output + said)
        shutil.copyfile(tool, program)
        program.chmod(0o755)
        (place / "program.json").write_text(json.dumps(binaries), encoding="utf-8")
    else:
        for item in sorted(ASSETS.joinpath("runner").iterdir()):
            shutil.copyfile(item, shell / item.name)
        (shell / "cmd").mkdir()
        (shell / "cmd" / "main.go").write_text(
            "package main\n\nimport (\n\t\"nanolize\"\n%s)\n\nfunc main() { nanolize.Main(%s) }\n"
            % ("".join("\t_ \"nanolize/designed/d%d\"\n" % index for index in range(len(names))), json.dumps(kind)),
            encoding="utf-8")
        done = run(["go", "build", *flags, "-o", str(program), "./cmd"], cwd=str(shell), env=environment, timeout=left())
        output = _said(done)
        if done["status"] != "passed" or not program.is_file():
            return ended(done, output, places=_places(output, copies, tree, shell))
    return _result("built", started, output, program=str(program), slowed=slowed, knocked=knocked, unoptimised=plain)


# ---- the knockout of an export ---------------------------------------------------------------

slow_counts = common.slow_counts  # the same file for every toolkit that slows by statement


def knock(tree, files, *, out=None, env=None, timeout=None, execute=None):
    """Rewrite ``files`` of ``tree`` in place (the caller gives an export, never a worktree): one
    statement where each function body starts, which ends the process with KNOCKED_STATUS once
    ARMED is set in it.

    ``{"mode": "rewritten", "files": [rewritten], "functions": n, "left": [{"file", "reason"}]}``.
    Left and named: a file that is no Go file (assembly has no body to mark), a test file, a file
    that uses cgo, a file Go's parser does not read, a file that is not there, a file without a
    function body, a file that is knocked already (a second guard in every body would change
    nothing and is not written), and, by their number, functions marked ``//go:nosplit``. The verifier's
    program that finds the bodies is built into ``out`` (a directory of the caller's that is
    kept; a temporary one without it) and started, like its build, through ``execute``."""
    import tempfile
    tree, rewritten, left, wanted = Path(tree).resolve(), [], [], []
    for name in (common.relative(str(name), "a file to knock out") for name in files):
        if name.endswith((".s", ".S")):
            left.append({"file": name, "reason": "assembly"})
        elif not name.endswith(".go"):
            left.append({"file": name, "reason": "no Go file"})
        elif name.endswith("_test.go"):
            left.append({"file": name, "reason": "a test file"})
        elif not (tree / name).is_file():
            left.append({"file": name, "reason": "it is not there"})
        else:
            wanted.append(name)
    functions, limit, run = 0, BUILD_SECONDS if timeout is None else timeout, _executor(execute)
    if wanted:
        with tempfile.TemporaryDirectory(prefix="nanolize-knock-") as temporary:
            directory = Path(out) if out is not None else Path(temporary)
            directory.mkdir(parents=True, exist_ok=True)
            environment = _environment(env, directory)
            if not available(environment)["ok"]:
                raise RuntimeError("go is not on PATH")
            with _temporary(environment):
                tool, said = _tool("knock", directory, environment, limit, run)
                if tool is None:
                    raise RuntimeError("The knockout program could not be built: " + said[-LOG_TAIL:])
                done = run([str(tool), "-inplace", *(str(tree / name) for name in wanted)], cwd=str(tree), env=environment,
                           timeout=limit)
            if done["status"] != "passed":
                raise RuntimeError("The knockout program failed: " + _said(done)[-LOG_TAIL:])
        for name, item in zip(wanted, json.loads(done["stdout"])["files"]):
            if item.get("reason") or not item["functions"]:
                left.append({"file": name, "reason": item.get("reason") or "no function body"})
                continue
            rewritten.append(name)
            functions += item["functions"]
            if item.get("left_functions"):
                left.append({"file": name, "reason": "%d functions marked //go:nosplit" % item["left_functions"]})
    return {"mode": "rewritten", "files": rewritten, "functions": functions, "left": left}
