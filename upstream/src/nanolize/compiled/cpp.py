# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The C/C++ toolkit of nanolize.compiled.

A designed file is a C++ file that includes the verifier's header (assets/cpp/nanolize.h) and the project's
public headers; a C project's designed files are C++ files too. The verifier's runner
(assets/cpp/nanolize_runner.cpp) is compiled with them into one program, which runs every case in a process
of its own and writes the report.

Two build shells (the manifest's ``build_shells.cpp``):

- ``{"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "flags": ["-O2"], "std": "c11",
  "cxx_std": "c++17", "link": ["-lm"]}``: for a project without CMake. The verifier compiles the tree's
  source files that the patterns name (one compiler call a file, the flags and include directories given),
  the designed files and the runner, and links them. A file is compiled again only when it, what it includes
  or its command changed.
- ``{"kind": "cmake", "subdirectory": ".", "options": {"X_BUILD_TOOLS": "OFF"}, "targets": ["x"],
  "generator": "Ninja", "configure": ["-DCMAKE_BUILD_TYPE=Release"]}``: a small CMake project of the
  verifier's, written below the build directory, that adds the tree (its ``subdirectory``) with
  add_subdirectory, sets the cache options, links each program (the designed files of one build and the
  runner) to the targets and puts the verifier's compiler launcher in front of the compilers of every
  target, whatever launcher the project names itself. Only a program's own target is built, so what the tree builds beside its
  library (tools, examples, its own tests) is not built unless the targets need it. The project keeps the
  programs it was asked for, so a later build of one of them configures nothing again. CMake's build
  directory holds the place it was made in: one that came to another place with its tree is started again.

A slowdown and a knockout change no source. The units are source files: a slowed file is compiled without
optimisation, a knocked one with a hook at the start of every function it defines, both through the
verifier's compiler launcher (assets/cpp/slowcc), which the ``sources`` shell puts in front of its own
compiler calls and CMake takes as the launcher of its compilers. A header is no unit: its code is compiled
into the files that include it, so a leaf whose code is all in headers has nothing to slow or to knock out.
A build directory in a tree can be read by the cases that run there, so it says nothing of a tree's marks
in words, and holds the same files for a tree that is marked and for one that is not: a source file has
one object and the designed files of a check one program, whatever the marks. Under the ``sources`` shell
the object of a file is compiled again where its command is not the one that made it (the record beside it
keeps the command as a digest), so a tree whose marks change compiles only the files whose marks changed.
Where the build directory lies inside the tree, every path of a compiler call is written from the tree: a
tree that was copied with its build directory builds nothing again, on the machine that built it: what
another compiler or another processor built is compiled again. Under the ``cmake`` shell the launcher
stands in front of every compiler call and reads which files are changed from a file the build's
environment names, which is there while the build runs and removed with its end; how each file was
compiled is kept as a digest, and when the marks of a tree change, the objects of the files that are not
compiled as they are wanted now are removed, so that the build compiles those again and no other. A program
of either shell is the one of the tree's present marks.

Every program of a build (a compiler, cmake, the launcher) is started through the ``execute`` the caller
gave (common.execute where it gave none): a job runs them confined, as its checks. What a build compiles of
the verifier's own (the header, the runner, the launcher) is first copied below the build directory, so
that a confined compiler needs to read nothing of this package. A program that was built runs without
help: its ``env`` is empty.

What a designed file registers is also read from its text (cases), and a file is refused before any build
for what its text shows (check_file): both are lexical, on the text without its comments and strings, but
the two rules of check_file on include lines, which read the text as it stands (an include line counts
also inside a comment of several lines, a raw string and ``#if 0``).
"""
from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import sys
import time
from pathlib import Path

from .. import languages
from . import common

NAME = "cpp"
ASSETS = Path(__file__).with_name("assets") / NAME
HEADER, RUNNER, LAUNCHER = "nanolize.h", "nanolize_runner.cpp", "slowcc"
MARKS = "NANOLIZE_COMPILED_MARKS"  # the launcher's variable: the file that names what a build system compiles changed
SHELLS = ("cmake", "sources")
C_SUFFIXES = (".c",)
# Source files the table of languages reads as C++ that another compiler compiles (CUDA): this toolkit starts no
# such compiler and its launcher stands in front of none, so such a file is no unit of it under any shell.
OTHER_COMPILERS = (".cu",)
C_COMPILERS, CXX_COMPILERS = ("cc", "gcc", "clang"), ("c++", "g++", "clang++")
MAX_JOBS = 16
DEFAULT_FLAGS = ("-O2",)
DEFAULT_CXX_STD = "c++17"
DEFAULT_CONFIGURE = ("-DCMAKE_BUILD_TYPE=Release",)
_FIELDS = {"sources": {"kind", "sources", "include", "flags", "std", "cxx_std", "link"},
           "cmake": {"kind", "subdirectory", "options", "targets", "generator", "configure"}}
_STANDARD = re.compile(r"[a-z0-9+:]{1,16}\Z")
_OPTION = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_TARGET = re.compile(r"[A-Za-z0-9_.+:][A-Za-z0-9_.+:-]{0,127}\Z")  # no option of the build tool's
_ENTRY = languages.get(NAME)


def _compiler(kind, env=None):
    """The compiler for C ("cc") or C++ ("c++") as a list of words, or None: what CC or CXX names in the
    environment where that is a program on its PATH, else the first of the usual names that is one."""
    environment = os.environ if env is None else env
    path = environment.get("PATH")
    named = environment.get("CC" if kind == "cc" else "CXX")
    if named:
        words = shlex.split(named)
        found = shutil.which(words[0], path=path) if words else None
        if found:
            return [found, *words[1:]]
    for name in (C_COMPILERS if kind == "cc" else CXX_COMPILERS):
        found = shutil.which(name, path=path)
        if found:
            return [found]
    return None


def available(spec=None, env=None):
    """Which of the toolkit's programs are on PATH: {"ok", "programs": {name: path}, "missing": [name]}.
    ``ok`` says that a ``sources`` shell can be built: both compilers are there, and nm, with which a program
    is read after its link (_own: without it no program is taken for built, so a machine without it is told
    here, before anything is built); with a cmake ``spec`` it also wants cmake and, where the shell names no
    generator, ninja or make."""
    path = (os.environ if env is None else env).get("PATH")
    programs, missing = {}, []
    for name in ("cc", "c++"):
        found = _compiler(name, env)
        if found:
            programs[name] = found[0]
        else:
            missing.append(name)
    for name in ("nm", "cmake", "ninja", "make"):
        found = shutil.which(name, path=path)
        if found:
            programs[name] = found
    if "nm" not in programs:
        missing.append("nm")
    if spec is not None and spec.get("kind") == "cmake":
        if "cmake" not in programs:
            missing.append("cmake")
        if not spec.get("generator") and "ninja" not in programs and "make" not in programs:
            missing.append("ninja")
    return {"ok": not missing, "programs": programs, "missing": missing}


def _machine(environment):
    """A short name of what a build belongs to: the compilers (which programs they are, by their size and
    date) and the processor. What one machine built is not taken for another's that reaches the same
    directory: another compiler writes other objects, and code built for one processor (``-march=native``)
    may not run on another."""
    parts = [platform.machine()]
    for kind in ("cc", "c++"):
        found = _compiler(kind, environment)
        if found:
            real = os.path.realpath(found[0])
            try:
                status = os.stat(real)
                parts.append([real, status.st_size, status.st_mtime_ns, found[1:]])
            except OSError:
                parts.append([real, found[1:]])
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as stream:
            seen = {}
            for line in stream:
                name, _, value = line.partition(":")
                if name.strip() in ("model name", "flags", "Features") and name.strip() not in seen:
                    seen[name.strip()] = value.strip()
            parts.append(sorted(seen.items()))
    except OSError:
        parts.append(platform.processor())
    return common.digest(parts)


def default_shell(tree):
    """None: which targets a designed file links, or which files are the project's, is not read from a tree.
    A C/C++ project has the build shell its manifest names, or none."""
    return None


def _strings(value, what, pattern=None, empty=True):
    if not isinstance(value, list) or not all(isinstance(item, str) and item and "\x00" not in item and "\n" not in item
                                              for item in value) or not empty and not value:
        raise ValueError(what + " must be a list of words" + ("" if empty else ", one at least"))
    if pattern is not None and not all(pattern.match(item) for item in value):
        raise ValueError(what + " holds a word that is no such name")
    return list(value)


GENERATORS = ("Ninja", "Unix Makefiles")  # the ones that put a launcher in front of a compiler and build one target
# What the verifier names itself for a cmake build: a shell that named it would undo it, without a word why.
_OWN_OPTION = re.compile(r"CMAKE_[A-Za-z]*_?COMPILER_LAUNCHER\Z|CMAKE_EXPORT_COMPILE_COMMANDS\Z|RULE_LAUNCH_[A-Z]+\Z")
# Compiler words that load code, start another program in the compiler's place or write somewhere else.
_REFUSED_FLAG = re.compile(r"-fplugin|-B|-specs|-wrapper|-o(\Z|[^p])|-Wp,|-Xpreprocessor|-Xclang|@")
_PATH_FLAGS = ("-I", "-L", "-include", "-imacros", "-isystem", "-iquote", "-idirafter", "-F")


def _outside(path):
    """Whether ``path``, as a shell writes one, leads out of the tree: an absolute path, or one with ``..``."""
    parts = str(path).replace("\\", "/").split("/")
    return str(path).startswith(("/", "\\", "~")) or bool(re.match(r"[A-Za-z]:", str(path))) or ".." in parts


def _flags(words, what):
    """The compiler options of a shell's ``what``; ValueError for a word that is no option, that loads code or
    starts another program in the compiler's place (a plugin, a wrapper, a directory of the compiler's own
    programs), that writes elsewhere, or that names a path outside the tree."""
    words = _strings(words, what)
    for index, word in enumerate(words):
        if not word.startswith("-") and not (index and words[index - 1] in _PATH_FLAGS):
            raise ValueError(what + " holds compiler options, each starting with -: " + repr(word))
        if word.startswith("-") and _REFUSED_FLAG.match(word):
            raise ValueError(what + " may not name a plugin, a wrapper, the compiler's own programs or an output: " + repr(word))
        named = next((word[len(flag):] or (words[index + 1] if index + 1 < len(words) else "")
                      for flag in sorted(_PATH_FLAGS, key=len, reverse=True) if word.startswith(flag)), None)
        if named is not None and _outside(named.lstrip("=")):
            raise ValueError(what + " names a path outside the tree: " + repr(word))
    return words


def check_shell(spec):
    """The build shell ``spec`` normalized (every field there, with what stands for one that was left out);
    ValueError says what is wrong with it. A shell names the tree's own files and the project's own switches:
    a path outside the tree, a compiler plugin or wrapper, an output, and what the verifier sets itself for a
    build (the compiler launcher) are refused."""
    if not isinstance(spec, dict) or spec.get("kind") not in SHELLS:
        raise ValueError("a C/C++ build shell is an object whose kind is one of " + ", ".join(SHELLS))
    kind = spec["kind"]
    unknown = sorted(set(spec) - _FIELDS[kind])
    if unknown:
        raise ValueError("a " + kind + " shell has no field " + ", ".join(map(str, unknown))
                         + " (it has " + ", ".join(sorted(_FIELDS[kind] - {"kind"})) + ")")
    if kind == "sources":
        patterns = [common.relative(pattern, "a pattern of sources")
                    for pattern in _strings(spec.get("sources"), "sources", empty=False)]
        include = [common.relative(path, "an include directory") for path in _strings(spec.get("include", []), "include")]
        flags = _flags(spec.get("flags", list(DEFAULT_FLAGS)), "flags")
        link = _flags(spec.get("link", []), "link")
        for field, words in (("flags", flags), ("link", link)):  # both stand on the program's link line
            word = link_refused(words)
            if word:
                raise ValueError(field + " may not rename a symbol, put another in its place or start the program elsewhere: " + repr(word))
        standards = {}
        for field, default in (("std", None), ("cxx_std", DEFAULT_CXX_STD)):
            value = spec.get(field, default)
            if value is not None and not (isinstance(value, str) and _STANDARD.match(value)):
                raise ValueError(field + " must be a language standard as the compiler's -std= takes it, like "
                                 + ("c11" if field == "std" else DEFAULT_CXX_STD))
            standards[field] = value
        return {"kind": kind, "sources": patterns, "include": include, "flags": flags, "link": link, **standards}
    options = spec.get("options", {})
    if not isinstance(options, dict) or not all(isinstance(name, str) and _OPTION.match(name) for name in options):
        raise ValueError("options must be an object of CMake cache options by name")
    cache = {}
    for name, value in options.items():
        if _OWN_OPTION.match(name):
            raise ValueError("the option " + name + " is the verifier's to set for its build, not a shell's")
        if isinstance(value, str) and _outside(value) and "/" in value:
            raise ValueError("the option " + name + " names a path outside the tree")
        if isinstance(value, bool):
            cache[name] = "ON" if value else "OFF"
        elif isinstance(value, (str, int)) and "\n" not in str(value) and "\x00" not in str(value):
            cache[name] = str(value)
        else:
            raise ValueError("the option " + name + " must be a word, a number, true or false")
    generator = spec.get("generator")
    if generator is not None and generator not in GENERATORS:
        raise ValueError("generator must be one of " + ", ".join(GENERATORS) + ": the generators that put the "
                         "verifier's launcher in front of a compiler")
    configure = _strings(spec.get("configure", list(DEFAULT_CONFIGURE)), "configure")
    for word in configure:
        name, _, value = word[2:].partition("=")
        if not word.startswith("-D") or not _OPTION.match(name.partition(":")[0]) or not _:
            raise ValueError("configure holds cache entries for the configuration, each as -DNAME=value: " + repr(word))
        if _OWN_OPTION.match(name.partition(":")[0]):
            raise ValueError("configure may not set " + name.partition(":")[0] + ": it is the verifier's to set for its build")
        if _outside(value) and "/" in value:
            raise ValueError("configure names a path outside the tree: " + repr(word))
    return {"kind": kind, "subdirectory": common.relative(spec.get("subdirectory", "."), "subdirectory"),
            "options": cache, "targets": _strings(spec.get("targets"), "targets", _TARGET, empty=False),
            "generator": generator, "configure": configure}


def check_tree(tree, spec):
    """What only the tree shows of the normalized shell ``spec``: ValueError where a pattern of sources names
    no source file, an include directory is not there, or the subdirectory has no CMakeLists.txt."""
    tree = Path(tree)
    if spec["kind"] == "sources":
        for pattern in spec["sources"]:
            if not _matches(tree, pattern):
                raise ValueError("the pattern " + repr(pattern) + " names no C or C++ source file of the tree")
        for path in spec["include"]:
            if not (tree / path).is_dir():
                raise ValueError("the include directory " + repr(path) + " is not in the tree")
    elif not (tree / spec["subdirectory"] / "CMakeLists.txt").is_file():
        raise ValueError("the subdirectory " + repr(spec["subdirectory"]) + " has no CMakeLists.txt")


def _compiles_it(file):
    """Whether ``file`` is a source file that a C or a C++ compiler compiles by itself: one of the table's (no
    header) that is not another compiler's (OTHER_COMPILERS)."""
    return bool(_ENTRY.unit(file)) and not str(file).lower().endswith(OTHER_COMPILERS)


def _matches(tree, pattern):
    """The source files of ``tree`` the pattern names (``**`` any directories), as paths from the tree."""
    root = os.path.realpath(tree)
    found = []
    for path in glob.glob(os.path.join(glob.escape(root), pattern), recursive=True):
        real = os.path.realpath(path)
        if os.path.isfile(real) and (real == root or real.startswith(root + os.sep)) and _compiles_it(path):
            relative = Path(os.path.relpath(path, root)).as_posix()
            if not relative.startswith(".nanolize"):
                found.append(relative)
    return sorted(found)


def _designed(tree, path):
    """Whether the file ``path`` of ``tree`` is a designed file: it is named as one (languages.designed) and
    takes the verifier's header. Such a file is no source of the project, whatever pattern names it."""
    if languages.designed(path)[1] is None:
        return False
    try:
        with open(Path(tree) / path, encoding="utf-8", errors="replace") as stream:
            return bool(_HEADER_INCLUDE.search(stream.read(64 * 1024)))
    except OSError:
        return False


def _sources(tree, spec):
    """The source files a ``sources`` shell compiles of ``tree``: what its patterns name, each once, sorted,
    without the designed files that lie in the tree (a pattern such as ``**/*.cpp`` names them too, and one
    compiled as the project's would be compiled without the verifier's unit)."""
    return sorted({path for pattern in spec["sources"] for path in _matches(tree, pattern) if not _designed(tree, path)})


SHELL_OF = "shell.json"  # in a cmake shell's place below a build directory: which shell it is the place of
_CONFIGURED = {}  # (CMake's record of a configuration, when it was written, the verifier's programs) -> what it compiles


def _compiles(place):
    """(when the configuration in the cmake shell's ``place`` was made, the source files it compiles as C or
    C++ into the verifier's programs: real paths), or None where the place holds no record of CMake's with a
    program of the verifier's. The record is CMake's file API reply: the sources with a compile command of
    every target that a program of the verifier's (programs.json) depends on, directly or through another
    target. A project's record is some dozen small files, and a job asks leaf by leaf: one process reads a
    record once (it has a name and a time of its own with every configuration)."""
    reply = place / "build" / ".cmake" / "api" / "v1" / "reply"
    try:
        index = sorted(reply.glob("index-*.json"))[-1]
        moment = index.stat().st_mtime_ns
        programs = sorted(_json(place / "programs.json", {}))
        key = (str(index), moment, tuple(programs))
        if key in _CONFIGURED:
            return moment, _CONFIGURED[key]
        model = _json(reply / _json(index, {})["reply"]["codemodel-v2"]["jsonFile"], {})
        listed = {item["id"]: item for item in model["configurations"][0]["targets"]}
        top = model["paths"]["source"]
        waiting, seen, sources = [ident for ident, item in listed.items() if item.get("name") in programs], set(), set()
        if not waiting:
            return None
        while waiting:
            ident = waiting.pop()
            if ident in seen or ident not in listed:
                continue
            seen.add(ident)
            target = _json(reply / listed[ident]["jsonFile"], {})
            groups = target.get("compileGroups") or ()
            for source in target.get("sources") or ():
                number = source.get("compileGroupIndex")
                if type(number) is int and 0 <= number < len(groups) and groups[number].get("language") in ("C", "CXX"):
                    sources.add(os.path.realpath(os.path.join(top, source["path"])))
            waiting += [item["id"] for item in target.get("dependencies") or ()]
    except (IndexError, KeyError, TypeError, AttributeError, ValueError, OSError):
        return None  # no record, or one that is not what CMake writes
    if len(_CONFIGURED) > 64:
        _CONFIGURED.clear()
    _CONFIGURED[key] = frozenset(sources)
    return moment, _CONFIGURED[key]


def _configured(tree, spec, out=None):
    """The source files (real paths) that the last configuration of ``tree`` under the cmake shell ``spec``
    compiles as C or C++ into the verifier's programs (_compiles), or None where the tree's build directory
    (``out`` where a caller builds elsewhere) holds no configuration of that tree and shell: the tree was
    never built under it, or its build directory came with a copy of another tree. A target the project
    defines and the verifier's programs do not link (a tool, a demo) is not built for them, and a file that
    another compiler compiles (a CUDA source in a build with CUDA) does not pass the verifier's launcher: a
    slowdown or a knockout of such a file would change nothing. Where several machines configured the shell
    (a directory each), the configuration that was made last is read. No program is started for it."""
    tree = Path(tree).resolve()
    out = Path(out).resolve() if out is not None else tree / VERIFIER_NAMES[0] / NAME
    newest, found = None, None
    for place in sorted(out.glob("cmake-*")):
        if _json(place / "place.json", {}) != {"directory": str(place), "tree": str(tree)} \
                or _json(place / SHELL_OF, {}).get("shell") != common.digest(spec):
            continue  # a directory made in another place (a copied tree's), or another shell's
        read = _compiles(place)
        if read is not None and (newest is None or read[0] > newest):
            newest, found = read
    return found


def units(tree, spec, files, execute=None, out=None):
    """Of a leaf's own ``files`` (paths from the tree): {"slow": the source files a slowdown compiles without
    optimisation, "knock": the source files a knockout puts the hook in, "unslowable": its C/C++ files that
    are neither, "known": whether the shell's build of this tree says so}. A header is compiled into the
    files that include it and is no unit, and neither is a source file that another compiler compiles (a
    CUDA file: OTHER_COMPILERS), under any shell and before any build. A file of another language is not
    this toolkit's and is in none of the three. No program is started for it.

    Under a ``sources`` shell a source file is a unit where the shell compiles it. Under a cmake shell it is
    one where the configured build compiles it into the verifier's programs (_configured: the tree's build
    directory, or ``out``), wherever it lies in the tree (the shell's subdirectory holds the build files,
    which name sources of any directory: lz4's are in build/cmake and its sources in lib): a source file that
    no build file names, one of a target the shell's targets do not link, one that another compiler compiles
    is none, as a file that a ``sources`` shell leaves out is none. Before the tree's first configuration
    under the shell nothing says which files those are, and none is run to answer this: every source file
    then counts and ``known`` is false, the first build of the tree settles it, and until then build says
    which of the files it was given it compiled changed (``slowed``, ``knocked``)."""
    spec = check_shell(spec)
    named = set(_sources(tree, spec)) if spec["kind"] == "sources" else None
    compiled = _configured(tree, spec, out) if named is None else None
    own, left = [], []
    for file in sorted({common.relative(file, "a file of the leaf") for file in files}):
        if not _ENTRY.owns(file):
            continue
        if named is not None:
            unit = _compiles_it(file) and file in named
        else:
            unit = _compiles_it(file) and (compiled is None or os.path.realpath(Path(tree) / file) in compiled)
        (own if unit else left).append(file)
    return {"slow": own, "knock": list(own), "unslowable": left, "known": named is not None or compiled is not None}


def knock(tree, files, execute=None):
    """A knockout of C/C++ files rewrites nothing: build(knock=...) compiles them with the hook. "left" names
    the files that have no function a compile can put it in (headers, files another compiler compiles, files
    of another language)."""
    files = sorted({common.relative(file, "a file to knock out") for file in files})
    return {"mode": "compile", "files": [file for file in files if _compiles_it(file)], "functions": 0,
            "left": [{"file": file, "reason": "other_compiler" if _ENTRY.unit(file) else "header" if _ENTRY.owns(file)
                      else "not_c_or_cpp"} for file in files if not _compiles_it(file)]}


def _result(status, started, program=None, log="", tree=None, slowed=(), knocked=(), missing=(), verifier=None):
    known = {str(Path(verifier or ASSETS) / name): name for name in (HEADER, RUNNER)}
    places = common.places(log, tree, known) if status == "failed" else []
    for place in places:
        # The lines a unit of the verifier's writes around a designed file carry the build directory's word as
        # their file's name: a place there is told without it.
        if "nanolize-seal-" in str(place.get("file")):
            place.update(file="the verifier's unit of a designed file", line=None)
        place["word"] = re.sub(r"nanolize[-_]seal[-_][0-9a-f]{32}", "nanolize-seal", str(place.get("word", "")))
    return {"status": status, "program": str(program) if program else None, "seconds": round(time.monotonic() - started, 3),
            "log_tail": common.tail(log), "places": places,
            "slowed": sorted(slowed), "knocked": sorted(knocked), "env": {},
            **({"missing": list(missing)} if missing else {})}


def _verifier(out):
    """The verifier's own files of a build, copied below ``out`` (again where a copy is not what this package
    holds): the directory they lie in."""
    directory = Path(out) / "verifier"
    directory.mkdir(parents=True, exist_ok=True)
    for name in (HEADER, RUNNER, LAUNCHER):
        data, copy = (ASSETS / name).read_bytes(), directory / name
        try:
            same = copy.read_bytes() == data
        except OSError:
            same = False
        if not same:
            temporary = copy.with_name(name + "." + str(os.getpid()) + ".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, copy)
    return directory


SEALED = "// nanolize-sealed "  # how the first line of a unit of the verifier's begins (the launcher reads it)
# What a unit writes down before and after the designed file: the header's macros as a designed file uses
# them, and the words they are made of, each alone and as a call. Where one of them is a macro of the tree's
# when the file ends, what is written down then is not what the header alone gives.
_SEAL_WORDS = ("NANOLIZE_FILE", "static", "const", "volatile", "char", "void", "int", "bool", "do", "if", "while", "return", "true",
               "false", "try", "catch", "throw", "nanolize", "failed", "failed_at", "entry", "registration", "add", "add_at", "std",
               "string")
_SEAL_TEXT = ("NANOLIZE_TEST(seal) NANOLIZE_CHECK(seal) NANOLIZE_THROWS(seal) NANOLIZE_SCENARIO(seal) NANOLIZE_BENCH(seal) "
              "NANOLIZE_SETUP(seal) " + " ".join(_SEAL_WORDS) + " " + " ".join(word + " (0)" for word in _SEAL_WORDS))


def _seal(out):
    """The build directory's own word: made once, by chance, and written nowhere but below ``out``, so that
    no file of a tree can name what a unit of the verifier's is sealed with."""
    path = Path(out) / "seal.json"
    word = _json(path, {}).get("word")
    if not (isinstance(word, str) and re.fullmatch(r"[0-9a-f]{32}", word)):
        word = secrets.token_hex(16)
        common.write_json(path, {"word": word})
    return word


def _included(path):
    """``path`` as the header name of an include line: between quotation marks, as it is written, in UTF-8. A
    compiler takes a header name as it stands (no escape is read in one), so a character that is not ASCII is
    written as itself. A quotation mark or a line break cannot stand in a header name at all: ValueError."""
    path = str(path)
    if any(character in path for character in '"\n\r'):
        raise ValueError("a path that holds a quotation mark or a line break cannot be named in an include line: "
                         + json.dumps(path))
    return '"' + path + '"'


def _unit(out, tree, verifier, file, word, written):
    """The verifier's unit of the designed ``file``, written below ``out`` (again where it is not what it would
    be now): the path of the unit. The unit takes the verifier's header by its own place before anything of
    the tree, then the designed file, and writes down before and after the file what the header's macros
    expand to (the launcher holds the two against the header alone: assets/cpp/slowcc). ``written`` says how
    a path of the build directory is written; the header and the file are named from the unit's own place
    where the build directory lies inside the tree, so that a tree that was copied has the same unit."""
    directory = Path(out) / "units"
    directory.mkdir(parents=True, exist_ok=True)
    unit = directory / (common.digest(file) + "-" + Path(file).name)
    inside = written(unit) != str(unit)
    header, designed = ((os.path.relpath(path, directory) if inside else str(path)) for path in (verifier / HEADER, tree / file))
    line = 1000 + int(word[:6], 16)
    capture = "static const char *const nanolize_seal_{word}_{which} = \"nanolize-seal-{word}-{which}\" NANOLIZE_SEAL_{word}({text});"
    text = "\n".join((
        SEALED + word,
        "// The verifier's unit of a designed file: the verifier's header first, the file, and what the header's",
        "// macros expand to, written down before the file and after it.",
        "#ifdef NANOLIZE_H",
        "#error \"the verifier's header was taken before the verifier's unit began\"",
        "#endif",
        "#include " + _included(header),
        "#define NANOLIZE_SEAL_" + word + "_(...) #__VA_ARGS__",
        "#define NANOLIZE_SEAL_" + word + "(...) NANOLIZE_SEAL_" + word + "_(__VA_ARGS__)",
        "#line %d \"nanolize-seal-%s\"" % (line, word),
        capture.format(word=word, which="before", text=_SEAL_TEXT),
        "#include " + _included(designed),
        "#line %d \"nanolize-seal-%s\"" % (line, word),
        capture.format(word=word, which="after", text=_SEAL_TEXT), ""))
    if not unit.is_file() or unit.read_text(encoding="utf-8") != text:
        unit.write_text(text, encoding="utf-8")
    return unit


def build(tree, spec, kind, files, out, *, slow=(), knock=(), jobs=None, env=None, timeout=None, execute=None):
    """Build the designed ``files`` (paths from ``tree``) of one ``kind`` with the runner into one program
    below ``out``: {"status": "built" | "failed" | "timed_out" | "unavailable", "program", "seconds",
    "log_tail", "places", "slowed", "knocked", "env"} (and "missing": the programs that are not there, where
    the status is "unavailable").

    The build is incremental in ``out``: a call with the same ``out`` and other ``files`` compiles the tree's
    files no second time, and one with the same files compiles nothing. Every program is started through
    ``execute`` (common.execute unless given). The program runs from the tree without help ("env" is {}).

    ``slow`` and ``knock`` are source files of the tree (units): compiled without optimisation, and with the
    hook. "slowed" and "knocked" name those of them that the program holds compiled so: a file the build does
    not compile at all is in neither. A file has one object, changed or not, so a tree whose marks change
    from one build to the next compiles the files whose marks changed and no other, and its build directory
    holds the same files as that of a tree nobody marked. "places" are the compiler's errors (common.places); the
    log's end is kept for whoever runs the verifier, never for an author."""
    started = time.monotonic()
    tree, out = Path(tree).resolve(), Path(out)
    spec = check_shell(spec)
    if kind not in languages.KINDS:
        raise ValueError(repr(kind) + " is no kind of designed file")
    files = [common.relative(file, "a designed file") for file in files]
    for file in files:
        if not (tree / file).is_file():
            raise ValueError("the designed file " + repr(file) + " is not in the tree")
    environment = dict(os.environ if env is None else env)
    found = available(spec, environment)
    if not found["ok"]:
        return _result("unavailable", started, missing=found["missing"])
    deadline = None if timeout is None else started + float(timeout)
    slow = sorted({common.relative(unit, "a unit to slow") for unit in slow})
    knock = sorted({common.relative(file, "a file to knock out") for file in knock})
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    execute = execute or common.execute
    verifier = _verifier(out)
    if spec["kind"] == "sources":
        return _build_sources(tree, spec, kind, files, out, verifier, slow, knock, jobs, environment, deadline, started, execute)
    return _build_cmake(tree, spec, kind, files, out, verifier, slow, knock, jobs, environment, deadline, started, execute)


# What the program defines in the place of what the runner calls.

# The reader: a program of its own (started as every program of a build is), which asks ``nm`` and answers in
# JSON. Its words: nm, the runner's object, the program, a directory to look for the defining file in ("" for
# none), then the shared libraries. What it answers: how many names the runner's object imports, whether the
# program's symbols are there at all (it holds the runner's own), and what defines a function of an imported
# name: [[the file, the name]]. A function that the program holds as its own alone (a small letter in nm's
# list) is one of two things: a function of one file (static), which no other file's call reaches, or one that
# every object of the program reaches and no library does (hidden visibility), which the runner's call does
# reach. The objects tell the two apart: there the second is a function of the whole program.
_READER = r'''
import json, os, subprocess, sys
nm, runner, program, where, libraries = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
def read(files, more=("-g",)):
    done = subprocess.run([nm, "-P", "-A", *more, *files], capture_output=True, text=True, errors="surrogateescape")
    found = []
    for line in done.stdout.splitlines():
        file, _, rest = line.rpartition(": ")
        words = rest.split()
        if file and len(words) >= 2:
            found.append((file, words[0].split("@")[0], words[1]))
    return found
own = read([runner])
imported = {name for _, name, kind in own if kind == "U"}
defined = {name for _, name, kind in own if kind == "T"}
CODE = ("T", "W", "i")
held = read([program], ())
taken = {name for _, name, kind in held if kind in CODE and name in imported}
alone = {name for _, name, kind in held if kind == "t" and name in imported}
found = []
if (taken or alone) and where:
    files = sorted(os.path.join(top, name) for top, _, names in os.walk(where) for name in names
                   if name.endswith((".o", ".obj", ".a")) and os.path.join(top, name) != runner)
    seen = set()
    for start in range(0, len(files), 200):
        for file, name, kind in read(files[start:start + 200]):
            if kind in CODE and name in taken | alone and name not in seen:
                seen.add(name)
                found.append([file, name])
found += [[program, name] for name in sorted(taken) if name not in {name for _, name in found}]
found.sort(key=lambda item: item[1])
if libraries:
    found += sorted({(file, name) for file, name, kind in read(libraries, ["-g", "-D"]) if kind in CODE and name in imported})
json.dump({"imports": len(imported), "seen": bool(defined) and defined <= {name for _, name, kind in held if kind in CODE or kind == "t"},
           "defined": found}, sys.stdout)
'''


class _Missing(Exception):
    """A program the toolkit needs for a build that is not on PATH: its name."""


def _libraries(directories):
    """The shared libraries that lie below ``directories``, each once (a name that links to another is that one)."""
    found = set()
    for directory in directories:
        for top, _, names in os.walk(directory):
            found.update(os.path.realpath(os.path.join(top, name)) for name in names
                         if re.search(r"\.so(\.[0-9]+)*\Z|\.dylib\Z", name) and os.path.isfile(os.path.join(top, name)))
    return sorted(found)


def _own(program, runner, where, libraries, tree, environment, execute, timeout=None):
    """Why the runner inside ``program`` does not call what it was compiled to call, or None. The runner and the
    tree's code are one program: a function of the C library that the runner calls (the one it tells a case's
    end with, the one it leaves with, its clock) is the tree's where the tree defines a function of that name,
    in an object of the program or in a shared library that stands before the C library. So the program and the
    tree's shared ``libraries`` are read with ``nm``, and none may define a function whose name the runner's
    object (``runner``) imports; the names are read from that object. ``where`` is the directory whose objects
    and archives are asked which of them holds a definition the program has. A program whose symbols were
    taken away cannot be read and is refused too. Raises _Missing where there is no ``nm`` on PATH."""
    nm = shutil.which("nm", path=environment.get("PATH"))
    if not nm:
        raise _Missing("nm")
    ran = execute([sys.executable, "-I", "-c", _READER, nm, str(runner), str(program), str(where or ""), *map(str, libraries)],
                  cwd=str(tree), env=environment, timeout=timeout)
    try:
        read = json.loads(ran["stdout"]) if ran["status"] == "passed" else None
    except ValueError:
        read = None
    if not isinstance(read, dict) or not read.get("imports"):
        return "what the program defines could not be read with nm: " + common.tellable(common.tail(common.said(ran)), tree)
    if not read.get("seen"):
        return "the program's symbols were taken away (a link option of the shell or of the project strips it): what it " \
               "defines in the place of the functions the verifier's runner calls cannot be read"
    if read.get("defined"):
        named = ", ".join(name + " (in " + common.tellable(os.path.basename(str(file)), tree) + ")" for file, name in read["defined"][:8])
        return "the tree defines a function that the verifier's runner calls: " + named + (
            ", and %d more" % (len(read["defined"]) - 8) if len(read["defined"]) > 8 else "") + \
            ": the runner would call the tree's in the place of the C library's"
    return None


# A word of a link that renames a symbol, puts another in its place, or starts the program elsewhere than at the
# runner's: the linker's own options (after -Wl, or -Xlinker), and the compiler's that hand one on.
_LINK_REFUSED = re.compile(r"--?wrap(=|\Z)|--?defsym(=|\Z)|--?allow-multiple-definition\Z|-z?muldefs\Z|muldefs\Z|--?entry(=|\Z)|-e\Z"
                           r"|-T\Z|-T(?!bss|data|text|ldata|rodata-segment)\S|--?script(=|\Z)|--?just-symbols(=|\Z)|-R\Z"
                           r"|-nostartfiles\Z|-nostdlib\Z|-nodefaultlibs\Z|--?dynamic-linker(=|\Z)|-e(?!xport-|xclude-|nable-|h-frame"
                           r"|mit-relocs|mbedded-relocs|rror-|ntry)\w")
_LINK_UNDEFINED = re.compile(r"(?:--?undefined|--?require-defined|-u)(?:=|\Z)?(.*)")
_RUNNER_NAME = re.compile(r"nanolize|\Amain\Z|__cyg_profile_func")


def _link_words(words):
    """The words of a link as the linker gets them: one that hands words on to it (-Wl,a,b; -Xlinker a) as those
    words, every other as itself."""
    found, handed = [], False
    for word in words:
        if handed:
            found.append(word)
            handed = False
        elif word == "-Xlinker":
            handed = True
        elif word.startswith("-Wl,"):
            found += [part for part in word[4:].split(",") if part]
        else:
            found.append(word)
    return found


def link_refused(words):
    """The first of the link's ``words`` that renames a symbol or puts another in the place of one, or None: a
    wrapped symbol (--wrap), a symbol defined on the command line (--defsym), several definitions allowed, another
    entry than the runner's, a linker script, a program without the system's start files, and a symbol of the
    runner's own that is asked for by name (-u). With such a word the verifier's program is no longer the
    runner and the designed files linked to the tree: the check a designed file makes can be a function of the
    tree's."""
    words = _link_words(words)
    for index, word in enumerate(words):
        if _LINK_REFUSED.match(word):
            return word
        asked = _LINK_UNDEFINED.fullmatch(word)
        if asked and _RUNNER_NAME.search(asked.group(1) or (words[index + 1] if index + 1 < len(words) else "")):
            return word
    return None


def _linked(build, target, tree):
    """Why the link of the program ``target`` is not the verifier's own, from CMake's record of it, or None: a
    word of the link line that a target of the tree hands on to whatever links it (link_refused), or a file
    among the link's inputs that is a text (the linker reads such a file as a script)."""
    reply = build / ".cmake" / "api" / "v1" / "reply"
    try:
        index = _json(sorted(reply.glob("index-*.json"))[-1], {})
        model = _json(reply / index["reply"]["codemodel-v2"]["jsonFile"], {})
        program = next(_json(reply / item["jsonFile"], {}) for item in model["configurations"][0]["targets"] if item["name"] == target)
        fragments = [str(item.get("fragment", "")) for item in program.get("link", {}).get("commandFragments", ())]
    except (IndexError, KeyError, TypeError, OSError, StopIteration):
        return "CMake wrote no record of the program it generated"
    words = []
    for fragment in fragments:
        try:
            words += shlex.split(fragment)
        except ValueError:
            words.append(fragment)
    word = link_refused(words)
    if word:
        return ("the program is linked with " + common.tellable(word, tree) + ", which a target of the tree hands on to what links "
                "it: an option that renames a symbol, puts another in its place or starts the program elsewhere")
    for word in words:
        path = os.path.join(build, word)
        if not word.startswith("-") and os.path.isfile(path):
            with open(path, "rb") as stream:
                head = stream.read(8)
            if not head.startswith((b"\x7fELF", b"!<arch>", b"!<thin>")) and b"\0" not in head:
                return ("the program is linked with " + common.tellable(word, tree) + ", a text among the link's inputs: "
                        "the linker reads it as a script")
    return None


def _refused(result, wrong):
    """``result`` (of a build that ended) as the failed build it is for the reason ``wrong``, at the build shell."""
    return {**result, "status": "failed", "program": None, "log_tail": common.tail(wrong),
            "places": [{"file": "the build shell", "line": None, "word": wrong}]}


# The ``sources`` shell.

def _prerequisites(rule):
    """The prerequisites of the make rule a compiler wrote with -MMD."""
    text = rule.replace("\\\n", " ")
    _, _, rest = text.partition(": ")
    return [name.replace("\\ ", " ").replace("$$", "$") for name in re.findall(r"(?:\\.|[^\s\\])+", rest)]


def _state(paths, tree):
    found = {}
    for path in paths:
        try:
            status = os.stat(path if os.path.isabs(path) else os.path.join(tree, path))
        except OSError:
            return None
        found[path] = [status.st_size, status.st_mtime_ns]
    return found


def _fresh(output, argv, tree, machine):
    """Whether ``output`` is what ``argv`` made on this ``machine`` (_machine) from files that are still what
    they were then. The record beside it (_made) holds the command as a digest: an option that a mark adds
    is written down nowhere in the build directory, which a case of the tree can read."""
    record = output.with_name(output.name + ".made")
    try:
        made = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return output.is_file() and made.get("command") == common.digest(argv) and made.get("machine") == machine \
        and made.get("files") is not None and made["files"] == _state(made["files"], tree)


def _made(output, argv, tree, inputs, machine):
    common.write_json(output.with_name(output.name + ".made"),
                      {"command": common.digest(argv), "machine": machine, "files": _state(inputs, tree)})


def _build_sources(tree, spec, kind, files, out, verifier, slow, knock, jobs, environment, deadline, started, execute):
    cc, cxx = _compiler("cc", environment), _compiler("c++", environment)
    machine = _machine(environment)
    inside = out == tree or str(out).startswith(str(tree) + os.sep)

    def written(path):
        """A path of the build directory as a compiler call names it: from the tree where it lies inside it."""
        return os.path.relpath(path, tree) if inside else str(path)

    objects = out / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    includes = [word for path in spec["include"] for word in ("-I", path)]
    designed = [flag for flag in spec["flags"] if not flag.startswith("-Werror")]
    steps = []  # (the object, the compiler call, the compiler, whether the leaf's hook is in the object)

    def step(source, compiler, words, name, changes=(), launched=False):
        # One object for a file, whatever its marks: a file that is compiled changed takes the place of the
        # plain one (its command is another, so it is compiled again), and nothing in the directory tells
        # a case that two ways of compiling a file exist.
        output = objects / (common.digest(name) + "-" + Path(name).name + ".o")
        dependencies = output.with_name(output.name + ".d")
        launcher = [sys.executable, "-I", written(verifier / LAUNCHER), *changes] if changes or launched else []
        # A file whose path begins with a dash would be read as an option of the compiler.
        source = "./" + source if source.startswith("-") else source
        steps.append((output, [*launcher, *words, "-MMD", "-MF", written(dependencies), "-c", source, "-o", written(output)],
                      compiler, "--knock" in changes))

    slowed, knocked = [], []
    for source in _sources(tree, spec):
        if source in files:
            continue
        changes = [*(["--slow"] if source in slow else []), *(["--knock"] if source in knock else [])]
        slowed += [source] if source in slow else []
        knocked += [source] if source in knock else []
        if source.lower().endswith(C_SUFFIXES):
            compiler, words = cc[0], [*cc, *(["-std=" + spec["std"]] if spec["std"] else [])]
        else:
            compiler, words = cxx[0], [*cxx, "-std=" + spec["cxx_std"]]
        step(source, compiler, [*words, *spec["flags"], *includes], source, changes)
    word = _seal(out)
    for file in files:
        # The verifier's directory stands before the tree's: a designed file's own line for the header finds
        # the verifier's (the launcher refuses the unit where a file of the tree is found instead).
        step(written(_unit(out, tree, verifier, file, word, written)), cxx[0],
             [*cxx, "-x", "c++", "-std=" + spec["cxx_std"], *designed, "-I", written(verifier), *includes,
              "-DNANOLIZE_FILE=" + json.dumps(file)], "designed/" + file, launched=True)
    step(written(verifier / RUNNER), cxx[0], [*cxx, "-std=" + spec["cxx_std"], "-O2", "-I", written(verifier),
                                              "-DNANOLIZE_KIND=" + json.dumps(kind)], "runner/" + kind)

    failed, timed_out, compiled = [], False, 0

    def left():
        return None if deadline is None else deadline - time.monotonic()

    def compile_one(item):
        output, argv, compiler, _ = item
        if _fresh(output, argv, tree, machine):
            return None
        if deadline is not None and left() <= 0:
            return {"status": "timed_out", "stdout": "", "stderr": ""}
        ran = execute(argv, cwd=str(tree), env=environment, timeout=left())
        if ran["status"] == "passed":
            rule = output.with_name(output.name + ".d")
            try:
                inputs = _prerequisites(rule.read_text(encoding="utf-8", errors="surrogateescape"))
            except OSError:
                inputs = [argv[-3]]  # the source alone
            _made(output, argv, tree, [compiler, *inputs], machine)
        return ran

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs or min(common.cores(), MAX_JOBS))) as pool:
        for ran in pool.map(compile_one, steps):
            if ran is None:
                continue
            compiled += 1
            if ran["status"] == "timed_out":
                timed_out = True
            elif ran["status"] != "passed":
                failed.append(common.said(ran))
    done = {"tree": tree, "slowed": slowed, "knocked": knocked, "verifier": verifier}
    if timed_out or failed:
        return _result("timed_out" if timed_out else "failed", started, log="\n".join(failed), **done)
    program = out / "bin" / (kind + "-" + common.digest(files))  # one program for these files, whatever the marks
    program.parent.mkdir(parents=True, exist_ok=True)
    # The objects with the hook stand last: of a function that several objects hold a copy of (an inline
    # function, a template), the linker keeps the first, and that is then one without the hook.
    ordered = ([written(output) for output, _, _, hooked in steps if not hooked]
               + [written(output) for output, _, _, hooked in steps if hooked])
    argv = [*cxx, *spec["flags"], *ordered, "-o", written(program), *spec["link"]]
    if compiled or not _fresh(program, argv, tree, machine):
        if deadline is not None and left() <= 0:
            return _result("timed_out", started, **done)
        ran = execute(argv, cwd=str(tree), env=environment, timeout=left())
        if ran["status"] != "passed":
            return _result("timed_out" if ran["status"] == "timed_out" else "failed", started, log=common.said(ran), **done)
        # What was linked is read before it is taken for built: a program that is refused is linked, and read, again.
        named = [word[2:] or spec["link"][index + 1:index + 2][0] for index, word in enumerate(spec["link"])
                 if word.startswith("-L") and (word[2:] or index + 1 < len(spec["link"]))]
        if deadline is not None and left() <= 0:
            return _result("timed_out", started, **done)
        try:
            wrong = _own(program, steps[-1][0], objects, _libraries(tree / name for name in named), tree, environment, execute, left())
        except _Missing as missing:
            return _result("unavailable", started, missing=[str(missing)])
        if wrong:
            return _refused(_result("failed", started, **done), wrong)
        _made(program, argv, tree, ordered, machine)
    return _result("built", started, program=program, **done)


# The ``cmake`` shell.

# An error of the configuration: where it is, and its message, which is the indented lines below.
# An error of the configuration with its place. CMake says why a file it was to read is not there on a line
# of its own, without a place, before the error of the command that asked for it: that line is the reason.
_CMAKE_ERROR = re.compile(r"^(?:CMake Error: (?P<why>[^\n]+)\n)?CMake Error at (?P<file>[^:\n]+):(?P<line>\d+) \([^)\n]*\):\n"
                          r"(?P<word>(?:[ \t]+[^\n]*\n|[ \t]*\n)*)", re.M)


def _quoted(text):
    """``text`` as one argument of a CMake command, whatever it holds (a bracket argument)."""
    text = str(text)
    level = next(level for level in range(1, 64) if "]" + "=" * level + "]" not in text)
    return "[" + "=" * level + "[" + text + "]" + "=" * level + "]"


# The end of the shell project: every target that compiles, the tree's and the verifier's, gets the launcher
# as its own property, and nothing else in front of its compilers. A project that names a launcher of its
# own would otherwise take the verifier's place: as the launcher of a target (CMAKE_<LANG>_COMPILER_LAUNCHER),
# or as a word in front of every compile rule (RULE_LAUNCH_COMPILE: a compiler cache there answers from its
# cache without starting the launcher), and a slowdown or a knockout would change nothing of its files.
# The word is taken away at the target, where CMake looks first: that stands before a directory's and
# before the one a project sets for its whole build.
# A target is also compiled file by file: a project that compiles several sources as one (a unity build)
# shows the launcher no file of its own, and none of them could be compiled changed.
_LAUNCH = """function(nanolize_launch directory)
  get_property(found DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(item IN LISTS found)
    get_target_property(kind ${item} TYPE)
    if(NOT kind STREQUAL "INTERFACE_LIBRARY" AND NOT kind STREQUAL "UTILITY")
      set_target_properties(${item} PROPERTIES C_COMPILER_LAUNCHER "${NANOLIZE_LAUNCHER}" CXX_COMPILER_LAUNCHER "${NANOLIZE_LAUNCHER}"
                            RULE_LAUNCH_COMPILE "" UNITY_BUILD OFF)
    endif()
  endforeach()
  get_property(below DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(item IN LISTS below)
    nanolize_launch("${item}")
  endforeach()
endfunction()
nanolize_launch("${CMAKE_CURRENT_SOURCE_DIR}")"""


def _shell_project(tree, spec, programs, verifier, launcher=(), units=None):
    """The text of the verifier's CMake project for ``tree``: the tree as a subdirectory with the shell's
    cache options, for each of ``programs`` ({target: {"kind", "files"}}) an executable of its designed
    files (each as the verifier's unit of it, ``units``: {file: unit}) and the runner of its kind, linked to
    the shell's targets, and ``launcher`` (the words that start the verifier's compiler launcher) in front
    of the compilers of every target."""
    units = units or {}
    lines = ["# Written by nanolize: the build shell of the verifier's designed files. It is written again by every build.",
             "cmake_minimum_required(VERSION 3.14)", "project(nanolize_shell C CXX)"]
    for name, value in sorted(spec["options"].items()):
        lines.append("set(" + name + " " + _quoted(value) + " CACHE STRING \"\" FORCE)")
    lines.append("add_subdirectory(" + _quoted(tree / spec["subdirectory"]) + " tree)")
    for target in spec["targets"]:
        # Said here, where the configuration ends with it; a name CMake does not know is else a library to
        # look for, and the mistake shows as a linker's "cannot find".
        lines += ["if(NOT TARGET " + target + ")",
                  "  message(FATAL_ERROR " + _quoted("the build shell names the target " + target + ", which the project does not define") + ")",
                  "endif()"]
    for kind in sorted({program["kind"] for program in programs.values()}):
        runner = "nanolize_runner_" + kind
        lines += ["add_library(" + runner + " OBJECT " + _quoted(verifier / RUNNER) + ")",
                  "target_compile_definitions(" + runner + " PRIVATE " + _quoted("NANOLIZE_KIND=" + json.dumps(kind)) + ")",
                  "target_compile_features(" + runner + " PRIVATE cxx_std_11)"]
    for target, program in sorted(programs.items()):
        sources = [_quoted(units.get(file) or tree / file) for file in program["files"]]
        lines.append("add_executable(" + target + " " + " ".join(sources) + " $<TARGET_OBJECTS:nanolize_runner_" + program["kind"] + ">)")
        for file, source in zip(program["files"], sources):
            lines.append("set_source_files_properties(" + source + " PROPERTIES LANGUAGE CXX COMPILE_DEFINITIONS "
                         + _quoted("NANOLIZE_FILE=" + json.dumps(file)) + ")")
        lines += ["target_include_directories(" + target + " PRIVATE " + _quoted(verifier) + ")",
                  "target_link_libraries(" + target + " PRIVATE " + " ".join(spec["targets"]) + ")",
                  "target_compile_features(" + target + " PRIVATE cxx_std_17)",
                  "set_target_properties(" + target + " PROPERTIES RUNTIME_OUTPUT_DIRECTORY \"${CMAKE_BINARY_DIR}/programs\")"]
    if launcher:
        lines += ["set(NANOLIZE_LAUNCHER " + " ".join(_quoted(word) for word in launcher) + ")", _LAUNCH]
    return "\n".join(lines) + "\n"


def _json(path, default):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


FORMAT = 4  # of what a cmake build keeps below its directory: one of another format is not taken over


def _how(word, name, how):
    """How the file ``name`` was compiled (the launcher's words: none, "slow", "knock", both), as the build
    directory keeps it: a digest with the directory's own ``word``. The record says of every file whether it
    is compiled as it is wanted now, and of none in words that it was compiled changed."""
    return common.digest(word, name, sorted(part for part in re.split(r"[+\s]+", str(how)) if part and part != "plain"))


def _compiled(known, log, word):
    """What the launcher compiled, by source file: ``known`` ({file: {"how", "objects"}}) with the lines of
    its ``log`` since (how the file was compiled, the file, the object): the last way a file was compiled
    (_how, with the build directory's ``word``), and every object it was compiled to."""
    found = {name: {"how": str(entry.get("how", "")), "objects": list(entry.get("objects", ()))}
             for name, entry in known.items() if isinstance(entry, dict)}
    try:
        lines = Path(log).read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        lines = []
    for line in lines:
        how, _, rest = line.partition("\t")
        name, _, target = rest.partition("\t")
        if name:
            entry = found.setdefault(name, {"how": "", "objects": []})
            entry["how"] = _how(word, name, how)
            if target and target not in entry["objects"]:
                entry["objects"].append(target)
    return found


def _held(build, target, kind, units, verifier):
    """Why the program ``target`` is not the one the verifier asked for, from CMake's own record of what it
    generated (its file API), or None. The tree's build files run inside the verifier's project: they can
    define a command of CMake's again, or put code off to the end, so that the program is built from other
    sources. So the record is read after the build, and three things are held: the program is an executable;
    every unit of the verifier's (``units``: of the designed files) is a source of it, and the one object of
    the runner's library is among its sources; and that library compiles the verifier's runner alone.

    Not that the program has no other source: a library of the tree may hand a source or an object on to
    whoever links it (target_sources(INTERFACE), $<TARGET_OBJECTS>), which is the project's own code like the
    members of the library itself."""
    reply = build / ".cmake" / "api" / "v1" / "reply"
    try:
        index = _json(sorted(reply.glob("index-*.json"))[-1], {})
        model = _json(reply / index["reply"]["codemodel-v2"]["jsonFile"], {})
        targets = {item["name"]: _json(reply / item["jsonFile"], {}) for item in model["configurations"][0]["targets"]}
        program, runner = targets[target], targets["nanolize_runner_" + kind]
        top = model["paths"]["source"]
    except (IndexError, KeyError, TypeError, OSError):
        return "CMake wrote no record of the program it generated"

    def real(source):
        return os.path.realpath(os.path.join(top, source.get("path", "")))

    own = {real(source) for source in program.get("sources", ()) if not source.get("isGenerated")}
    objects = os.path.realpath(build / "CMakeFiles" / ("nanolize_runner_" + kind + ".dir")) + os.sep
    made = [real(source) for source in program.get("sources", ()) if source.get("isGenerated")]
    if program.get("type") != "EXECUTABLE" or not {os.path.realpath(unit) for unit in units} <= own:
        return "the program is not built from the verifier's units of the designed files"
    if len([source for source in made if source.startswith(objects)]) != 1:
        return "the program is not built with the one object of the verifier's runner"
    if runner.get("type") != "OBJECT_LIBRARY" or [real(source) for source in runner.get("sources", ())] != [os.path.realpath(verifier / RUNNER)]:
        return "the runner the program is built with is not the verifier's alone"
    return None


def _digest(path):
    """The SHA-256 of the file ``path``, "" for one that cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _read_record(place):
    """What the launcher read of the verifier's own files, by the object each was compiled to: what the build
    directory ``place`` keeps ({object: {"source", "read", "header", "object"}}: the file, the digest of its
    bytes as the launcher read them, that of the header a unit took, and the digest of the object once a build
    ended with it) with the lines the launcher wrote since. The last compile to an object is the one that
    counts, and an object that is gone has no record."""
    kept = {name: entry for name, entry in _json(place / "read.json", {}).items() if isinstance(entry, dict)}
    log = place / "read.log"
    try:
        lines = log.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split("\t")
        if len(parts) == 4 and parts[1]:
            kept[os.path.realpath(parts[1])] = {"source": parts[0], "read": parts[2], "header": parts[3], "object": None}
    kept = {name: entry for name, entry in kept.items() if os.path.isfile(name)}
    common.write_json(place / "read.json", kept)
    log.write_text("", encoding="utf-8")
    return kept


def _launched(place, build, target, kind, units, verifier):
    """Why a file of the verifier's that the program ``target`` is compiled from was not compiled as the
    verifier wrote it, or None. A tree's build files run inside the verifier's build and may write what the
    build directory holds: a unit of the verifier's written again takes another file in the designed file's
    place, and a target whose launcher was taken away is compiled with no seal. So the launcher writes down
    the digest of every file of the verifier's it reads (assets/cpp/slowcc), and after the build three things
    are held of each unit (``units``: {designed file: (the unit, the digest of what the verifier wrote)}) and
    of the runner: its object in the program's own directory has exactly one record; the record's digests are
    those of the verifier's file (and, for a unit, of the verifier's header); and an object that was not
    compiled at this build is the one a record was kept of. No record is a file compiled without the launcher.
    The verifier's own three files are also still what this package holds."""
    for name in (HEADER, RUNNER, LAUNCHER):
        if _digest(verifier / name) != _digest(ASSETS / name):
            return "the verifier's " + name + " was written again while the build ran"
    kept = _read_record(place)
    held = [("the verifier's unit of " + file, unit, target, written, _digest(ASSETS / HEADER)) for file, (unit, written) in units.items()]
    held.append(("the verifier's runner", verifier / RUNNER, "nanolize_runner_" + kind, _digest(ASSETS / RUNNER), ""))
    wrong = None
    for what, source, owner, written, header in held:
        directory = os.path.realpath(build / "CMakeFiles" / (owner + ".dir")) + os.sep
        found = [(name, entry) for name, entry in kept.items()
                 if name.startswith(directory) and entry.get("source") == os.path.realpath(source)]
        if not found:
            wrong = what + " was compiled without the verifier's launcher"
        elif len(found) > 1:
            wrong = what + " was compiled more than once for the one program"
        elif (found[0][1].get("read"), found[0][1].get("header")) != (written, header):
            wrong = what + " was not the file the verifier wrote when it was compiled"
        elif found[0][1].get("object") not in (None, _digest(found[0][0])):
            wrong = what + " was compiled again without the verifier's launcher"
        if wrong:
            break
        found[0][1]["object"] = _digest(found[0][0])
    common.write_json(place / "read.json", kept)
    return wrong


def _build_cmake(tree, spec, kind, files, out, verifier, slow, knock, jobs, environment, deadline, started, execute):
    path = environment.get("PATH")
    generator = spec["generator"] or ("Ninja" if shutil.which("ninja", path=path) else "Unix Makefiles")
    # A directory for the shell and for the machine: what another machine built in a directory both reach
    # stays its own.
    place = out / ("cmake-" + common.digest(spec, _machine(environment), FORMAT))
    here = {"directory": str(place), "tree": str(tree)}
    if place.exists() and _json(place / "place.json", {}) != here:
        # CMake's build directory names the place it was made in: one that was made elsewhere is started again.
        shutil.rmtree(place)
    shell, build = place / "shell", place / "build"
    shell.mkdir(parents=True, exist_ok=True)
    common.write_json(place / "place.json", here)
    common.write_json(place / SHELL_OF, {"shell": common.digest(spec)})  # which shell: units finds the place by it

    # The programs this project holds: the ones it was asked for whose designed files are still there.
    programs = {target: program for target, program in _json(place / "programs.json", {}).items()
                if isinstance(program, dict) and all((tree / file).is_file() for file in program.get("files", ()))}
    target = "nanolize_" + kind + "_" + common.digest(files)
    programs[target] = {"kind": kind, "files": files}
    common.write_json(place / "programs.json", programs)
    launcher = [sys.executable, "-I", str(verifier / LAUNCHER)]
    word = _seal(out)
    units = {file: _unit(out, tree, verifier, file, word, str) for program in programs.values() for file in program["files"]}
    written = {file: (units[file], _digest(units[file])) for file in files}  # before anything of the tree runs
    text = _shell_project(tree, spec, programs, verifier, launcher, units)
    lists = shell / "CMakeLists.txt"
    if not lists.is_file() or lists.read_text(encoding="utf-8") != text:
        lists.write_text(text, encoding="utf-8")

    # What is compiled changed: the launcher reads it from the marks file, and writes every compile to its
    # log: how the file was compiled, and to which object. The objects of the files whose marks are not what
    # they were at the last build are removed by that record, the verifier's own (not by what the build
    # system says of its compiler calls, which a project can switch off), so that those are compiled again.
    # The launcher's marks file is there while the build runs and is removed with its end (ended): a case of
    # the tree, which runs afterwards, finds none; and the record keeps how a file was compiled as a digest.
    marks, log, state = place / "marks.json", place / "compiled.log", place / "compiled.json"
    wanted = {"slow": sorted(os.path.realpath(tree / unit) for unit in slow),
              "knock": sorted(os.path.realpath(tree / file) for file in knock), "log": str(log), "read": str(place / "read.log")}
    asked = {name: " ".join(how for how in ("slow", "knock") if name in wanted[how]) for name in (*wanted["slow"], *wanted["knock"])}
    compiled = _compiled(_json(state, {}), log, word)
    for name in [name for name, entry in compiled.items() if entry["how"] != _how(word, name, asked.get(name, ""))]:
        for item in compiled.pop(name)["objects"]:
            if os.path.isfile(item):
                os.unlink(item)
    common.write_json(marks, wanted)
    common.write_json(state, compiled)
    log.write_text("", encoding="utf-8")
    environment = {**environment, MARKS: str(marks)}
    # The launcher is named to the configuration too: a project that asks whether one is named, before it
    # names its own, finds the verifier's.
    configure = [shutil.which("cmake", path=path) or "cmake", "-S", str(shell), "-B", str(build), "-G", generator, *spec["configure"],
                 "-DCMAKE_C_COMPILER_LAUNCHER=" + ";".join(launcher), "-DCMAKE_CXX_COMPILER_LAUNCHER=" + ";".join(launcher)]
    # CMake is asked for its own record of what it generates (its file API): the program is held against it.
    (build / ".cmake" / "api" / "v1" / "query").mkdir(parents=True, exist_ok=True)
    (build / ".cmake" / "api" / "v1" / "query" / "codemodel-v2").write_text("", encoding="utf-8")

    def left():
        return None if deadline is None else deadline - time.monotonic()

    def changed():
        """(slowed, knocked): the marked files the launcher compiled changed, at this build or at an earlier one
        whose object still stands."""
        found = _compiled(compiled, log, word)
        compiled.clear()
        compiled.update(found)
        common.write_json(state, compiled)
        log.write_text("", encoding="utf-8")
        marks.unlink(missing_ok=True)

        def so(file, how):
            name = os.path.realpath(tree / file)
            return compiled.get(name, {}).get("how") in (_how(word, name, how), _how(word, name, "slow knock"))
        return [unit for unit in slow if so(unit, "slow")], [file for file in knock if so(file, "knock")]

    def ended(status, log_text="", program=None):
        slowed, knocked = changed()
        result = _result(status, started, program=program, log=log_text, tree=tree, slowed=slowed, knocked=knocked, verifier=verifier)
        if status == "failed":
            known = {str(lists): "the build shell"}
            for match in _CMAKE_ERROR.finditer(log_text):
                # CMake names a file of the project it configures from that project's directory: the verifier's.
                named = match.group("file")
                place_of = {"file": common._told(named if os.path.isabs(named) else str(shell / named), tree, os.path.realpath(tree), known),
                            "line": int(match.group("line")),
                            "word": common.tellable(" ".join(((match.group("why") or "") + " " + match.group("word")).split()), tree)}
                if place_of not in result["places"] and len(result["places"]) < common.MAX_PLACES:
                    result["places"].append(place_of)
        return result

    if not (build / "CMakeCache.txt").is_file() or _json(place / "configured.json", []) != configure:
        if deadline is not None and left() <= 0:
            return ended("timed_out")
        ran = execute(configure, cwd=str(tree), env=environment, timeout=left())
        if ran["status"] != "passed":
            return ended("timed_out" if ran["status"] == "timed_out" else "failed", common.said(ran))
        common.write_json(place / "configured.json", configure)
    if deadline is not None and left() <= 0:
        return ended("timed_out")
    ran = execute([configure[0], "--build", str(build), "--target", target, "-j", str(max(1, jobs or min(common.cores(), MAX_JOBS)))],
                  cwd=str(tree), env=environment, timeout=left())
    if ran["status"] != "passed":
        return ended("timed_out" if ran["status"] == "timed_out" else "failed", common.said(ran))
    program = build / "programs" / target
    if not program.is_file():
        return ended("failed", "the build ended without the program " + target)
    wrong = _held(build, target, kind, [units[file] for file in files], verifier) or _launched(place, build, target, kind, written, verifier)
    if wrong:
        refused = ended("failed", wrong)
        refused["places"] = [{"file": "the build shell", "line": None, "word": wrong + ": a build file of the tree changed "
                              "what the verifier's project builds"}]
        return refused
    wrong = _linked(build, target, tree)
    if wrong:
        return _refused(ended("failed", wrong), wrong)
    # What the program defines is read once for a program and its libraries as they are: a build that links
    # nothing starts the build tool alone.
    objects = sorted((build / "CMakeFiles" / ("nanolize_runner_" + kind + ".dir")).rglob("*.o*"))
    libraries = _libraries([build])
    read, now = _json(place / "own.json", {}), common.digest(_digest(program), [_digest(path) for path in objects], [[path, _digest(path)] for path in libraries])
    if read.get(target) != now:
        if deadline is not None and left() <= 0:
            return ended("timed_out")
        try:
            wrong = "the object of the verifier's runner is not where CMake keeps it" if len(objects) != 1 else _own(
                program, objects[0], build, libraries, tree, environment, execute, left())
        except _Missing as missing:
            changed()
            return _result("unavailable", started, missing=[str(missing)])
        if wrong:
            return _refused(ended("failed", wrong), wrong)
        common.write_json(place / "own.json", {**read, target: now})
    return ended("built", program=program)


# What a designed file's text shows.

_MACROS = {"test": "TEST", "scenario": "SCENARIO", "benchmark": "BENCH"}
_PREFIXES = {"test": "test_", "scenario": "scenario_", "benchmark": "bench_"}
_REGISTRATION = re.compile(r"(?:^|[;}])[ \t]*NANOLIZE_(TEST|SCENARIO|BENCH|SETUP)[ \t]*\([ \t]*([A-Za-z_][A-Za-z0-9_]*)[ \t]*\)", re.M)
_COMMENT = re.compile(r"[ \t]*//(.*)")
_MAIN = re.compile(r"(?<![\w.>:])main\s*\(")
_PROCESS = re.compile(r"(?<![\w])(fork|vfork|system|popen|posix_spawnp?|execl|execlp|execle|execv|execvp|execvpe|execve|"
                      r"fexecve|daemon|CreateProcess[AW]?|WinExec|ShellExecute(?:Ex)?[AW]?)\s*\(")
_SOCKET = re.compile(r"(?<![\w])(socket|socketpair|getaddrinfo|gethostbyname|WSAStartup)\s*\(")
_NETWORK_HEADER = re.compile(r"^[ \t]*#[ \t]*include[ \t]*[<\"]((?:sys/socket|netdb|arpa/inet|winsock2?|ws2tcpip)\.h|netinet/[^>\"]*|curl/[^>\"]*)[>\"]", re.M)
_HOOK = re.compile(r"__cyg_profile_func|no_instrument_function")
# The verifier's own directories: in a tree, where it builds (the package's RUNTIME), and beside a tree, where it
# keeps what of the tree is built changed (the package's MARKS). A case runs in the tree, and a designed file of
# any kind (a benchmark file too) that read either could tell a build whose leaf is knocked out or slowed from a
# plain one, and fail or be slow on purpose without entering the leaf. A confined case cannot open the marks and
# the build directory names none; this is said of the file's text before anything is built.
VERIFIER_NAMES = (".nanolize-compiled", ".nanolize-marks")
_HEADER_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*[<\"](?:[^>\"]*/)?nanolize\.h[>\"]", re.M)


def _code(text):
    """``text`` with what is no code made blank, line for line: comments, and the content of string and
    character literals (a raw string's too). So a word that is found is a word of the program, and a line
    number is the file's."""
    out, index, size = [], 0, len(text)

    def blank(upto):
        nonlocal index
        out.append("".join(character if character == "\n" else " " for character in text[index:upto]))
        index = upto

    while index < size:
        character = text[index]
        if text.startswith("//", index):
            end = text.find("\n", index)
            blank(size if end < 0 else end)
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            blank(size if end < 0 else end + 2)
        elif character == '"' and _RAW.search(text[max(0, index - 4):index]):
            opened = text.find("(", index)
            closing = ")" + text[index + 1:opened] + '"' if opened >= 0 else None
            end = text.find(closing, opened) if closing else -1
            out.append('"')
            index += 1
            blank(size if end < 0 else end + len(closing) - 1)
            if end >= 0:
                out.append('"')
                index += 1
        elif character == "'" and index > 0 and text[index - 1].isalnum() and text[index + 1:index + 2].isalnum():
            out.append(character)  # a separator of digits (1'000), no start of a character
            index += 1
        elif character in "\"'":
            end = index + 1
            while end < size and text[end] != character and text[end] != "\n":
                end += 2 if text[end] == "\\" else 1
            out.append(character)
            index += 1
            blank(min(end, size))
            if end < size and text[end] == character:
                out.append(character)
                index += 1
        else:
            out.append(character)
            index += 1
    return "".join(out)


_RAW = re.compile(r"(?:^|[^A-Za-z0-9_])(?:u8|u|U|L)?R\Z")  # what stands in front of a raw string's quote
_IF = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")


def _live(code):
    """``code`` (comments and strings blank already) with the lines a preprocessor never passes on made
    blank: what stands between ``#if 0`` and its ``#else`` or ``#endif``. Other conditions are not judged:
    their lines stay."""
    lines, dead = code.split("\n"), []  # dead: for every open #if, whether its lines are left out
    for number, line in enumerate(lines):
        match = _IF.match(line)
        if match:
            word, rest = match.group(1), match.group(2).strip()
            if word in ("if", "ifdef", "ifndef"):
                dead.append(word == "if" and rest == "0")
            elif word in ("elif", "else") and dead:
                dead[-1] = False if dead[-1] else dead[-1]
            elif word == "endif" and dead:
                dead.pop()
        elif any(dead):
            lines[number] = ""
    return "\n".join(lines)


def _registered(text):
    """Every registration of ``text``: [(macro, name, line)], in the order of the file."""
    code = _live(_code(text))
    return [(match.group(1), match.group(2), code.count("\n", 0, match.start()) + 1) for match in _REGISTRATION.finditer(code)]


def _sentence(lines, line):
    """The comment directly above line ``line`` (counted from 1): its ``//`` lines without the slashes, joined
    by line breaks; "" where the line above is no such comment."""
    found, index = [], line - 2
    while index >= 0:
        match = _COMMENT.fullmatch(lines[index])
        if not match:
            break
        found.append(match.group(1).strip())
        index -= 1
    return "\n".join(reversed(found))


def cases(kind, text):
    """What the designed file ``text`` of ``kind`` registers, read from its text without compiling:
    [{"name", "sentence", "line"}] in the order of the file. ``name`` is the case as a report calls it
    (``test_<name>``, ``scenario_<name>``, ``bench_<name>``). ``sentence`` is the comment directly above the
    registration (its ``//`` lines; a benchmark's may hold ``claim: <id>`` lines), for a benchmark with no
    comment of its own the one above its NANOLIZE_SETUP; "" where there is none."""
    if kind not in _MACROS:
        raise ValueError(repr(kind) + " is no kind of designed file")
    lines = text.split("\n")
    registered = _registered(text)
    setups = {name: line for macro, name, line in registered if macro == "SETUP"}
    found = []
    for macro, name, line in registered:
        if macro != _MACROS[kind]:
            continue
        sentence = _sentence(lines, line)
        if not sentence and kind == "benchmark" and name in setups:
            sentence = _sentence(lines, setups[name])
        found.append({"name": _PREFIXES[kind] + name, "sentence": sentence, "line": line})
    return found


def check_file(kind, text):
    """Why the designed file ``text`` of ``kind`` is refused before any build: a list of reasons, [] for a
    file that may be built. It is refused where it registers no case of its kind, registers one of another
    kind or a name twice, does not include the verifier's header, defines a ``main`` (the runner is the
    program), starts a process, opens a socket, names the knockout's hook, or names a directory of the
    verifier's own (VERIFIER_NAMES). What it includes of the project is not judged here.

    A reason is a sentence a test designer reads when its file is refused, so each is an entry of the
    catalog (test_designer.feedback.static.cpp.*), read when a file is checked and not when this module is
    imported."""
    from .. import prompts

    if kind not in _MACROS:
        raise ValueError(repr(kind) + " is no kind of designed file")
    code = _live(_code(text))
    registered = _registered(text)
    own = [name for macro, name, _ in registered if macro == _MACROS[kind]]
    reasons = []
    if not own:
        reasons.append(prompts.render("test_designer.feedback.static.cpp.no_case", kind=kind, macro=_MACROS[kind]))
    allowed = {_MACROS[kind], *(("SETUP",) if kind == "benchmark" else ())}
    others = sorted({"NANOLIZE_" + macro for macro, _, _ in registered if macro not in allowed})
    if others:
        reasons.append(prompts.render("test_designer.feedback.static.cpp.other_kind", macros=", ".join(others), kind=kind))
    for macro in sorted(allowed):
        names = [name for other, name, _ in registered if other == macro]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            reasons.append(prompts.render("test_designer.feedback.static.cpp.name_twice", macro=macro, names=", ".join(twice[:5])))
    if kind == "benchmark":
        alone = sorted({name for macro, name, _ in registered if macro == "SETUP"} - set(own))
        if alone:
            reasons.append(prompts.render("test_designer.feedback.static.cpp.setup_alone", names=", ".join(alone[:5])))
    # The include line is looked for in the text itself: the name stands between quotes.
    if not _HEADER_INCLUDE.search(text):
        reasons.append(prompts.text("test_designer.feedback.static.cpp.no_header"))
    if _MAIN.search(code):
        reasons.append(prompts.text("test_designer.feedback.static.cpp.main"))
    started = sorted({match.group(1) for match in _PROCESS.finditer(code)})
    if started:
        reasons.append(prompts.render("test_designer.feedback.static.cpp.process", names=", ".join(started[:5])))
    opened = sorted({match.group(1) for match in _SOCKET.finditer(code)} | {match.group(1) for match in _NETWORK_HEADER.finditer(text)})
    if opened:
        reasons.append(prompts.render("test_designer.feedback.static.cpp.connection", names=", ".join(opened[:5])))
    if _HOOK.search(code):
        reasons.append(prompts.text("test_designer.feedback.static.cpp.hook"))
    # In the text itself, strings and comments included: a path stands between quotes.
    named = [name for name in VERIFIER_NAMES if name in text]
    if named:
        reasons.append(prompts.render("test_designer.feedback.static.cpp.verifier_directory", names=", ".join(named)))
    return reasons


# What a file of a tree reaches for when it names the verifier's own: the header's macros and names, the hook,
# the files and the seal of a build; in a build file also a command of CMake's defined again, code put off to
# the end of the configuration, and a launcher in front of the compilers.
_REACH = (("the verifier's macros", re.compile(r"NANOLIZE_[A-Z]")),
          ("the verifier's names", re.compile(r"nanolize\s*::|namespace\s+nanolize\b|nanolize_(?:runner|seal|launch|test|scenario|bench|setup|entry|registration)")),
          ("the verifier's files", re.compile(r"nanolize\.h\b|nanolize_runner\.cpp|\.nanolize-compiled|slowcc\b|nanolize-seal")),
          ("the hook of the knockout", re.compile(r"__cyg_profile_func|no_instrument_function")))
_REACH_BUILD = (("a command of CMake's defined again", re.compile(
                    r"(?i)\b(?:function|macro)\s*\(\s*(?:add_executable|add_library|target_link_libraries|target_sources|"
                    r"set_target_properties|set_property|target_compile_definitions|target_compile_options|"
                    r"target_include_directories|add_subdirectory|set_source_files_properties|project|message)\b")),
                ("code put off to the end of the configuration", re.compile(r"(?i)\bcmake_language\s*\(\s*DEFER\b")),
                ("a word in front of the compilers", re.compile(r"RULE_LAUNCH_(?:COMPILE|LINK)|_COMPILER_LAUNCHER\b|_LINKER_LAUNCHER\b")))


# The verifier's name as a word of its own (no part of a file's or a directory's name, which the files' rule reads).
_REACH_WORD = re.compile(r"(?<![A-Za-z0-9_.\-])nanolize(?![A-Za-z0-9_.\-])")


def _spoken(text):
    """``text`` as a compiler takes its words: a line that ends with a backslash is one line with the next, and
    a comment is a blank. What a string holds stays. So a word that is written across two lines, or with a
    comment inside what a rule reads as one phrase, is found as the word it is."""
    text = re.sub(r"\\\r?\n", "", text)
    out, index, size = [], 0, len(text)
    while index < size:
        character = text[index]
        if text.startswith("//", index):
            end = text.find("\n", index)
            index = size if end < 0 else end
            out.append(" ")
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = size if end < 0 else end + 2
            out.append(" ")
        elif character in "\"'" and not (character == "'" and index > 0 and text[index - 1].isalnum()):
            end = index + 1
            while end < size and text[end] != character and text[end] != "\n":
                end += 2 if text[end] == "\\" else 1
            out.append(text[index:end + 1])
            index = end + 1
        else:
            out.append(character)
            index += 1
    return "".join(out)


def reach(text, build_file=False):
    """Why a file of a tree is one that reaches for the verifier's machinery: a list of what it names, [] for
    a file that names none of it. ``text`` is the file's text (a source file or a header; with ``build_file``
    a CMakeLists.txt or a ``.cmake`` file). A candidate's file that does is a fault of the candidate, as a
    Python candidate's that names the test machinery is: a designed file's checks are only worth what the
    header that defines them is, and a tree that defines them again, or builds the program its own way, passes
    without the work. The toolkit refuses what it can see at a build (a file named as the header, a macro
    defined again); this says it of the text, before any build.

    The text is read with its spliced lines joined and its comments left out (_spoken), and the verifier's name
    is a reach wherever it stands as a word of its own: also where a macro carries it to the place of a
    namespace's name. A name that the preprocessor only puts together (two halves pasted with ##) is not told
    by any reading of the text; what a check calls does not depend on it (the header calls the runner by an
    address read at run time: assets/cpp/nanolize.h)."""
    spoken = _spoken(text)
    found = [what for what, pattern in _REACH
             if pattern.search(text) or pattern.search(spoken) or what == "the verifier's names" and _REACH_WORD.search(spoken)]
    if build_file:
        found += [what for what, pattern in _REACH_BUILD if pattern.search(text) or pattern.search(spoken)]
    return found
