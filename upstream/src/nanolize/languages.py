# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The languages a job has generators for, and the language of a leaf.

A job designs three kinds of files for a selected leaf: test files, scenario files and (with performance
acceptance on) benchmark files. Which generator writes them is decided by the leaf's own language, never by
the selection as a whole: a Python leaf is asked of the Python generator and a C++ leaf of the C++ one, also
where they stand in one selection. The table (languages.json, beside this file) names for each language:

- ``suffixes`` and ``headers``: its source files, and those of them that only declare (a C header, a type
  declaration): a header is the language's file and no unit that is compiled alone;
- ``generators``: for each kind ("test", "scenario", "benchmark") which generator there is: "native" (the code
  that exists for Python and Node), "compiled" (nanolize.compiled: a build shell and the verifier's runner),
  "node" (the benchmark runner for ES modules), or none;
- ``files``: how a designed file of each kind is named, and ``other_files`` the other names one may have
  (a Node project's benchmark file is ``bench_<stem>.timed.js`` where its designed tests run under Jest):
  such a file is read as its kind, and the name a kind is written with by default stays the first;
- ``toolkit``: the toolkit of nanolize.compiled that builds and changes its code, for a compiled language;
- ``slow_unit`` and ``knock_unit``: what of a leaf a slowdown and a knockout change alone ("function", "file",
  "crate", "package"): evidence is as fine as that unit.

Nothing here reads a file or the ecosystems' table: the answers come from names and, where a caller has them,
from sizes. ecosystems.py keeps saying what an install, a test runner and a lock file are.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType

PYTHON, NODE, CPP, RUST, GO = "python", "node", "cpp", "rust", "go"
KINDS = ("test", "scenario", "benchmark")
GENERATORS = ("native", "compiled", "node")
UNITS = ("function", "file", "crate", "package")
# A leaf is Python's where so much of its own source is Python (by size, or by files where no size is known):
# below it the leaf's Python files are scripts beside code of another language, and that language is asked.
PYTHON_FLOOR = 0.10
_SUFFIX = re.compile(r"(?:\.[a-z0-9_+-]+)+")


@dataclass(frozen=True)
class Language:
    """One entry of the table (see the module's text for each field)."""
    name: str
    suffixes: tuple
    headers: tuple
    toolkit: str | None
    generators: MappingProxyType
    files: MappingProxyType
    slow_unit: str
    knock_unit: str
    other_files: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))

    def owns(self, path):
        """Whether ``path`` is a file of this language, a header included (suffix in any letter case)."""
        name = PurePosixPath(str(path)).name.lower()
        return name.endswith(self.suffixes) or bool(self.headers) and name.endswith(self.headers)

    def unit(self, path):
        """Whether ``path`` is a file of this language that is compiled or run alone: no header."""
        name = PurePosixPath(str(path)).name.lower()
        return name.endswith(self.suffixes) and not (self.headers and name.endswith(self.headers))

    def designed_name(self, kind, stem):
        """The name of a designed file of ``kind`` with the lower-case ``stem``; None where there is no such kind."""
        form = self.files.get(kind)
        return form.replace("{stem}", stem) if form else None

    def designed_kind(self, name):
        """The kind of designed file the file name ``name`` is one of in this language, or None. A test file's form
        is asked last where a benchmark's or a scenario's form is a test file's too."""
        for kind in ("benchmark", "scenario", "test"):
            for form in (self.files.get(kind), *self.other_files.get(kind, ())):
                if form and re.fullmatch(re.escape(form).replace(r"\{stem\}", r"[a-z0-9_]+"), name):
                    return kind
        return None


def _load(tables):
    entries = tables.get("languages") if isinstance(tables, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError("languages.json: languages must be an object of entries by name")
    found, owners = {}, {}
    for name, entry in entries.items():
        fields = {"suffixes", "headers", "toolkit", "generators", "files", "slow_unit", "knock_unit"}
        # other_files may be left out: most languages have one name for a designed file of a kind.
        if not isinstance(entry, dict) or set(entry) - {"other_files"} != fields:
            raise ValueError("languages.json: the entry " + repr(name) + " must hold exactly the fields of a language")
        for key in ("suffixes", "headers"):
            value = entry[key]
            if not isinstance(value, list) or len(set(value)) != len(value) or not all(
                    isinstance(item, str) and _SUFFIX.fullmatch(item) for item in value):
                raise ValueError("languages.json: " + name + "." + key + " must be a list of distinct lower-case suffixes")
        if not entry["suffixes"]:
            raise ValueError("languages.json: " + name + " names no suffix")
        for suffix in (*entry["suffixes"], *entry["headers"]):
            if owners.setdefault(suffix, name) != name:
                raise ValueError("languages.json: the suffix " + suffix + " belongs to " + owners[suffix] + " and to " + name)
        for key in ("generators", "files"):
            if not isinstance(entry[key], dict) or set(entry[key]) != set(KINDS):
                raise ValueError("languages.json: " + name + "." + key + " must name " + ", ".join(KINDS))
        for kind in KINDS:
            generator, form = entry["generators"][kind], entry["files"][kind]
            if generator is not None and generator not in GENERATORS:
                raise ValueError("languages.json: " + name + ".generators." + kind + " is none of " + ", ".join(GENERATORS))
            if form is not None and not (isinstance(form, str) and form.count("{stem}") == 1 and "/" not in form):
                raise ValueError("languages.json: " + name + ".files." + kind + " must be a file name with one {stem}")
            if generator is not None and form is None:
                raise ValueError("languages.json: " + name + " has a generator of " + kind + " files and no name for them")
        if entry["toolkit"] is not None and not (isinstance(entry["toolkit"], str) and entry["toolkit"]):
            raise ValueError("languages.json: " + name + ".toolkit must be a name or null")
        if any(entry["generators"][kind] == "compiled" for kind in KINDS) and entry["toolkit"] is None:
            raise ValueError("languages.json: " + name + " has a compiled generator and names no toolkit")
        for key in ("slow_unit", "knock_unit"):
            if entry[key] not in UNITS:
                raise ValueError("languages.json: " + name + "." + key + " is none of " + ", ".join(UNITS))
        others = entry.get("other_files", {})
        if not isinstance(others, dict) or set(others) - set(KINDS):
            raise ValueError("languages.json: " + name + ".other_files must name kinds among " + ", ".join(KINDS))
        for kind, forms in others.items():
            if entry["files"][kind] is None:
                raise ValueError("languages.json: " + name + ".other_files names " + kind + " files, and the language has no name for them")
            if not isinstance(forms, list) or len(set(map(str, forms))) != len(forms) or not all(
                    isinstance(form, str) and form.count("{stem}") == 1 and "/" not in form and form != entry["files"][kind]
                    and form.lower().endswith(tuple(entry["suffixes"])) for form in forms):
                raise ValueError("languages.json: " + name + ".other_files." + kind + " must be distinct file names of the "
                                 "language with one {stem}, other than the kind's own")
        found[name] = Language(name, tuple(entry["suffixes"]), tuple(entry["headers"]), entry["toolkit"],
                               MappingProxyType(dict(entry["generators"])), MappingProxyType(dict(entry["files"])),
                               entry["slow_unit"], entry["knock_unit"],
                               MappingProxyType({kind: tuple(forms) for kind, forms in others.items()}))
    return MappingProxyType(found)


LANGUAGES = _load(json.loads((Path(__file__).with_name("languages.json")).read_text(encoding="utf-8")))


def get(name):
    """The entry ``name``; KeyError for a name the table does not have."""
    return LANGUAGES[name]


def of_path(path):
    """The name of the language the file ``path`` is of (a header included), or None."""
    return next((name for name, entry in LANGUAGES.items() if entry.owns(path)), None)


def shares(files, sizes=None):
    """{language: its part of ``files``' source, from 0 to 1}, by ``sizes`` ({path: a size, tokens or bytes})
    where given, else by the number of files; files of no language of the table are left out. {} where
    ``files`` holds no source of the table."""
    weight = {}
    for path in files:
        name = of_path(path)
        if name is not None:
            size = (sizes or {}).get(path) if sizes else None
            weight[name] = weight.get(name, 0) + (size if isinstance(size, (int, float)) and size > 0 else 1)
    total = sum(weight.values())
    return {name: value / total for name, value in weight.items()} if total else {}


def leaf_language(files, sizes=None):
    """The language of a leaf that owns ``files`` (the files it alone owns, where the caller asks for a
    generator), or None for one without source of the table.

    Python where PYTHON_FLOOR of the source or more is Python's: a leaf of Python modules with an extension
    beside them stays the Python leaf it always was. Below that the Python files are scripts beside code of
    another language (a generator script in a C++ back end), and the language that holds the most is the
    leaf's; of two that hold the same, the first by name."""
    found = shares(files, sizes)
    if not found:
        return None
    if found.get(PYTHON, 0) >= PYTHON_FLOOR:
        return PYTHON
    others = {name: value for name, value in found.items() if name != PYTHON}
    return min(others, key=lambda name: (-others[name], name)) if others else PYTHON


def generator(language, kind):
    """Which generator writes files of ``kind`` for a leaf of ``language``: "native", "compiled", "node", or None
    (also for no language and for one the table does not have)."""
    entry = LANGUAGES.get(language) if language else None
    return entry.generators.get(kind) if entry is not None else None


def compiled():
    """The names of the languages whose designed test files the compiled toolkit builds (C/C++, Rust, Go), in
    the table's order. A row of the prompt catalog's table of reason codes names one of them where it names an
    ecosystem (prompts: reason_codes): a designed file of such a leaf is judged by its language's gate, and
    no entry of ecosystems.json designs such a file (it has none for C/C++ and Rust, and Go's designs nothing)."""
    return tuple(name for name, entry in LANGUAGES.items() if entry.generators.get("test") == "compiled")


def designed(path):
    """(language, kind) of the designed file ``path`` by its name, or (None, None): what a file below the
    designed tests' directory is, whatever language wrote it."""
    name = PurePosixPath(str(path)).name
    for language, entry in LANGUAGES.items():
        if entry.owns(name):
            kind = entry.designed_kind(name)
            if kind is not None:
                return language, kind
    return None, None
