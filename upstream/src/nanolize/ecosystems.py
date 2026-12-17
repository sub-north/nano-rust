# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What nanolize knows of an ecosystem by name, and the questions the other modules ask of it.

A job's rules were written for Python, and many of them ask ``name.endswith(".py")`` where they mean
"is this the code of the ecosystem I can read". This module names what an ecosystem is, as data
(ecosystems.json, beside this file), so that such a place can ask instead:

- ``source_suffixes``: the suffixes of its source files, and ``declaration_suffixes``: the suffixes
  of files that only declare (a stub, a type declaration: no function body to run or knock out);
- ``test_names``: how its test files are named (patterns of a file's own name);
- ``manifests``, ``lock_files``, ``version_files``: the files at a repository's root that declare
  it, pin what an install resolves, and name the interpreter's version;
- ``dependency_directories``: the directories an install leaves in the tree (``node_modules``),
  which no author writes and no snapshot reads, and which are lent wherever checks run;
- ``verifier_files`` and ``verifier_sections``: the test-runner and build configuration that is the
  verifier's, whole files by name and, of shared files, the sections alone;
- ``interpreters`` and ``launchers``: the programs that run its code (patterns of a program's
  name, matched whole in any letter case: Python's are what runtime_guard.PYTHON_NAME matches),
  and those that run a command its manifest declares;
- ``knockouts``: whether a knockout can replace the bodies of its functions (so that a leaf of
  its source is asked for a test that notices the leaf's code is gone);
- ``designs``: whether a job designs tests for a capability of its source (the form below is
  then what a designer writes and how the job runs it);
- ``designed_test``: how one designed test file is named and placed and how it is run with a
  case report (``runner``, ``directory``, ``name``, ``pattern``, ``argv``, ``report``);
- ``failure_reader``: the name of the reader that turns a failed run into the author's digest.

The entry ``python`` states what the code does for Python today; nothing of that code is changed
by its being written down here. ``node`` is the first other ecosystem. Another one is an entry of
the table; ``go`` is one that says what its files are and no more: what a job designs for Go source
and how it knocks it out is said by the table of languages (languages.py: the compiled toolkit), so
its entry here leaves the form of a designed test out (null).

A file belongs to the ecosystem whose suffix it has. A set of files, such as a capability's, is of
the one ecosystem whose source it holds, whatever else lies beside it (a stylesheet, a shell
script, a C file); MIXED where it holds source of more than one ecosystem of the table; OTHER
where its only source is in languages without an entry (Go, Rust, C); and of none where it
holds no source at all. Nothing here reads a file: the answers come from names.

Whether a file is source is asked as the code asks it today: by the suffix as it is written.
``X.PY`` is no Python source to any reader of nanolize (each tests ``endswith(".py")``), so it is
none here (is_source, has_python, of_files), while of_path, which says where a file belongs,
reads the suffix in any letter case, as repository.classify does.
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

PYTHON, NODE = "python", "node"
OTHER, MIXED = "other", "mixed"  # of a set of files: source of no ecosystem here, and of more than one
_LISTS = ("source_suffixes", "declaration_suffixes", "test_names", "manifests", "lock_files", "version_files",
          "dependency_directories", "verifier_files", "lent_files", "interpreters", "launchers")
_DESIGNED = ("runner", "directory", "name", "pattern", "argv", "report")
# What stands for the form of a designed test in an entry that leaves it out (null, with designs false): every
# field is there for a reader that asks each ecosystem, and its pattern is one no name matches.
NO_DESIGN = MappingProxyType({"runner": "", "directory": "", "name": "", "pattern": r"(?!)", "argv": (), "report": ""})


@dataclass(frozen=True)
class Ecosystem:
    """One entry of the table (see the module's text for each field)."""
    name: str
    source_suffixes: tuple
    declaration_suffixes: tuple
    test_names: tuple
    manifests: tuple
    lock_files: tuple
    version_files: tuple
    dependency_directories: tuple
    verifier_files: tuple
    lent_files: tuple
    verifier_sections: MappingProxyType
    interpreters: tuple
    launchers: tuple
    knockouts: bool
    designs: bool
    designed_test: MappingProxyType
    failure_reader: str
    designed_alternatives: tuple = ()

    def designed_name(self, name):
        """Whether ``name`` (a file's own name) is how a designed test file of this ecosystem is named:
        never, for an ecosystem whose entry names no form of one."""
        return re.fullmatch(self.designed_test["pattern"], name) is not None


def _strings(value, where):
    if not isinstance(value, list) or not all(isinstance(item, str) and item and item == item.strip() for item in value) \
            or len(set(value)) != len(value):
        raise ValueError("ecosystems.json: " + where + " must be a list of distinct, non-empty strings")
    return tuple(value)


def _once(pairs):
    """An object of the table, refused where a key stands twice (json would keep the last in silence)."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("ecosystems.json names a key twice in one object")
    return found


_SUFFIX = re.compile(r"(?:\.[a-z0-9_+-]+)+")  # a suffix as the table writes one: lower case, from a dot on
_PLAIN = re.compile(r"[A-Za-z0-9_.@+-]+")  # one name of a directory: no separator


def _load(tables):
    """The table as {name: Ecosystem}, checked: every field is there in its form, a suffix is lower
    case and starts with a dot, and no suffix belongs to two ecosystems (a file is of one)."""
    entries = tables.get("ecosystems") if isinstance(tables, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError("ecosystems.json: ecosystems must be an object of entries by name")
    found, owners, owned = {}, {}, {}
    for name, entry in entries.items():
        # designed_alternatives may be left out: most ecosystems have one form of a designed test, or none.
        if not isinstance(entry, dict) or name in (OTHER, MIXED) or set(entry) - {"designed_alternatives"} != {
                *_LISTS, "verifier_sections", "knockouts", "designs", "designed_test", "failure_reader"}:
            raise ValueError("ecosystems.json: the entry " + repr(name) + " must hold exactly the fields of an ecosystem")
        lists = {field: _strings(entry[field], name + "." + field) for field in _LISTS}
        for suffix in (*lists["source_suffixes"], *lists["declaration_suffixes"]):
            if not _SUFFIX.fullmatch(suffix) or owners.setdefault(suffix, name) != name:
                raise ValueError("ecosystems.json: " + name + " names the suffix " + repr(suffix) + ", which is no "
                                 "lower-case suffix or is another ecosystem's")
        for directory in lists["dependency_directories"]:
            # One name, as an install leaves it: it is mounted wherever checks run, so never a path.
            if not _PLAIN.fullmatch(directory) or directory in (".", ".."):
                raise ValueError("ecosystems.json: " + name + ".dependency_directories names " + repr(directory)
                                 + ", which is no single directory name")
        for file in (*lists["verifier_files"], *(entry["verifier_sections"] if isinstance(entry["verifier_sections"], dict) else ())):
            if owned.setdefault(file, name) != name:  # verifier_owner would answer the first in silence
                raise ValueError("ecosystems.json: " + repr(file) + " is the verifier's for two ecosystems")
        for file in lists["lent_files"]:
            if file not in lists["verifier_files"]:  # lent is what the verifier holds and an author may read
                raise ValueError("ecosystems.json: " + name + ".lent_files names " + repr(file) + ", which is none "
                                 "of its verifier_files")
        for pattern in lists["interpreters"]:
            try:
                re.compile(pattern)
            except re.error:
                raise ValueError("ecosystems.json: " + name + ".interpreters holds no pattern: " + repr(pattern)) from None
        sections, designed = entry["verifier_sections"], entry["designed_test"]
        if not isinstance(sections, dict):
            raise ValueError("ecosystems.json: " + name + " needs verifier_sections")
        if designed is None and entry["designs"] is False:
            # No test is designed for this ecosystem, so its entry leaves the form out (NO_DESIGN).
            form = NO_DESIGN
        else:
            form = _designed(name, designed)
        others = entry.get("designed_alternatives", [])
        if not isinstance(others, list) or others and form is NO_DESIGN:
            raise ValueError("ecosystems.json: " + name + ".designed_alternatives must be a list of forms, beside a "
                             "designed_test")
        others = tuple(_designed(name, other) for other in others)
        if len({item["runner"] for item in (form, *others)}) != 1 + len(others):
            raise ValueError("ecosystems.json: " + name + " names one test runner in two forms of a designed test")
        if not isinstance(entry["failure_reader"], str) or not entry["failure_reader"]:
            raise ValueError("ecosystems.json: " + name + ".failure_reader must be a name")
        if type(entry["knockouts"]) is not bool or type(entry["designs"]) is not bool:
            raise ValueError("ecosystems.json: " + name + ".knockouts and .designs must be true or false")
        found[name] = Ecosystem(
            name=name, **lists,
            verifier_sections=MappingProxyType({file: _strings(names, name + ".verifier_sections." + file)
                                                for file, names in sections.items()}),
            knockouts=entry["knockouts"], designs=entry["designs"],
            designed_test=form, failure_reader=entry["failure_reader"], designed_alternatives=others)
    return found


def _designed(name, designed):
    """The form of a designed test of the entry ``name``, checked: every word is there, the command
    names the test file and its case report, the name holds a stem and is one its own pattern
    takes, and the place is the leaf's."""
    if not isinstance(designed, dict) or set(designed) != set(_DESIGNED):
        raise ValueError("ecosystems.json: " + name + " needs a designed_test of " + ", ".join(_DESIGNED)
                         + " (or null, where designs is false)")
    argv = _strings(designed["argv"], name + ".designed_test.argv")
    if not any("{test_file}" in word for word in argv) or not any("{junit_path}" in word for word in argv):
        raise ValueError("ecosystems.json: " + name + ".designed_test.argv must name {test_file} and {junit_path}")
    if not all(isinstance(designed[field], str) and designed[field] for field in _DESIGNED if field != "argv"):
        raise ValueError("ecosystems.json: " + name + ".designed_test needs a word for each of " + ", ".join(_DESIGNED))
    try:
        # The name a designed file is given has to be one its own pattern takes, and its place is the leaf's.
        fits = re.fullmatch(designed["pattern"], designed["name"].replace("{stem}", "adds_two")) is not None
    except re.error:
        raise ValueError("ecosystems.json: " + name + ".designed_test.pattern is no pattern") from None
    if "{stem}" not in designed["name"] or not fits or "{leaf}" not in designed["directory"]:
        raise ValueError("ecosystems.json: " + name + ".designed_test needs a name with {stem} that its pattern "
                         "takes, and a directory with {leaf}")
    return MappingProxyType({**designed, "argv": argv})


TABLES = json.loads(Path(__file__).with_name("ecosystems.json").read_text(encoding="utf-8"), object_pairs_hook=_once)
ECOSYSTEMS = MappingProxyType(_load(TABLES))
# suffix -> (ecosystem, whether the suffix is a declaration's), the longest suffix first: ``x.d.ts`` is a
# declaration before it is a ``.ts`` file.
_SUFFIXES = tuple(sorted(
    ((suffix, entry.name, declares) for entry in ECOSYSTEMS.values()
     for suffixes, declares in ((entry.source_suffixes, False), (entry.declaration_suffixes, True))
     for suffix in suffixes), key=lambda item: (-len(item[0]), item[0])))


def forms(name):
    """The forms of a designed test of the ecosystem ``name``, the one a design writes by default first
    (``designed_test``), then the forms for the other test runners a project of it may have
    (``designed_alternatives``: a Node project's Jest beside vitest). None for an ecosystem a job designs
    no tests for."""
    entry = get(name)
    return (entry.designed_test, *entry.designed_alternatives) if entry.designs else ()


def names():
    """The names of the ecosystems of the table, in its order."""
    return tuple(ECOSYSTEMS)


def get(name):
    """The entry of the ecosystem ``name``; a KeyError for a name the table has not."""
    return ECOSYSTEMS[name]


def _base(path):
    return PurePosixPath(str(path)).name


def _suffix(path, exact=False):
    """(the ecosystem, whether it is a declaration) of a file by its suffix, or (None, False).
    ``exact``: the suffix as it is written, which is how the code asks whether a file is source
    (``endswith(".py")``); otherwise in any letter case, as a snapshot classifies a file."""
    name = _base(path) if exact else _base(path).lower()
    for suffix, ecosystem, declares in _SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return ecosystem, declares
    return None, False


def of_path(path):
    """The ecosystem a file belongs to by its suffix (source or declaration), or None: a file of
    another language, a document, a data file."""
    return _suffix(path)[0]


def is_declaration(path):
    """Whether ``path`` is a file that only declares (``pkg.pyi``, ``types.d.ts``): it has no
    function body, so nothing of it can be run, knocked out or measured as behaviour."""
    return _suffix(path)[1]


def is_source(path, name):
    """Whether ``path`` is a source file of the ecosystem ``name``: one of its source suffixes as
    it is written, and no declaration. For Python this is ``path.endswith(".py")``, the question
    the code asks today, with the same answer for every name (``X.PY`` is none)."""
    return _suffix(path, exact=True) == (name, False)


def source_files(files, name):
    """Those of ``files`` that are source of the ecosystem ``name`` (is_source), in their order."""
    return [path for path in files if is_source(path, name)]


def has_source(files, name):
    """Whether one of ``files`` is source of the ecosystem ``name``."""
    return any(is_source(path, name) for path in files)


def has_python(files):
    """Whether one of ``files`` (a capability's) is Python source: what a knockout rewrites, a
    conversion reads and a designed pytest file imports."""
    return has_source(files, PYTHON)


def selection_has_python(plan):
    """Whether a capability that the selection of ``plan`` keeps owns Python source; for a plan without a
    selection (a draft), whether any capability does. The one line between the two kinds of job: a selection
    with Python source is judged exactly as it always was, and one without is a job on a project of another
    language (its checks' case reports count, its ES modules are knocked out, a leaf no knockout reaches
    counts by the project's own checks).

    The selection, not the whole inventory: a TypeScript project that also holds helper scripts in Python
    (a build script, a provider bridge) is a TypeScript project for a selection of its TypeScript, and a
    Python project that carries a browser script is a Python project for every selection that holds a
    Python file. A selection of both is judged as Python's."""
    nodes = plan.get("capabilities") or ()
    kept = (plan.get("selection") or {}).get("kept")
    if kept is None:
        inventory = plan.get("inventory")
        return has_python(inventory if inventory is not None else [name for node in nodes for name in node.get("files") or ()])
    kept = set(kept)
    return has_python([name for node in nodes if node.get("id") in kept for name in node.get("files") or ()])


def knockable(files):
    """Whether one of ``files`` is source of an ecosystem whose functions a knockout can replace
    (``knockouts``): a leaf that owns such a file is judged by knockouts, and one that owns
    source and none of it has nothing a knockout could say anything of."""
    return any(entry.knockouts and is_source(path, entry.name) for path in files for entry in ECOSYSTEMS.values())


def designable(files):
    """Whether one of ``files`` is source of an ecosystem a job designs tests for (``designs``): a
    capability that owns none can get no designed test, whatever its contract says."""
    return any(entry.designs and is_source(path, entry.name) for path in files for entry in ECOSYSTEMS.values())


def found_in(files):
    """The ecosystems that ``files`` hold source of (is_source: declarations do not count), with
    OTHER for a file that is source to a snapshot (repository.SOURCE_SUFFIXES) and of no ecosystem
    of the table: a frozenset."""
    from .repository import SOURCE_SUFFIXES  # here: repository may come to read this table
    found = set()
    for path in files:
        ecosystem, declares = _suffix(path, exact=True)
        if ecosystem is not None:
            if not declares:
                found.add(ecosystem)
        elif PurePosixPath(str(path)).suffix.lower() in SOURCE_SUFFIXES and not _suffix(path)[1]:
            # Also an ecosystem's suffix in another letter case (X.PY): source to a snapshot, read by no reader.
            found.add(OTHER)
    return frozenset(found)


def of_files(files):
    """The ecosystem of a set of files, such as the files a capability owns: the name of the one
    ecosystem of the table whose source they hold, whatever source of no ecosystem lies beside
    it (a component's stylesheet, a shell script, a C file: none of that makes a set MIXED);
    MIXED where they hold source of more than one ecosystem of the table; OTHER where their only
    source is of no ecosystem; and None where they hold no source."""
    found = found_in(files)
    known = found - {OTHER}
    return MIXED if len(known) > 1 else next(iter(known)) if known else OTHER if found else None


def of_capability(node):
    """of_files of what a capability of a plan owns (its ``files``)."""
    return of_files(node.get("files") or ())


def _matches(name, patterns):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def is_test_name(path, name=None):
    """Whether ``path`` is named as a test file of the ecosystem ``name`` is (of its own ecosystem
    when none is given): a source file of it whose own name matches one of its ``test_names``.
    A test directory is no part of this: repository.classify decides what is a test."""
    ecosystem = of_path(path) if name is None else name
    return ecosystem in ECOSYSTEMS and of_path(path) == ecosystem and _matches(_base(path), ECOSYSTEMS[ecosystem].test_names)


def declared(root_files):
    """The ecosystems a repository declares, by the names of the files at its root (``root_files``):
    those of which a manifest is among them, in the table's order."""
    present = [_base(path) for path in root_files]
    return tuple(name for name, entry in ECOSYSTEMS.items()
                 if any(_matches(file, entry.manifests) for file in present))


def declared_at(root):
    """declared, of the files of the directory ``root``."""
    return declared(entry.name for entry in Path(root).iterdir() if entry.is_file())


def _of_all(field, only):
    only = [only] if isinstance(only, str) else only  # one name is one ecosystem, not its letters
    chosen = ECOSYSTEMS if only is None else [name for name in only if name in ECOSYSTEMS]
    return tuple(dict.fromkeys(item for name in chosen for item in getattr(ECOSYSTEMS[name], field)))


def dependency_directories(only=None):
    """The names of the directories an install leaves in a tree, of the ecosystems ``only`` (names,
    or one name; all of them when None): what is lent wherever checks run."""
    return _of_all("dependency_directories", only)


def lock_files(only=None):
    """The names of the lock files, of the ecosystems ``only`` (all when None)."""
    return _of_all("lock_files", only)


def version_files(only=None):
    """The names of the files that name an interpreter's version, of ``only`` (all when None)."""
    return _of_all("version_files", only)


def verifier_owner(path):
    """The ecosystem whose test-runner or build configuration the file ``path`` is, whole, by its
    own name (``verifier_files``), or None. A file of which only sections are the verifier's is
    asked of verifier_sections."""
    name = _base(path)
    return next((entry.name for entry in ECOSYSTEMS.values() if _matches(name, entry.verifier_files)), None)


def lent_to_authors(path):
    """The ecosystem whose build configuration the file ``path`` is that an author is lent to read,
    by its own name (``lent_files``: the manifest and the compiler's configuration), or None. Every
    such file is one of the ecosystem's verifier files: an author reads it and does not write it."""
    name = _base(path)
    return next((entry.name for entry in ECOSYSTEMS.values() if _matches(name, entry.lent_files)), None)


def verifier_sections(path):
    """The sections of the shared file ``path`` that are the verifier's, by the file's own name:
    a tuple, empty for a file no ecosystem shares so."""
    name = _base(path)
    return next((entry.verifier_sections[name] for entry in ECOSYSTEMS.values() if name in entry.verifier_sections), ())


def _program(word):
    """A program's own name as the code reads it today (runtime_guard.is_python_check): the last
    part of the word, without a trailing ``.exe`` in any letter case."""
    return re.sub(r"(?i)\.exe$", "", Path(str(word)).name)


def interpreter_of(word):
    """The ecosystem whose interpreter the program ``word`` (an argv's first word) is, or None:
    its name matches one of the entry's ``interpreters`` whole, in any letter case. For Python
    that is exactly what runtime_guard.PYTHON_NAME takes for one."""
    program = _program(word)
    return next((entry.name for entry in ECOSYSTEMS.values()
                 if any(re.fullmatch(pattern, program, re.I) for pattern in entry.interpreters)), None)


def launcher_of(word):
    """The ecosystem whose launcher the program ``word`` is (it runs a command the ecosystem's
    manifest declares: ``npm``, ``tox``), or None."""
    program = _program(word)
    return next((entry.name for entry in ECOSYSTEMS.values() if program in entry.launchers), None)
