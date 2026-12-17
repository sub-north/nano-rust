# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The scope baseline: the original with what the selection removes taken out.

A job rewrites a repository to the capabilities its selection keeps. A check of a kept capability
may need something of a removed one: a file that no author is lent, a module a kept package
imports, a registration that a removed module makes when it is imported. No candidate can pass
such a check unless an author writes the removed thing back, and no static reading of the
imports shows the cases that go through a registry, a configuration file or a path in a string.
The original shows them: reduced to what the selection keeps, it fails those checks itself.

The same holds of a capability the selection keeps whole as the original's: it has no author, so
what goes with it and is not carried is in no candidate either.

So the freeze of a job whose tree would leave something out (``applies``) builds that tree once
(``build``) and runs the kept checks in it as a candidate's are run, with the original's baseline
as the oracle:

- left out (``lists``): what belongs only to capabilities that have no author, the removed ones
  and the ones kept whole. A file belongs to a capability by who owns it (source), by where it
  lies (a resource file beside source: source_reference.beside, asked here and never written a
  second time) or, for every other kind of file the plan's measurement knows, by the
  capability's paths (``under``). A file the manifest carries, one the seal keeps and one of
  which integration keeps all it holds (``verifier_keeps``) stay; so does a file beside source
  that an author writes, which is the only place a call of any kind is lent a resource file
  from (source_reference.listing), and everything under the paths of a capability an author
  writes or of none, which nothing keeps an author from writing;
- changed: the import statements of kept Python source files that only bring removed code in
  (``strip_file``). A removed name that kept code *uses* is not stripped. That is a boundary
  violation, and it is known before any check runs: the file, the line, the name, the module.
  Likewise the import statements of kept TypeScript and JavaScript source files
  (``strip_es_file``), read without a parser: a statement that names a removed file is taken
  out whole where the file writes none of its names, and is a violation where it does.

What fails there fails because of the scope (``failing``). Before that is said of a check it runs
a second time in the tree and once on the unchanged original (``repeated``, ``confirmed``): a
check may fail once for the machine or the moment, and such a failure is nobody's. The job keeps
the findings in one record (RECORD), and a comparison of a candidate reads them from it
(``failures``, ``explains``): a check, or the cases of a check, that already fail in this tree are
never an author's to repair.

The tree is a worktree of the job's repository, like the job's other two, so that the comparison
that judges a candidate judges it too (capability_verification.verify_capability_scope refuses a
tree of another repository). Nothing here knows of a job: job_tools.freeze drives it.
"""
from __future__ import annotations

import ast
import json
import os
import posixpath
import re
import shutil
import warnings
from pathlib import Path, PurePosixPath

from .repository import run_git

TREE = "scope-baseline"         # in a job directory, from its first baseline to its seal: the tree
RECORD = "scope-baseline.json"  # in a job directory: what the tree showed, sealed with the contract
LIMIT = 5                       # findings of one batch beyond which a job stops for its owner (the owner's decision)
MAX_SOURCE = 2 * 1024 * 1024    # bytes of a Python file that is read for its imports
MAX_OUTPUT = 200_000            # characters of a failing check's output that are searched for what is missing
MAX_NAMED = 20                  # cases, files or uses that one entry of a record names; it counts the rest
MAX_UNREAD = 200                # kept files that could not be read, which a record names with why; its tree counts them all
CATCHES_IMPORT = frozenset({"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})


# ---- which files the selection removes ---------------------------------------------------------------------------

def _names(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, (list, tuple)) else []


def _owners(plan):
    """{source file: the capabilities that own it}, as the plan's capabilities name their files."""
    owners = {}
    for node in plan.get("capabilities") or []:
        for path in _names(node.get("files")):
            owners.setdefault(path, set()).add(node.get("id"))
    return owners


def removed_source(plan, spared=()):
    """The source files only removed capabilities own, without those that stay in every candidate
    as they are: what the manifest carries, and ``spared`` (the verifier's own files, which only a
    baseline says). {path: its owners}, sorted by path."""
    from .capabilities import carried_paths
    removed = set(_names((plan.get("selection") or {}).get("removed")))
    stay = set(carried_paths(plan)) | set(spared)
    return {path: sorted(own) for path, own in sorted(_owners(plan).items())
            if own and own <= removed and path not in stay}


def kept_whole(plan):
    """The kept capabilities of ``plan`` that have no author: every file of theirs that holds
    anything is one the job keeps as the original's (capabilities.wholly_carried, which the
    partition into scopes asks too: no scope holds such a capability and no call is made for it)."""
    from .capabilities import wholly_carried
    whole = wholly_carried(plan if isinstance(plan.get("inventory"), dict) else {**plan, "inventory": {}})
    return whole & set(_names((plan.get("selection") or {}).get("kept")))


def kept_alone(plan, spared=()):
    """The original's files that go with capabilities kept whole as the original's and that no
    candidate holds: {path: those capabilities}, sorted by path.

    A candidate holds what the verifier keeps in it (the carried files, the seal's own: ``spared``
    stands for the second, which only a baseline says) and what an author writes. An author
    writes the source of its capabilities and what it is lent, and a call of any kind is lent a
    resource file only where it lies beside source an author writes (source_reference.listing);
    a capability kept whole has no author (kept_whole). So no candidate holds

    - a resource file that lies beside the source of capabilities kept whole and beside that of
      no capability an author writes, unless the manifest carries it. The place decides alone:
      no call is asked what it has room for, so the answer is the same for the first
      implementation, a repair that names fewer capabilities and a call that names none.
      (Before, the calls of the first implementation were asked. A repair is lent other files:
      one that named a capability depending on kept-whole code was lent that code's tables,
      which the tree had left out, and a check that reads one passed on the original and on
      the candidate and failed in the tree alone.) A file beside both stays, lent or not: it
      is the author's matter, as every file beside source an author writes is;
    - a source file of such capabilities that is not carried (it holds nothing, or the
      capability would not be kept whole: an empty ``__init__.py``) and that no capability an
      author writes owns too;
    - any other file the plan's measurement knows under the paths of such capabilities and under
      those of no capability an author writes: what the lending rule never hands out (a file in
      a directory whose name starts with a dot, a file other tools obey) and what the size does
      not count (a document, an image, a launcher's file below the top).

    Never a file of which integration keeps all it holds in every candidate (verifier_keeps: the
    verifier's by its own name, or a shared runner file that holds a test runner's section and
    no other setting, which is put back whatever an author wrote). Before, a tox.ini with a
    pytest section under kept code left the tree while every candidate had it, and a check that
    needs its settings failed in the tree alone. A shared runner file that holds other settings
    beside the section is listed: a candidate holds its section and nothing else of it, and the
    tree holds the same (lists' ``sections``).

    Before any of this, such a file stayed in the tree: a check of the kept code that reads the
    data file beside it passed there and in a trial, and failed on every candidate (on a
    repository whose core keeps nine capabilities whole: 399 files, most of what the size figure
    counted). The tree leaves them out whether or not anything names them: carrying a file is
    what brings it into both, and until then it is in neither."""
    from .capabilities import carried_paths
    from .source_reference import beside
    whole = kept_whole(plan)
    if not whole:
        return {}
    authored = set(_names((plan.get("selection") or {}).get("kept"))) - whole
    stay = set(carried_paths(plan)) | set(spared)
    near, keeps = beside(plan), verifier_keeps(plan)
    given = {path for path, owners in near.items() if owners & authored}  # what a call can be lent: by the place
    found = {path: sorted(owners & whole) for path, owners in near.items()
             if owners & whole and path not in given and path not in stay and not keeps(path)}
    found.update({path: sorted(own & whole) for path, own in _owners(plan).items()
                  if own & whole and not own & authored and path not in stay})
    found.update(under(plan, whole, authored, stay | given | set(found), keeps))
    return dict(sorted(found.items()))


def as_kept_whole(plan, capabilities):
    """``plan`` as it reads once every file of ``capabilities`` is under the manifest's carry: the
    same selection, with those files carried and measured as carried. For a reader that asks what
    keeping capabilities whole would take before a manifest keeps them so (what closes a
    selection): kept_alone of this plan is what else carry has to take, by the rule the tree is
    made with."""
    names = set(capabilities)
    files = {path for node in plan.get("capabilities") or [] if isinstance(node, dict) and node.get("id") in names
             for path in _names(node.get("files"))}
    manifest, measured = plan.get("manifest") or {}, plan.get("size_measurement") or {}
    counted = measured.get("inventory") or {}
    return {**plan, "manifest": {**manifest, "carry": sorted({*_names(manifest.get("carry")), *files})},
            "size_measurement": {**measured,
                                 "inventory": {path: entry for path, entry in counted.items() if path not in files},
                                 "excluded_files": {**(measured.get("excluded_files") or {}),
                                                    **{path: {"category": "carried"} for path in files}}}}


def verifier_keeps(plan):
    """A function that says of a file of the original whether integration keeps all it holds in
    every candidate, whatever an author writes: a file that is the verifier's by its own name
    (verification.verifier_file: a dedicated pytest file, another ecosystem's build and lock
    files), and, read in the plan's own tree where that is there, a file integration itself takes
    for the verifier's whole (rewrite.verifier_part: an ignore file, a shared runner file whose
    test runner's settings cannot be told from the rest) or of which it puts a section back (a
    tox.ini, setup.cfg or pyproject.toml that holds a test runner's settings) where the section
    is all the file's settings. Asked of integration's own function, file by file, so that the
    tree and a candidate cannot differ by a list that is written twice.

    ``keeps.part(path)``: for a shared runner file that holds other settings beside the section,
    the text integration writes at that path where no author writes the rest (the section
    alone, by rewrite's own function), else None. Such a file is not kept: of a ``setup.cfg``
    with ``[metadata]`` and ``[tool:pytest]`` under a capability without an author a candidate
    holds the second section only. Before, the answer was yes for it, the tree held the whole
    file, and a check that reads the other settings passed in the tree and failed on every
    candidate, with nothing naming the file."""
    from . import rewrite, verification
    measured = plan.get("size_measurement") or {}
    declared = verification.declared_ecosystems([*(measured.get("inventory") or {}), *(measured.get("excluded_files") or {})])
    root = Path(str(plan.get("root") or ""))
    readable = root.is_absolute() and root.is_dir()
    parts = {}

    def part(path):
        if path not in parts:
            parts[path] = None
            try:
                if readable and not verification.verifier_file(path, declared) and (root / path).is_file():
                    kind, section = rewrite.verifier_part(root, path)
                    if kind == "section" and _beyond_section(path, (root / path).read_bytes()):
                        parts[path] = rewrite._restore_runner_sections(path, "", section)
            except (OSError, ValueError):
                pass  # not to be read, or no section that can be put back alone: the file stays as it is
        return parts[path]

    def keeps(path):
        if verification.verifier_file(path, declared):
            return True
        try:
            return (readable and (root / path).is_file() and rewrite.verifier_part(root, path)[0] is not None
                    and part(path) is None)
        except (OSError, ValueError):
            return False
    keeps.part = part
    return keeps


def _beyond_section(name, data):
    """Whether the shared runner file ``name`` with the bytes ``data`` holds a setting beside its
    test runner's section: a line that is neither empty nor a comment once the section is taken
    out as integration takes it out of an author's file (rewrite._without_runner_settings), for
    a package.json a key beside the runner's. Yes where that cannot be told."""
    from . import rewrite
    text, _, problem = rewrite._without_runner_settings(name, data)
    if problem is not None or text is None:
        return True
    if PurePosixPath(name).name == "package.json":
        try:
            return bool(json.loads(text))
        except ValueError:
            return True
    return any(line.strip() and not line.lstrip().startswith(("#", ";")) for line in text.splitlines())


# The kinds of file, as the plan's measurement names them, for which neither who owns a file nor where it lies
# says whose it is: what the size counts without it being source (a resource file the lending rule does not
# hand out is one), and what the size leaves out that is no test, not carried and not the verifier's own.
PLACED_BY_PATH = ("configuration", "documentation", "binary_asset", "launcher_configuration", "tool_file")
# Of them, the files that leave a tree that is made and make none by themselves (applies, quiet): a document,
# and a picture by its suffix. A tree that differs from the original only in files that hardly any check
# reads costs a whole run of the retained checks; the scope check names such a file with the capability it
# goes with all the same. Every other file the measurement leaves out as a binary asset makes a tree, as a
# counted file does: kept code loads a shared object, a WebAssembly module or a font by design. (Before,
# the whole class was quiet: kept code that loads a ``.so`` beside it made no tree, its check failed on every
# candidate for the file no author can write, and that read as the candidates' failure.)
QUIET = ("documentation",)
PICTURES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".icns", ".avif", ".heic")


def quiet(path, kind):
    """Whether the file ``path`` of the kind ``kind`` (the plan's measurement's word for it) leaves
    a tree that is made and makes none by itself: a document, or a picture (PICTURES) among the
    files the measurement leaves out as binary assets."""
    return kind in QUIET or kind == "binary_asset" and PurePosixPath(path).suffix.lower() in PICTURES


def under(plan, without, others, skip=(), keeps=None):
    """The files the plan's measurement knows of the kinds PLACED_BY_PATH that lie under the paths
    of the capabilities ``without`` and under those of none of ``others``: {path: those of
    ``without``}. ``without`` have no author (they are removed, or kept whole as the original's),
    ``others`` are the capabilities whose paths keep a file out of this answer; never a file of
    ``skip``, nor one of which integration keeps all it holds in every candidate (``keeps``:
    verifier_keeps of the plan, made here where none is given).

    A capability holds a path by its selectors (capabilities._covers: the path itself or a
    directory above it), read once, so that a file is asked for the directories above it and no
    more. Nobody brings such a file into a candidate: no author writes for a capability that has
    none, and integration keeps only what is the verifier's. So a tree that is to hold what a
    candidate holds leaves it out, whatever kind of file it is."""
    without, others, skip = set(without), set(others), set(skip)
    holders = {}
    for node in plan.get("capabilities") or []:
        if isinstance(node, dict) and (node.get("id") in without or node.get("id") in others):
            for selector in _names(node.get("paths")):
                selector = selector[2:] if selector.startswith("./") else selector
                holders.setdefault(selector.rstrip("/") or "/", set()).add(node["id"])
    if not any(names & without for names in holders.values()):
        return {}
    keeps = verifier_keeps(plan) if keeps is None else keeps
    found = {}
    for path, category in _kinds(plan).items():
        if category not in PLACED_BY_PATH or path in skip:
            continue
        above = {"."} | {path} | {parent.as_posix() for parent in PurePosixPath(path).parents}
        over = set().union(*(holders.get(name, ()) for name in above))
        if over & without and not over & others and not keeps(path):
            found[path] = sorted(over & without)
    return found


def _kinds(plan):
    """{file: the kind the plan's measurement gives it}, of the files it counts and of those it leaves out."""
    measured = plan.get("size_measurement") or {}
    return {path: entry.get("category") for part in ("inventory", "excluded_files")
            for path, entry in (measured.get(part) or {}).items() if isinstance(entry, dict)}


def applies(plan, spared=None):
    """Whether a job of ``plan`` makes a scope baseline at all: its selection removes a capability
    that owns a source file no candidate keeps, or leaves a carried file out of the edition with
    its capability (selection.carry_left_out: a table that a kept script loads is in no candidate
    either, whether or not its capability has source of its own), or keeps a capability whole as
    the original's with a file beside it that no candidate holds (kept_alone), or removes a
    capability under whose paths lies a file of another kind that no candidate holds (under: a
    file in a directory whose name starts with a dot, a launcher's file below the top). In one
    word: it is yes where the tree would leave out something other than documents and pictures
    (lists, quiet: those leave a tree that is made, and make none by themselves, since a tree
    costs a run of every retained check and hardly any check reads one; a binary file that code
    loads, a shared object or a font, makes one). A selection that
    removes nothing, or only capabilities with nothing of their own, and keeps no such file out
    of its candidates leaves the original as it is, and its job takes no step for this.

    ``spared``: the verifier's own files (the seal's list), or a function that gives them, for a
    caller that can say them. They decide the last case alone, and are asked for only where it
    alone would make a tree: a file beside kept code, or under a removed capability's paths, that
    the seal keeps in every candidate (a check's input) is nothing the tree leaves out, and with
    nothing else to leave out the tree
    would be the original, built, prepared and run a second time for nothing. Without them the
    answer is the plan's own, which is yes for such a file."""
    from .capabilities import carried_paths
    left = set(_names((plan.get("selection") or {}).get("carry_left_out"))) - set(carried_paths(plan))
    if removed_source(plan) or left:
        return True
    kinds = _kinds(plan)

    def leaves(protected=()):
        # A document or a picture leaves a tree that is made and makes none (quiet).
        return any(not quiet(path, kinds.get(path)) for path in lists(plan, protected)["remove"])
    if spared is None or not leaves():
        return leaves()
    return leaves(spared() if callable(spared) else spared)


def carried_left(plan):
    """{carried file that left the edition with its capability (selection.carry_left_out): the removed
    capabilities that hold it}: its owners among them, else those whose paths cover it. No candidate
    holds such a file, whether or not its capability has source of its own. Read from the plan alone,
    for a reader that needs these and no other list (lists also asks where every other file lies and
    what the verifier keeps of the plan's tree: source_reference.beside, verifier_keeps)."""
    from .capabilities import _covers, carried_paths
    selection = plan.get("selection") or {}
    removed, stay, owners = set(_names(selection.get("removed"))), set(carried_paths(plan)), _owners(plan)
    paths = {node.get("id"): _names(node.get("paths")) for node in plan.get("capabilities") or [] if isinstance(node, dict)}
    return {path: sorted(set(owners.get(path) or ()) & removed) or sorted(
                name for name, selectors in paths.items() if name in removed and any(_covers(selector, path) for selector in selectors))
            for path in _names(selection.get("carry_left_out")) if path not in stay}


def lists(plan, protected=()):
    """What the scope baseline tree of ``plan`` leaves out, and what it must not touch.

    ``protected``: the verifier's own files (rewrite.protected_files), which every candidate holds
    as the original wrote them. Returns ``source`` ({path: owners}: removed_source),
    ``resources`` ({path: the removed capabilities with source beside it}: the resource files the
    lending rule gives to removed capabilities and to no kept one, so that no author is lent them;
    the carried files that left the edition with their capability, selection.carry_left_out,
    which no candidate holds (carried_left); and every other file the measurement knows under the paths of
    removed capabilities alone that the place hands to nobody, under), ``kept`` ({path: the capabilities kept whole as the original's it
    goes with}: kept_alone, the files beside kept code that no candidate holds), ``remove`` (all
    three, sorted) and ``untouched`` (the carried and the verifier's files: none is left out and
    none is edited); and, only where there is one, ``sections`` ({path: text}: the files among
    them of which every candidate holds a part, a shared runner file's test runner's section,
    with the text integration writes there: the tree holds that text in the file's place,
    verifier_keeps)."""
    from .capabilities import carried_paths
    selection = plan.get("selection") or {}
    kept, removed = set(_names(selection.get("kept"))), set(_names(selection.get("removed")))
    untouched = set(carried_paths(plan)) | set(protected)
    source = removed_source(plan, protected)
    # Beside removed source and beside no kept capability's: the place's answer for every file at once
    # (source_reference.beside, which no limit of a call cuts). Asked before for each removed capability by
    # itself, a hundred files at a time, the same answer took ten seconds on a plan that removes 68.
    # Never a file of which integration keeps all it holds in every candidate (verifier_keeps: a dedicated pytest
    # file, a shared runner file that holds a test runner's section alone), also where no seal's list says so.
    from .source_reference import beside
    placed, keeps = beside(plan), verifier_keeps(plan)
    resources = {path: sorted(near & removed) for path, near in placed.items()
                 if near & removed and not near & kept and path not in untouched and not keeps(path)}
    # A carried file that left the edition with its capability is in no candidate. It is measured as carried and
    # is none of the files above, so the tree kept it: a check that reads it (a table a kept script loads) passed
    # in the tree and failed on every candidate, and neither a trial nor the scope baseline said what to keep.
    for path, holders in carried_left(plan).items():
        if path not in source and path not in untouched and path not in resources:
            resources[path] = holders
    kept_files = {path: names for path, names in kept_alone(plan, protected).items() if path not in resources}
    # What else the plan's measurement knows under the paths of removed capabilities and of no kept one, where
    # the place hands the file to nobody: a document, an image, a launcher's file below the top, a counted file
    # in a directory whose name starts with a dot. It left with its capability like the source and the
    # resources beside it, and no candidate holds it; before, the tree kept it.
    for path, names in under(plan, removed, kept, untouched | set(source) | set(resources) | set(kept_files), keeps).items():
        if path not in placed:
            resources[path] = names
    # Of what is left out, the files a candidate holds a part of: the tree holds the same part.
    parts = {path: text for path in sorted({*resources, *kept_files} - set(source))
             if (text := keeps.part(path)) is not None}
    return {"source": source, "resources": dict(sorted(resources.items())), "kept": kept_files,
            "remove": sorted({*source, *resources, *kept_files}), "untouched": sorted(untouched),
            **({"sections": parts} if parts else {})}


# ---- the imports that only bring removed code in ----------------------------------------------------------------

class Project:
    """The Python modules of the original tree at ``root`` (``files``: its tracked ``.py`` files, by
    their paths from the top) under a scope that removes ``removed`` (paths): which module a
    dotted name is, what a module binds at its top level, and where a name ends when it is
    followed through the kept modules' re-exports.

    Everything is read from the ORIGINAL files, never from an edited one, so the order in which
    files are stripped decides nothing. A file that does not parse binds nothing."""

    def __init__(self, root, removed, files):
        self.root, self.removed = Path(root), set(removed)
        self.files = sorted(files)
        self.by_module, self.directories = {}, {}
        # A module is known by its path from the top of the repository, which is how a relative import is
        # read (absolute), and by its path from the directory its package tree starts in (``src/pkg/mod.py``
        # is ``pkg.mod`` to an absolute import). Where two files would have the second name, it names neither.
        packages = {PurePosixPath(path).parent.as_posix() for path in self.files if PurePosixPath(path).name == "__init__.py"}
        rooted, shared = {}, set()
        for path in self.files:
            whole = PurePosixPath(path).with_suffix("").parts
            above = whole[:-1]
            start = len(above)
            while start and "/".join(above[:start]) in packages:
                start -= 1
            parts = list(whole[:-1] if whole[-1] == "__init__" else whole)
            for first in dict.fromkeys((0, start)):
                named = parts[first:]
                if named and all(part.isidentifier() for part in named):
                    name = ".".join(named)
                    if not first:
                        self.by_module[name] = path  # one file has this name: it is its path
                    elif rooted.setdefault(name, path) != path:
                        shared.add(name)
                    else:
                        self.by_module.setdefault(name, path)
                for size in range(first + 1, len(above) + 1):
                    if all(part.isidentifier() for part in above[first:size]):
                        self.directories.setdefault(".".join(above[first:size]), []).append(path)
        for name in shared:
            if self.by_module.get(name) == rooted[name]:
                del self.by_module[name]
        self._trees, self._bindings, self._exports = {}, {}, {}
        self.namespaces = []  # packages that lose their __init__.py and keep files below it

    def tree(self, path):
        """The parsed file, or None for one that cannot be read as Python source of this interpreter."""
        if path not in self._trees:
            self._trees[path] = _parse(self.root / path, path)
        return self._trees[path]

    def status(self, module):
        """kept, removed or external, for a dotted module name seen from the top of the repository."""
        if self.live(module) is not None:
            return "kept"
        path = self.by_module.get(module)
        if path is not None and not path.endswith("/__init__.py"):
            return "removed"
        below = self.directories.get(module)
        if below:
            # A directory without __init__.py, or one whose __init__.py the scope removes: a namespace
            # package, importable while a file below it is kept (it then binds nothing of its own).
            if any(name not in self.removed for name in below):
                if path is not None and module not in self.namespaces:
                    self.namespaces.append(module)
                return "kept"
            return "removed"
        return "removed" if path is not None else "external"

    def live(self, module):
        """The file of ``module`` where the scope keeps it, else None."""
        path = self.by_module.get(module)
        return path if path is not None and path not in self.removed else None

    def absolute(self, path, node):
        """The dotted module an ImportFrom of the file ``path`` names."""
        if not node.level:
            return node.module or ""
        package = list(PurePosixPath(path).with_suffix("").parts)
        package.pop()  # the file itself (__init__ or the module's own name): its package is what is left
        if node.level > 1:
            package = package[:max(0, len(package) - (node.level - 1))]
        return ".".join(package + (node.module.split(".") if node.module else []))

    def bindings(self, module):
        """({name: [descriptor]}, [star-imported modules]) of the top level of ``module`` (through
        if, try, with, for and while; not into functions or classes). Descriptors: ("def",),
        ("module", dotted), ("from", dotted, name)."""
        if module in self._bindings:
            return self._bindings[module]
        path, names, stars = self.by_module.get(module), {}, []
        self._bindings[module] = (names, stars)
        parsed = self.tree(path) if path is not None else None
        if parsed is None:
            return names, stars

        def target(node):
            if isinstance(node, ast.Name):
                names.setdefault(node.id, []).append(("def",))
            elif isinstance(node, (ast.Tuple, ast.List)):
                for item in node.elts:
                    target(item)
            elif isinstance(node, ast.Starred):
                target(node.value)

        def visit(statements):
            for node in statements:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.setdefault(node.name, []).append(("def",))
                elif isinstance(node, ast.Assign):
                    for item in node.targets:
                        target(item)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    target(node.target)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        first = alias.name.split(".")[0]
                        names.setdefault(alias.asname or first, []).append(("module", alias.name if alias.asname else first))
                elif isinstance(node, ast.ImportFrom):
                    source = self.absolute(path, node)
                    for alias in node.names:
                        if alias.name == "*":
                            stars.append(source)
                        else:
                            names.setdefault(alias.asname or alias.name, []).append(("from", source, alias.name))
                elif isinstance(node, (ast.If, ast.While)):
                    visit(node.body), visit(node.orelse)
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    target(node.target), visit(node.body), visit(node.orelse)
                elif isinstance(node, (ast.With, ast.AsyncWith)):
                    for item in node.items:
                        if item.optional_vars is not None:
                            target(item.optional_vars)
                    visit(node.body)
                elif isinstance(node, ast.Try):
                    visit(node.body), visit(node.orelse), visit(node.finalbody)
                    for handler in node.handlers:
                        visit(handler.body)

        visit(parsed.body)
        return names, stars

    def exported(self, module, seen=frozenset()):
        """(names, exact): the names ``from module import *`` binds: a literal ``__all__``, else every
        public top-level name, those its own star imports bring included. ``exact`` is False where
        ``__all__`` is there and is no literal list: the public names then stand in for it."""
        if module in self._exports:
            return self._exports[module]
        path = self.by_module.get(module)
        parsed = self.tree(path) if path is not None else None
        if module in seen or parsed is None:
            return set(), False
        names, stars = self.bindings(module)
        literal, dynamic = None, False
        for node in parsed.body:
            value = None
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                value, fresh = node.value, True
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
                value, fresh = node.value, False
            if value is None:
                continue
            if isinstance(value, (ast.List, ast.Tuple)) and all(
                    isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts):
                found = {item.value for item in value.elts}
                literal = found if fresh or literal is None else literal | found
            else:
                dynamic = True
        if literal is not None and not dynamic:
            result = (set(literal), True)
        else:
            public = {name for name in names if not name.startswith("_")}
            for source in stars:
                public |= self.exported(source, seen | {module})[0]
            result = (public | (literal or set()), "__all__" not in names)
        self._exports[module] = result
        return result

    def resolve(self, module, name, seen=frozenset()):
        """(verdict, origin): kept, removed, external or unknown for ``name`` taken from ``module``,
        with the removed module it ends in."""
        key = (module, name)
        state = self.status(module)
        if state == "external":
            return "external", None
        if state == "removed":
            return "removed", module
        found = []
        if self.live(module) is not None:
            names, stars = self.bindings(module)
            for kind, *rest in names.get(name, []):
                if kind == "def":
                    found.append(("kept", None))
                elif kind == "module":
                    found.append((self.status(rest[0]), rest[0]))
                elif (rest[0], rest[1]) not in seen | {key}:
                    # Not the question that is being answered: ``from . import sub`` in a package's own
                    # __init__ binds ``sub`` from the package itself, which is the submodule looked up below.
                    found.append(self.resolve(rest[0], rest[1], seen | {key}))
            if not found:
                for source in stars:  # a star import binds it only where the starred module exports it
                    if self.status(source) != "external" and name in self.exported(source)[0]:
                        found.append(self.resolve(source, name, seen | {key}))
        if not found:
            below = module + "." + name
            if self.status(below) != "external":
                found.append((self.status(below), below))
        if not found:
            if self.live(module) is None and self.by_module.get(module) is not None:
                return "removed", module  # bound by an __init__.py that the scope removes
            return "unknown", None
        gone = [origin for verdict, origin in found if verdict == "removed"]
        if len(gone) == len(found):
            return "removed", gone[0]
        return next(((verdict, origin) for verdict, origin in found if verdict != "removed"), ("unknown", None))

    def owner(self, module):
        """The file a removed dotted ``module`` is, where the tree names one: its own file, or the
        ``__init__.py`` of its package; None for a package that is only a directory."""
        return self.by_module.get(module)


def _parse(file, name):
    """The module of the Python source ``file``, or None: it is a link, too large, not UTF-8 (the
    positions the edits are made at are bytes of the file), or it does not parse with this
    interpreter (another Python's syntax, a template). A byte order mark is passed over
    (_source)."""
    try:
        if file.is_symlink() or file.stat().st_size > MAX_SOURCE:
            return None
        data = _source(file.read_bytes())[1]
        data.decode("utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(data, filename=name)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


BOM = b"\xef\xbb\xbf"


def _source(data):
    """(the byte order mark a file begins with or nothing, the bytes after it): the positions of a
    parsed module count from after the mark."""
    return (BOM, data[len(BOM):]) if data.startswith(BOM) else (b"", data)


def _parents(tree):
    table = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            table[child] = node
    return table


MAIN = "__main__"  # the level of a statement under ``if __name__ == "__main__":`` at the level of a module


def _main_guard(test):
    """Whether ``test`` is ``__name__ == "__main__"``, either way round: what stands under such an
    ``if`` runs when the file is run as a program, never when it is imported."""
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    sides = (test.left, test.comparators[0])
    return (any(isinstance(side, ast.Name) and side.id == "__name__" for side in sides)
            and any(isinstance(side, ast.Constant) and side.value == "__main__" for side in sides))


def _context(node, above):
    """(the scope a statement binds in, whether a handler of its ``try`` catches a failed import,
    whether it stands under ``if TYPE_CHECKING``, whether it stands under
    ``if __name__ == "__main__":`` at the level of a module)."""
    scope, guarded, typing_only, main, current = None, False, False, False, node
    while current in above:
        parent = above[current]
        if scope is None:
            if isinstance(parent, ast.If) and _main_guard(parent.test) and any(current is item for item in parent.body):
                main = True
            if isinstance(parent, ast.Try) and any(current is item for item in parent.body):
                for handler in parent.handlers:
                    kinds = ([] if handler.type is None else
                             [handler.type] if not isinstance(handler.type, ast.Tuple) else handler.type.elts)
                    caught = {kind.id if isinstance(kind, ast.Name) else kind.attr if isinstance(kind, ast.Attribute)
                              else "?" for kind in kinds}
                    if handler.type is None or caught & CATCHES_IMPORT:
                        guarded = True
            if isinstance(parent, ast.If) and any(current is item for item in parent.body):
                test = parent.test
                if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"):
                    typing_only = True
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.Module)):
                scope = parent
                main = main and isinstance(parent, ast.Module)  # inside a function or a class it is that level's
        current = parent
    return scope, guarded, typing_only, main


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id] + parts[::-1]) if isinstance(node, ast.Name) else None


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_OWN_SCOPE = (*_FUNCTIONS, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _body(function):
    return function.body if isinstance(function.body, list) else [function.body]


def _local(function, name):
    """Whether ``name`` is a name of ``function``'s own (a def or a lambda): a parameter, or bound in
    its body (assigned, a loop's or a ``with``'s target, imported, defined, deleted, caught) and not
    declared ``global`` or ``nonlocal`` there. Python then reads the name from the function itself
    wherever it stands in that body, so nothing there means what the module binds under the name.

    Only what is certain: a binding inside a comprehension, a class or a function nested in the body
    is theirs and makes nothing local here (so a name bound by ``:=`` inside a comprehension is
    missed, and its uses count as uses). And not where anything inside the function, however deep,
    declares the name ``global``: a nested function or a class body that does reads what the
    module binds, through every name of its own the functions around it have."""
    if any(isinstance(node, ast.Global) and name in node.names for node in ast.walk(function)):
        return False
    arguments = function.args
    if any(item.arg == name for item in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                         *filter(None, (arguments.vararg, arguments.kwarg)))):
        return True
    bound, stack = False, list(_body(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            if name in node.names:
                return False
        elif isinstance(node, ast.Name):
            bound = bound or (node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound = bound or any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound = bound or node.name == name  # the statement binds its name here; what is in it is its own
        elif isinstance(node, ast.ExceptHandler):
            bound = bound or node.name == name
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            bound = bound or node.name == name
        elif isinstance(node, ast.MatchMapping):
            bound = bound or node.rest == name
        if not isinstance(node, _OWN_SCOPE):
            stack.extend(ast.iter_child_nodes(node))
    return bound


def _used(scope, name, chain=None):
    """The places in ``scope`` (a module, a class or a function) that use what an import binds there
    under ``name``: for a plain ``import a.b.c`` the attribute chains ``chain`` and those below it,
    else the name itself where it is read or deleted (``name``, ``del name``, ``name += 1``).
    Nothing inside a function that has the name for its own (_local): only what such a function
    evaluates where it is defined (its decorators, default values and annotations) can mean the
    import.

    Where a function only binds the name again, that is no use. Where a module or a class does so
    at its own level (``name = None`` in the other branch of a conditional import, a loop's target)
    it is one: the name stays a name of the module, which other files take from it (by an import,
    a star import, ``__all__``). Without the import the branch that ran it would leave the module
    without the name while the file still reads as one that has it, and the files that take it
    would fail in a tree that is called sound."""
    exported = isinstance(scope, (ast.Module, ast.ClassDef))
    found, stack = [], [(scope, True)]
    while stack:
        node, own = stack.pop()  # ``own``: at the scope's own level, in no function, class or comprehension below it
        if chain is None:
            if isinstance(node, ast.Name) and node.id == name and (
                    isinstance(node.ctx, (ast.Load, ast.Del)) or exported and own):
                found.append(node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
                found.append(node.target)  # it reads the name before it binds it
        elif isinstance(node, ast.Attribute):
            text = _dotted(node)
            if text is not None and (text == chain or text.startswith(chain + ".")):
                found.append(node)
        below = own and (node is scope or not isinstance(node, _OWN_SCOPE))
        if node is not scope and isinstance(node, _FUNCTIONS) and _local(node, name):
            inside = {id(item) for item in _body(node)}
            stack.extend((child, False) for child in ast.iter_child_nodes(node) if id(child) not in inside)
        else:
            stack.extend((child, below) for child in ast.iter_child_nodes(node))
    return found


def _uses(scope, name, chain=None):
    """The lines of ``scope`` where what an import binds under ``name`` is used (_used)."""
    return sorted({node.lineno for node in _used(scope, name, chain)})


def _deferred(tree, above, name, chain):
    """Whether every use of ``name`` in the file (_used) is inside a function body, or under
    ``if __name__ == "__main__":``: it runs when the function is called or the file is run, not
    when the module is imported. Not a use at the level of the module or of a class body, in a
    decorator, a default value or a base class."""
    for node in _used(tree, name, chain):
        current, inside = node, False
        while current in above:
            parent = above[current]
            if isinstance(parent, _FUNCTIONS):
                if any(current is item for item in _body(parent)):
                    inside = True
                    break
            elif isinstance(parent, ast.If) and _main_guard(parent.test) and any(current is item for item in parent.body):
                inside = True
                break
            current = parent
        if not inside:
            return False
    return True


def _offsets(data):
    starts, position = [], 0
    for line in data.splitlines(keepends=True):
        starts.append(position)
        position += len(line)
    return starts


def _span(starts, node):
    return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset


def _apply(data, starts, edits, keep_lines):
    """``data`` with ``edits`` ((node, new text, whether it is a whole statement)) made. With
    ``keep_lines`` every line keeps its number: a statement's new text goes on its last line and
    the lines before it stay, empty; an expression inside a statement (a list of ``__all__``) is
    written where it began, and the lines it no longer needs follow the line it ended on."""
    changes = []
    for node, text, whole in edits:
        start, end = _span(starts, node)
        lines = node.end_lineno - node.lineno
        if not keep_lines or not lines:
            changes.append((start, end, text))
        elif whole:
            changes.append((start, end, "\n" * lines + " " * node.col_offset + text))
        else:
            changes.append((start, end, text))
            stop = data.find(b"\n", end)
            stop = len(data) if stop < 0 else stop
            changes.append((stop, stop, "\n" * lines))
    out = bytearray(data)
    for start, end, text in sorted(changes, key=lambda change: (change[0], change[1]), reverse=True):
        out[start:end] = text.encode("utf-8")
    return bytes(out)


def _all_literals(tree):
    """(statement, literal or None) for what the module's top level does to ``__all__`` with literals:
    an assignment, ``+=``, ``.extend([...])`` (each with its list) and ``.append("name")`` (None)."""
    found = []

    def literals(value):
        return [node for node in ast.walk(value) if isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts)]

    def visit(statements):
        for node in statements:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                found.extend((node, item) for item in literals(node.value))
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name) \
                    and node.target.id == "__all__" and node.value is not None:
                found.extend((node, item) for item in literals(node.value))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                    and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name) \
                    and node.value.func.value.id == "__all__":
                if node.value.func.attr == "extend":
                    for argument in node.value.args:
                        found.extend((node, item) for item in literals(argument))
                elif node.value.func.attr == "append" and len(node.value.args) == 1 and isinstance(
                        node.value.args[0], ast.Constant) and isinstance(node.value.args[0].value, str):
                    found.append((node, None))
            elif isinstance(node, (ast.If, ast.While, ast.For)):
                visit(node.body), visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body), visit(node.orelse), visit(node.finalbody)
                for handler in node.handlers:
                    visit(handler.body)
            elif isinstance(node, ast.With):
                visit(node.body)

    visit(tree.body)
    return found


def strip_file(project, path):
    """(the new bytes or None, a record) for the kept Python file ``path`` of ``project``.

    An import statement brings removed code in when it names a removed module (``import a.b.c``,
    ``from a.b import *``), takes a name from one (``from a.b import n``) or takes from a kept
    module a name that ends in one: a removed submodule, or a name the kept module itself
    imports from removed code, followed through the kept modules' re-exports and star imports.

    A name is stripped only where the file does not use it (_used): in the scope the import binds
    it in, the name is nowhere read or deleted (for a plain ``import a.b.c``: no attribute chain
    a.b.c), and a module does not bind it again at its own level. Nothing inside a function that
    has the name for its own (a parameter, a local variable) is a use of it. The entries
    of a literal ``__all__`` that name it go with it. A name that is used is never stripped: it
    is a boundary violation (``violations``: line, name, the removed module, where it is used,
    the level the statement stands at, and whether every use is inside a function body). The
    statement stays and fails where it stands: when the kept module is imported, unless it
    stands inside a function or under ``if __name__ == "__main__":`` (the level MAIN: it runs
    when the file is run as a program, never when it is imported). Left alone (``left_alone``): an import under a ``try`` whose handler catches a
    failed import (the file says itself what happens without the module), one under
    ``if TYPE_CHECKING`` and ``from __future__``. What a star import of a kept module no longer
    brings is listed (``star_losses``): the statement stays, the names leave ``__all__`` where
    they are unused and are violations where they are used.

    Every line keeps its number: a removed statement becomes ``pass`` on its last line, a shortened
    one is written again on its last line (``line_numbers_kept`` false for the rare file where
    that does not parse and the statements are written where they began). The record's
    ``unread`` is true for a file that could not be read as Python source: nothing of it is
    known, and it is left as it is."""
    record = {"edits": [], "violations": [], "left_alone": [], "star_losses": []}
    tree = project.tree(path)
    if tree is None:
        return None, {**record, "unread": True, "why": "it is no Python source that parses"}
    mark, data = _source((project.root / path).read_bytes())
    above, starts = _parents(tree), _offsets(data)

    def text(node):
        return data[slice(*_span(starts, node))].decode("utf-8")

    edits, gone = [], set()  # (node, new text, whole statement); names no longer bound at the module's top level
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in sorted(imports, key=lambda item: (item.lineno, item.col_offset)):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        scope, guarded, typing_only, main = _context(node, above)
        level = (MAIN if main else "module" if isinstance(scope, ast.Module)
                 else type(scope).__name__ + " " + getattr(scope, "name", ""))
        candidates = []  # (alias, the name it binds, attribute chain, the removed module, the names a star binds)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if project.status(alias.name) == "removed":
                    # ``import a.b.c`` binds ``a``: its uses are the attribute chains a.b.c. A name of one part
                    # (``import a``, or any ``as n``) is used wherever the name stands.
                    chain = alias.name if not alias.asname and "." in alias.name else None
                    candidates.append((alias, alias.asname or alias.name.split(".")[0], chain, alias.name, None))
        else:
            source = project.absolute(path, node)
            state = project.status(source)
            if state == "external":
                continue
            for alias in node.names:
                if alias.name != "*":
                    verdict, origin = project.resolve(source, alias.name)
                    if verdict == "removed":
                        candidates.append((alias, alias.asname or alias.name, None, origin, None))
                    continue
                names, exact = project.exported(source)
                if state == "removed":
                    candidates.append((alias, "*", None, source, sorted(names)))
                    continue
                lost = sorted(name for name in names if project.resolve(source, name)[0] == "removed")
                used = {name: lines for name in lost if (lines := _uses(scope, name))}
                if lost:
                    # The statement stays: the kept module still exports the rest. What it no longer brings
                    # is not bound here any more: out of __all__ where unused, a violation where used.
                    record["star_losses"].append({"line": node.lineno, "statement": text(node), "from": source,
                                                  "names": lost[:MAX_NAMED], "names_total": len(lost),
                                                  "used": {name: lines[:MAX_NAMED] for name, lines in used.items()},
                                                  "exact_all": exact})
                    if isinstance(scope, ast.Module):
                        gone |= set(lost) - set(used)
                    for name, lines in used.items():
                        record["violations"].append({
                            "line": node.lineno, "end_line": node.end_lineno, "statement": text(node), "level": level,
                            "name": name, "removed_module": project.resolve(source, name)[1],
                            "used_at_lines": lines[:MAX_NAMED], "through_star": True,
                            "uses_only_inside_functions": _deferred(tree, above, name, None)})
        if not candidates:
            continue
        where = {"line": node.lineno, "end_line": node.end_lineno, "statement": text(node), "level": level}
        if guarded or typing_only:
            record["left_alone"].append({**where, "why": "guarded" if guarded else "type_checking",
                                         "names": [item[1] for item in candidates],
                                         "removed_modules": sorted({item[3] for item in candidates})})
            continue
        dropped = []
        for alias, bound, chain, origin, star in candidates:
            if star is not None:
                used = {name: lines for name in star if (lines := _uses(scope, name))}
            else:
                lines = _uses(scope, bound, chain)
                used = {bound: lines} if lines else {}
            if not used:
                dropped.append((alias, alias.name if chain else bound, origin, star))
                continue
            for name, lines in used.items():
                record["violations"].append({
                    **where, "name": alias.name if chain else name, "removed_module": origin,
                    "used_at_lines": lines[:MAX_NAMED],
                    "uses_only_inside_functions": _deferred(tree, above, name, chain)})
        if not dropped:
            continue
        if isinstance(scope, ast.Module):
            for _, bound, _, star in dropped:
                gone |= set(star) if star is not None else {bound}
        remaining = []
        for alias in node.names:
            if all(alias is not item[0] for item in dropped):
                remaining.append(alias)
            elif isinstance(node, ast.Import) and not alias.asname and "." in alias.name:
                # ``import a.b.c`` also binds ``a`` and imports the packages above the removed module: what is
                # kept of that stays imported, so that a use of ``a.other`` finds what it found.
                parts = alias.name.split(".")
                kept = next((".".join(parts[:size]) for size in range(len(parts) - 1, 0, -1)
                             if project.status(".".join(parts[:size])) == "kept"), None)
                if kept is not None and not any(other.name == kept and not other.asname for other in remaining):
                    remaining.append(ast.alias(name=kept))
        if remaining:
            fresh = ast.Import(names=remaining) if isinstance(node, ast.Import) else ast.ImportFrom(
                module=node.module, names=remaining, level=node.level)
            new = ast.unparse(ast.fix_missing_locations(fresh))
        else:
            new = "pass"
        edits.append((node, new, True))
        record["edits"].append({**where, "kind": "names_removed" if remaining else "statement_removed",
                                "names": [item[1] for item in dropped],
                                "removed_modules": sorted({item[2] for item in dropped}), "after": new,
                                **({"star_bound": sorted(name for item in dropped if item[3] is not None
                                                         for name in item[3])[:MAX_NAMED]}
                                   if any(item[3] is not None for item in dropped) else {})})
    if gone:  # the entries of a literal __all__ that name what the module no longer binds
        for statement, literal in _all_literals(tree):
            if literal is None:
                if statement.value.args[0].value in gone:
                    edits.append((statement, "pass", True))
                    record["edits"].append({"line": statement.lineno, "end_line": statement.end_lineno,
                                            "statement": text(statement), "level": "module", "kind": "all_entry_removed",
                                            "names": [statement.value.args[0].value], "after": "pass"})
                continue
            lost = [item.value for item in literal.elts if item.value in gone]
            if not lost:
                continue
            fresh = type(literal)(elts=[item for item in literal.elts if item.value not in gone], ctx=ast.Load())
            new = ast.unparse(ast.fix_missing_locations(fresh))
            edits.append((literal, new, False))
            record["edits"].append({"line": literal.lineno, "end_line": literal.end_lineno, "statement": text(literal),
                                    "level": "module", "kind": "all_entries_removed", "names": lost, "after": new})
    if not edits:
        return None, record
    out = _apply(data, starts, edits, True)
    if not _still_python(out, path) or out.count(b"\n") != data.count(b"\n"):
        # A statement that shares its first line with another one (``a = 1; from x import (``): written
        # again where it began, without keeping the line numbers.
        out = _apply(data, starts, edits, False)
        if not _still_python(out, path):
            # No edit of this file is made: what it would have stripped stays and fails as on a tree
            # whose files were only left out, which is said.
            return None, {**record, "edits": [], "unwritable": len(record["edits"])}
        record["line_numbers_kept"] = False
    return mark + out, record


def _still_python(data, name):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(data, filename=name)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


ES_FUNCTION = "function"  # the level of an import of a TypeScript or JavaScript file that stands in a function


def _stripped_as_meant(before, after, edited):
    """Whether the text a strip made of a TypeScript or JavaScript file is what the strip meant
    (``before``, ``after``: es_imports.statements of the original and of the stripped text;
    ``edited``: the lines of the statements that were edited): the reader gets to its end, it
    is unsure of nothing on an edited line and of nothing that it was sure of in the original,
    every export and every such place on a line that was not edited is there as it was, and no
    export is there that the original has not. A statement that is cut in the wrong place (``export`` left without
    what it exports) shows as one of these."""
    def more(new, old):  # whether the stripped text holds something the original has not, each counted once
        left = list(old)
        return any(item not in left or left.remove(item) for item in new)

    return (after["complete"] and not any(line in edited for _, line in after["undecided"])
            and not more([what for what, _ in after["undecided"]], [what for what, _ in before["undecided"]])
            and not more([export[1:] for export in after["exports"]], [export[1:] for export in before["exports"]])
            and all(export in after["exports"] for export in before["exports"] if export[0] not in edited)
            and all(place in after["undecided"] for place in before["undecided"] if place[1] not in edited))


def _not_closed(text, path):
    """Why a TypeScript or JavaScript file was not read to its end, in words: what does not close, and where."""
    from . import es_modules
    try:
        places = [item for item in es_modules.read(text, path)["undecided"] if item["what"] in ("unterminated", "unbalanced")]
        two_ways = es_modules.two_ways(text, path)
    except (RecursionError, LookupError, ValueError, TypeError, AttributeError):
        places, two_ways = [], None
    if two_ways is not None:
        # The reader stopped where reading on could have hidden code: it says so, and nothing is guessed.
        return ("a slash or a < at line %d may divide and compare, or begin a regular expression or an element, and "
                "what stands around it does not say which" % two_ways)
    if not places:
        return "it could not be read to its end"
    return "a %s does not close at line %d" % (
        "bracket" if places[0]["what"] == "unbalanced" else "string, a comment, a template or an element", places[0]["line"])


def strip_es_file(root, path, files, removed, tree=None):
    """(the new bytes or None, a record) for the kept TypeScript or JavaScript file ``path`` of
    the tree at ``root``: strip_file for a file of an ES-module project, with the same record.
    ``files``: the tree's tracked files; ``removed``: those the scope leaves out; ``tree``: the
    es_imports.Tree of the two, where the caller has one. The file is read without a parser
    (es_imports.statements), and an import brings removed code in when its specifier names a
    removed file (Tree.targets: by its place, or by a name the project gives its own files; a
    package names none; beside a declaration file the JavaScript file it declares, which is the
    one named where both go).

    A statement imports from one module, so one that names a removed file is taken out whole
    or it stays:

    - taken out (an edit, ``statement_removed``): ``import "./gone"``, ``export ... from
      "./gone"`` (the names leave the barrel, as they leave a literal ``__all__``), and an import
      none of whose names the file writes anywhere else. Of such an import the names marked
      ``type`` stay, as ``import type { ... }`` of the same file (``names_removed``): what the
      file writes of them is types, and a type checker then misses the removed file and not a
      name. A semicolon and its line breaks are
      left in its place: an empty statement may stand wherever an import does, so the file
      still parses and every line keeps its number, the code before the statement and the code
      after it stay two statements (without it ``const a = f`` and a line that begins with a
      bracket would read as one call), and a test that never asks for the names runs as it did;
    - left alone (``left_alone``, ``type_checking``): an import of types (``import type``, names
      that are all marked ``type``, any import of a declaration file, and in a TypeScript file
      an import all of whose names the removed file exports as types alone, Tree.erased: a
      compiler erases it). It loads nothing when the file runs;
    - a boundary violation (``violations``): an import one of whose names the file writes
      elsewhere. The statement stays whole and fails where it stands, when the kept module is
      loaded. Where the removed file does not settle that a name is a type (it exports it as a
      value too, hands it on from a package, or was not read to its end), a name written only in
      types counts as used: the tree then says less than it could, never more;
    - a violation that no edit can take out: ``import("./gone")`` and ``require("./gone")`` are
      expressions in the file's code. They fail when they run: at the load of the module, unless
      they stand in a function the reader lists (the level ES_FUNCTION).

    A name a kept file hands on from a removed one (a barrel's ``export { name } from``, its
    ``export * from``, a name it imports and lists) is followed into the files that take it from
    the kept file, as Python's is (Tree.lost): in an ``import { ... }`` or an ``export { ... }
    from`` of the kept file the name is taken out of the braces where this file writes it
    nowhere else (``names_removed``; the rest of the statement stays), and is a violation that
    names the kept file (``through``) where it does. A name that is a type where it comes from
    stays. A file that takes such a kept file whole cannot be edited for the names it loses
    (Tree.loses) and is a violation with ``through``, one for each removed file they come from:
    ``require("./kept")``, ``import("./kept")`` and ``export * as name from "./kept"`` always, and
    a namespace (``import * as name``) where the file reads one of the lost names of it
    (``name.lost``), writes the name without a member, or a removed file behind an ``export *``
    does not say what it has. Not followed further: what such a file does with the value.

    ``export import name = require("./gone")`` is one statement with its ``export``: taken out
    whole where the file writes the name nowhere else, a violation where it does.

    ``unread`` is true for a file that could not be read to its end (a link, too large, not
    UTF-8, a string or a bracket that never closes), with ``why`` in words: nothing of it is known. The stripped text
    is read again before it is written (_stripped_as_meant): it has to be read to its end, hold
    nothing the reader is unsure of that the original did not hold, and export what the
    original exports outside the statements that were edited and nothing else. Otherwise no
    edit is made (``unwritable``): the statements stay and fail where they stand."""
    from . import es_imports

    tree = es_imports.Tree(root, files) if tree is None else tree
    record = {"edits": [], "violations": [], "left_alone": [], "star_losses": []}
    file = Path(root) / path
    try:
        if file.is_symlink() or file.stat().st_size > MAX_SOURCE:
            return None, {**record, "unread": True, "why": "it is a link, or larger than %d bytes" % MAX_SOURCE}
        text = file.read_bytes().decode("utf-8")
        found = es_imports.statements(text, path)
    except UnicodeError as error:
        return None, {**record, "unread": True, "why": "it could not be read as text of UTF-8 (%s)" % type(error).__name__}
    except (OSError, RecursionError, LookupError, ValueError, TypeError, AttributeError) as error:
        # The file could not be opened, or the reader failed on its text: not the text's encoding.
        return None, {**record, "unread": True, "why": "it could not be read (%s)" % type(error).__name__}
    if not found["complete"]:
        return None, {**record, "unread": True, "why": _not_closed(text, path)}
    written, changes = found["written"], []  # (start, end, the text that takes its place)

    def lines(start, end):
        return "\n" * text.count("\n", start, end)

    for item in found["imports"]:
        files = tree.targets(item["module"], path, item["how"])
        named = [name for name in files if name in removed]
        whole = item["start"] is not None
        where = {"line": item["line"], "end_line": item["end_line"],
                 "statement": text[item["start"]:item["end"]] if whole else item["how"] + " " + str(item["module"]),
                 "level": ES_FUNCTION if item["inside"] else "module"}
        # With a setting that keeps imports, a statement that is one of types by its names' marks alone loads;
        # and an import one of whose names the file exports again is kept by a compiler that sees one file.
        typed = item["type_only"] and not (item["modifiers"] and tree.project.keeps_imports)
        erased = (whole and item["how"] == "static" and not item["exported"]
                  and tree.erased(path, item["module"], item["takes"]))
        if not named:
            # A kept file that hands names on from removed ones: the names are followed into this statement.
            through = files[0] if files else None
            if through is None or typed or erased:
                continue
            if not item["items"]:
                # The kept file taken whole: this statement cannot be edited for what the file no longer has.
                loses = tree.loses(through, removed) if item["namespace"] or item["how"] in ("require", "dynamic") else {}
                uses = written.get(item["namespace"]) if item["how"] == "static" else None
                if item["how"] == "static" and (uses is None or not (uses["bare"] or "*" in loses or set(uses["members"]) & set(loses))):
                    continue  # a namespace the file never writes, or reads only what the kept file still has
                for origin in sorted({origin for name, origin in loses.items()
                                      if uses is None or uses["bare"] or name == "*" or name in uses["members"]}):
                    record["violations"].append({
                        **where, "name": item["namespace"] or item["module"], "removed_module": origin, "removed_file": origin,
                        "through": through, "used_at_lines": (uses["lines"] if uses else [item["line"]])[:MAX_NAMED],
                        "uses_only_inside_functions": uses["deferred"] if uses else item["inside"]})
                continue
            lost = {index: origin for index, entry in enumerate(item["items"])
                    if not entry["type_only"] and (origin := tree.lost(through, entry["name"], removed)) is not None
                    and tree.kind(through, entry["name"]) != "type"}
            used = {index: written[item["items"][index]["as"]] for index in lost
                    if item["how"] == "static" and item["items"][index]["as"] in written}
            for index, uses in used.items():
                record["violations"].append({**where, "name": item["items"][index]["as"], "removed_module": lost[index],
                                             "removed_file": lost[index], "through": through,
                                             "used_at_lines": uses["lines"][:MAX_NAMED],
                                             "uses_only_inside_functions": uses["deferred"]})
            dropped = [index for index in lost if index not in used]
            if dropped:
                start, end = item["inner"]
                stay = [entry["text"] for index, entry in enumerate(item["items"]) if index not in dropped]
                inner = (" " + ", ".join(stay) + " " if stay else "") + lines(start, end)
                changes.append((start, end, inner))
                record["edits"].append({**where, "kind": "names_removed", "names": [item["items"][index]["as"] for index in dropped],
                                        "removed_modules": sorted({lost[index] for index in dropped}), "through": through,
                                        "after": text[item["start"]:start] + inner + text[end:item["end"]]})
            continue
        target = named[-1]
        if typed or erased:
            record["left_alone"].append({**where, "why": "type_checking", "names": item["binds"], "removed_modules": [target]})
            continue
        used = {name: written[name] for name in item["binds"] if name in written} if whole else {
            item["module"]: {"lines": [item["line"]], "deferred": item["inside"]}}
        for name, uses in used.items():
            record["violations"].append({**where, "name": name, "removed_module": target, "removed_file": target,
                                         "used_at_lines": uses["lines"][:MAX_NAMED],
                                         "uses_only_inside_functions": uses["deferred"]})
        if not used:
            # The names marked ``type`` stay, as an import (in a barrel: an export) of types: the file writes
            # them in types alone, and a barrel goes on handing the types on.
            marked = [re.sub(r"\Atype\s+", "", entry["text"]) for entry in item["items"] if entry["type_only"]]
            word = "export" if item["how"] == "reexport" else "import"
            after = word + " type { " + ", ".join(marked) + " } from " + item["written_as"] + ";" if marked else ";"
            changes.append((item["start"], item["end"], after + lines(item["start"], item["end"])))
            record["edits"].append({**where, "kind": "names_removed" if marked else "statement_removed", "names": item["binds"],
                                    "removed_modules": [target], "after": after})
    if not changes:
        return None, record
    out = text
    for start, end, after in sorted(changes, reverse=True):
        out = out[:start] + after + out[end:]
    try:
        meant = _stripped_as_meant(found, es_imports.statements(out, path),
                                   {line for edit in record["edits"] for line in range(edit["line"], edit["end_line"] + 1)})
    except (RecursionError, LookupError, ValueError, TypeError, AttributeError):
        meant = False
    if not meant:
        return None, {**record, "edits": [], "unwritable": len(record["edits"])}
    return out.encode("utf-8"), record


# ---- the tree ----------------------------------------------------------------------------------------------------

def _git(root, *arguments, check=True):
    """Git on the repository of the tree. It is the user's: the tree's commit starts none of Git's
    own maintenance there (after a commit Git may pack and prune the repository, and drop its
    worktrees whose folders are long gone), and nothing here asks for any."""
    result = run_git(Path(root), "-c", "commit.gpgsign=false", "-c", "user.name=nanolize",
                     "-c", "user.email=nanolize@localhost", "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                     *arguments, timeout=300)
    if check and result.returncode:
        raise RuntimeError("Git " + arguments[0] + " failed: " + result.stderr.decode("utf-8", "replace")[:500])
    return result


# The levels at which a statement does not run when its module is imported: inside a function (it runs when
# the function is called) and under ``if __name__ == "__main__":`` (when the file is run as a program).
_INSIDE = ("FunctionDef", "AsyncFunctionDef", "Lambda", MAIN, ES_FUNCTION)


def strip(root, files, plan, protected=()):
    """What the scope baseline of ``plan`` changes in the original tree at ``root`` (``files``: its
    tracked files), without changing it: ``(lists(plan, protected), {path: new bytes}, report,
    the Project)``. The new bytes are those of the stripped source files and of the files the
    lists name under ``sections``, which are no file to take out (``remove`` is without them).

    The report names, for every kept Python source file of the plan with something to say, its
    record (strip_file), and likewise for every kept TypeScript or JavaScript source file of a
    Node package (strip_es_file, after the Python files; ``kept_node_files`` counts them where
    there are any; a script without a package.json above it is left as it is),
    and counts them: ``files`` ({path: record}), ``refused`` (carried and
    verifier-owned files that would have been edited: no candidate may change them, so the tree
    does not either), ``namespaces`` (packages that lose their ``__init__.py`` and keep files
    below it: importable, and binding nothing of their own), ``violations`` (each with its file
    and the removed capabilities that own the module: the boundary violations, known before any
    check runs), ``blocking`` ({kept file: the removed modules it still imports where it is
    imported}: such a file cannot be imported in the tree), ``sound`` (whether a check that fails in
    the tree can be said to fail for the scope: no file blocks and every kept file was read) and
    ``totals``."""
    from . import es_imports

    found = lists(plan, protected)
    tracked = set(files)
    # A file of which every candidate holds a part is not taken out: it is written with that part (below).
    sections = {name: text for name, text in (found.get("sections") or {}).items() if name in tracked}
    remove = [name for name in found["remove"] if name in tracked and name not in sections]
    project = Project(root, remove, [name for name in tracked if name.endswith(".py")])
    untouched, gone = set(found["untouched"]), set(remove)
    inventory = plan.get("inventory") or ()
    kept = sorted(name for name in inventory if isinstance(name, str) and name.endswith(".py")
                  and name in tracked and name not in gone)
    # Of the TypeScript and JavaScript files the ones of a Node package (a package.json stands above them).
    kept_es = sorted(es_imports.package_sources((name for name in inventory if isinstance(name, str) and name in tracked
                                         and name not in gone), tracked))
    es_tree = es_imports.Tree(root, tracked) if kept_es else None  # read from the original files, as Project is
    edits, report = {}, {"files": {}, "refused": [], "unread": [], "unread_why": {}}
    blocking = {}  # kept file -> the removed modules it still imports where it is imported

    def stays(path, record):
        """The edits of a file that is not written: what they would have taken out stays in it."""
        for edit in record["edits"]:
            if not edit["level"].startswith(_INSIDE):
                blocking.setdefault(path, set()).update(edit.get("removed_modules", ()))

    for path in [*kept, *kept_es]:
        new, record = (strip_file(project, path) if path.endswith(".py")
                       else strip_es_file(root, path, tracked, gone, es_tree))
        if record.get("unread"):
            report["unread"].append(path)
            report["unread_why"][path] = record.get("why") or "it could not be read"
            continue
        if new is not None and path in untouched:
            # No candidate may change this file, so the tree does not: what it imports of removed code stays.
            report["refused"].append({"path": path, "edits": len(record["edits"])})
            stays(path, record)
            new, record = None, {**record, "edits": []}
        if any(record[key] for key in ("edits", "violations", "left_alone", "star_losses")) or record.get("unwritable"):
            report["files"][path] = record
        if new is not None:
            edits[path] = new
    owners = _owners(plan)
    removed = set(_names((plan.get("selection") or {}).get("removed")))
    violations = []
    for path, record in report["files"].items():
        for item in record["violations"]:
            module = item.get("removed_module")
            # Of a TypeScript or JavaScript file the removed module is the removed file itself.
            file = item.get("removed_file") or (project.owner(module) if module else None)
            # Where the violation fails. An import statement that stays raises where it stands: when the kept
            # module is imported, unless it stands inside a function or under the guard of a file that is run
            # as a program. A name a star import no longer brings raises where it is used: at the import of
            # the module unless every use is inside a function or under that guard.
            inside = item["level"].startswith(_INSIDE)
            at_import = not item["uses_only_inside_functions"] if item.get("through_star") else not inside
            violations.append({"path": path, "line": item["line"], "name": item["name"], "removed_module": module,
                               # the kept file a name of a TypeScript or JavaScript file is handed on by
                               **({"through": item["through"]} if item.get("through") else {}),
                               "capabilities": sorted(set(owners.get(file, ())) & removed) if file else [],
                               "level": "main" if item["level"] == MAIN else "function" if inside else "module",
                               "at_import": at_import,
                               "uses_deferred": item["uses_only_inside_functions"],
                               "used_at_lines": item["used_at_lines"]})
            if at_import:
                blocking.setdefault(path, set()).add(module)
    for path, record in report["files"].items():
        if record.get("unwritable"):  # its statements could not be written: they stay, and fail where they stand
            blocking.setdefault(path, set())
    statements = [edit for record in report["files"].values() for edit in record["edits"]]
    report.update(
        namespaces=sorted(project.namespaces), violations=violations,
        # The kept files that still import removed code where they are imported: a violation that fails at
        # import, an import in a file no candidate may change, a file whose edits could not be written.
        blocking={path: sorted(module for module in modules if module) for path, modules in sorted(blocking.items())},
        totals={"kept_python_files": len(kept), **({"kept_node_files": len(kept_es)} if kept_es else {}),
                "files_changed": len(edits),
                "statements_removed": sum(edit["kind"] == "statement_removed" for edit in statements),
                "statements_shortened": sum(edit["kind"] == "names_removed" for edit in statements),
                "all_edits": sum(edit["kind"].startswith("all_") for edit in statements),
                "names_removed": sum(len(edit["names"]) for edit in statements if not edit["kind"].startswith("all_")),
                "violations": len(violations),
                "violations_at_import": sum(item["at_import"] for item in violations),
                "left_alone": sum(len(record["left_alone"]) for record in report["files"].values()),
                "unread": len(report["unread"]), "refused": len(report["refused"]),
                "removed_source": len([name for name in found["source"] if name in tracked]),
                "removed_resources": len([name for name in found["resources"] if name in tracked]),
                # Only where there are any: the files beside capabilities kept whole that no candidate holds.
                **({"kept_files_left_out": len([name for name in found["kept"] if name in tracked])}
                   if any(name in tracked for name in found["kept"]) else {}),
                # Only where there are any: the shared runner files written with their test runner's section alone.
                **({"sections_kept": len(sections)} if sections else {})})
    edits.update({name: text.encode("utf-8") for name, text in sections.items()})
    # Whether what fails in the tree can be said to fail for the scope, check by check. Not where a kept file
    # cannot be imported in it for what the stripper left (``blocking``), or may not be for what it could not
    # read (``unread``): every check that imports such a file loses everything there, whatever it needs.
    report["sound"] = not report["blocking"] and not report["unread"]
    return {**found, "remove": remove}, edits, report, project


def build(repository, commit, tree, plan, protected=()):
    """Make ``tree`` (a path that does not exist) the scope baseline of ``plan`` at ``commit``: a
    worktree of ``repository``, detached, with one commit on top of ``commit`` that leaves the
    removed files out and holds the stripped ones. Returns ``(the lists, the report, the project)``
    of ``strip``. The worktree is removed again when anything fails before that commit.

    ``--force``: a tree of this path that Git still lists although its folder is gone (``remove``
    could not reach Git then) is made again in its place. The path is the job's own, so no other
    worktree is at it."""
    checkout = Path(tree)
    prefix = os.fsdecode(_git(repository, "rev-parse", "--show-prefix").stdout).removesuffix("\n")
    _git(repository, "worktree", "add", "--quiet", "--force", "--detach", str(checkout), commit)
    tree = checkout / prefix
    try:
        files = [name for name in _git(tree, "ls-files", "-z").stdout.decode("utf-8", "surrogateescape").split("\0") if name]
        found, edits, report, project = strip(tree, files, plan, protected)
        for name in found["remove"]:
            path = tree / name
            if path.is_symlink() or path.is_file():
                path.unlink()
                for parent in path.parents:
                    if parent == tree or any(parent.iterdir()):
                        break
                    parent.rmdir()
        for name, data in edits.items():
            (tree / name).write_bytes(data)
        _git(tree, "add", "--all", "--", ".")
        if _git(tree, "diff", "--cached", "--quiet", check=False).returncode:
            _git(tree, "commit", "--quiet", "--no-verify", "-m", "Leave out what the selection removes")
        report["head"] = _git(tree, "rev-parse", "HEAD").stdout.decode().strip()
        return found, report, project
    except BaseException:
        remove(repository, checkout)
        raise


def remove(repository, tree):
    """Take the worktree ``tree`` away, with what Git keeps of it; nothing is raised when it is gone
    already or cannot be removed whole (what is left is in the job's own directory).

    Git is asked to remove this one worktree, by its path, whether or not its folder is there: that
    also clears what Git keeps of a tree whose folder is gone. Never ``git worktree prune``: the
    repository is the user's, and a prune drops every worktree of it whose folder is not there at
    that moment, the user's own on a disk that is not mounted among them."""
    import subprocess
    tree = Path(tree)
    try:
        if tree.is_symlink():
            # A link at the job's path is no tree of the job. Git would follow it and remove the worktree it
            # leads to; the link alone goes.
            tree.unlink(missing_ok=True)
            return
        _git(repository, "worktree", "remove", "--force", str(tree), check=False)
        if tree.exists() or tree.is_symlink():  # no worktree of the repository (a plain folder), or Git left a part
            shutil.rmtree(tree, ignore_errors=True)
    except (OSError, subprocess.SubprocessError):
        pass  # Git did not answer in time: the folder is the job's own, and the next build takes its place


# ---- what the tree shows -----------------------------------------------------------------------------------------

def lost_cases(row):
    """The cases of a compared check (a report's ``checks`` item) that passed on the original and
    do not pass now, sorted; None where the two runs reported no cases to compare (a check that is
    judged by its exit status or its output alone)."""
    then, now = (row.get("baseline") or {}).get("case_status"), (row.get("current") or {}).get("case_status")
    if not isinstance(then, dict) or not then:
        return None
    now = now if isinstance(now, dict) else {}
    return sorted(case for case, value in then.items() if value == "passed" and now.get(case) != "passed")


def _said(current):
    """What a check's run on a tree said, as far as it may name what the tree lacks: what it printed
    and, for a check whose cases are compared with what the original showed (a scenario), what
    each case showed in its place (``case_assertions``: such a run prints nothing itself)."""
    parts = [str(current.get(key) or "") for key in ("stdout", "stderr")]
    shown = current.get("case_assertions")
    if isinstance(shown, dict):
        parts += [str(value) for value in shown.values()]
    return "\n".join(parts)[-MAX_OUTPUT:]


def _verdict(row):
    """Whether a compared check that regressed did so by a verdict of its run: the run ended and
    failed, or it passed and lost a case, its exit status or its output. A run that ran out of
    time or output, could not start, broke a runtime rule or did not carry the verifier's own
    cases gave no verdict: nothing is known of the check in that tree. Neither did a compiled check
    whose build gave no program there (the comparison's reason ``build_failed``): no case of it ran."""
    current = row.get("current") or {}
    return (row.get("status") == "regressed" and row.get("reason") not in ("check_report_not_trusted", "build_failed")
            and current.get("status") in ("failed", "passed") and type(current.get("exit_code")) is int)


def _digests(current):
    """The digests of what a check's run printed ([stdout, stderr]), or None where the run kept none."""
    found = [current.get("stdout_sha256"), current.get("stderr_sha256")]
    return found if all(isinstance(item, str) and item for item in found) else None


def failing(report):
    """What a comparison ``report`` of a tree (verify_capability_scope's) says of the retained checks
    that are criteria: ``({name: {"cases": lost cases or None, "exit_code", "digests": of what the
    run printed (_digests), "output": what the run said}} for those that regressed by a verdict of
    their run (_verdict), the names of those it left without one)``. A check the original itself
    failed or ran unstably is no criterion in any tree and is in neither. A run that a stopping
    signal ended on both of its starts (check_executor.stopped_twice: a job of a local pair) is
    without a verdict, whatever its status reads: it was stopped, it did not fail, so it is no
    finding of a scope, and nothing is kept, repaired or excused for it."""
    from .check_executor import stopped_twice
    failed, open_ = {}, []
    for row in report.get("checks") or []:
        if row.get("scope") != "retained" or row.get("criterion") is False:
            continue
        if stopped_twice(row.get("current")):
            open_.append(row["name"])
        elif _verdict(row):
            current = row["current"]
            failed[row["name"]] = {"cases": lost_cases(row), "exit_code": current["exit_code"],
                                   "digests": _digests(current), "output": _said(current)}
        elif row.get("status") != "passed":
            open_.append(row["name"])
    return failed, sorted(open_)


def passing(report):
    """The retained checks that are criteria and passed in the comparison ``report``."""
    return {row["name"] for row in report.get("checks") or []
            if row.get("scope") == "retained" and row.get("criterion") is not False and row.get("status") == "passed"}


def repeated(found, again, undecided=()):
    """``found`` (failing's, of the tree) without what a second run of the same checks in the same
    tree does not show again (``again``, ``undecided``: failing's two results of that run). A check
    that fails once there and not twice, or not the same way twice, fails for the machine or the
    moment, and one chance failure must not make a check the scope's for the whole job. Returns
    (what is left, the names that the second run did not show failing the same way). A check whose
    second run gave no verdict is in neither: nothing is known of it.

    A check that lost cases keeps the cases both runs lose, and is left only where there is one. A
    check that lost none (it failed by its exit status or by what it printed) must have ended with
    the same exit status both times, and where that status is 0 it must have printed the same
    both times: what it printed is all that can be held against what a candidate prints
    (explains), and the record keeps it (``digests``)."""
    left, other = {}, []
    for name, item in found.items():
        second = again.get(name)
        if name in undecided:
            continue
        common = item.get("digests") if item.get("digests") is not None and item.get("digests") == (second or {}).get("digests") else None
        if second is None or (item["cases"] is None) != (second["cases"] is None):
            other.append(name)  # it passed the second time, or reported its cases one time and not the other
        elif item["cases"] and second["cases"]:
            cases = sorted(set(item["cases"]) & set(second["cases"]))
            if cases:
                left[name] = {**item, "cases": cases, "digests": common}
            else:
                other.append(name)
        elif item["cases"] or second["cases"] or item["exit_code"] != second["exit_code"] or (
                item["exit_code"] == 0 and common is None):
            other.append(name)  # another end the second time
        else:
            left[name] = {**item, "digests": common}
    return left, sorted(other)


def confirmed(found, control, undecided=()):
    """``found`` (failing's, of the tree) without what the unchanged original does not confirm when the
    same checks run on it once more (``control``, ``undecided``: failing's two results of that run).
    A check that fails there, and for a check that reports cases the cases it loses there, are the
    machine's or the moment's, never the scope's; a check whose run there gave no verdict is not
    confirmed either. Returns (what is left, the names that are not the scope's)."""
    left, other = {}, []
    for name, item in found.items():
        again = control.get(name)
        if name in undecided:
            other.append(name)
        elif again is None:
            left[name] = item
        elif item["cases"] is None or again["cases"] is None:
            other.append(name)
        else:
            cases = sorted(set(item["cases"]) - set(again["cases"]))
            if cases:
                left[name] = {**item, "cases": cases}
            else:
                other.append(name)
    return left, sorted(other)


_NO_MODULE = re.compile(r"No module named '([A-Za-z_][\w.]*)'")
_NO_NAME = re.compile(r"cannot import name '(\w+)' from '([A-Za-z_][\w.]*)'")
_NOT_PATH = re.compile(r"[^\w.\-/]+")  # what stands between two words that may be paths
MAX_TOKEN = 300  # characters of a word that is still read as a path
# Node's and its test runners' messages for a module that is not there, each with the specifier it names:
# ``Cannot find module 'X'`` (Node's require, Jest, vitest, TypeScript's TS2307), ``Cannot find package 'X'``
# (Node's ES modules), Vite's ``Failed to resolve import "X" from "importer"`` and vite-node's
# ``Failed to load url X (resolved id: ...) in importer``. What names the importer is read beside it (_importer).
_NODE_MISSING = re.compile(r"Cannot find (?:module|package) '([^'\n]{1,300})'"
                           r"|Failed to resolve import \"([^\"\n]{1,300})\" from \"([^\"\n]{1,300})\""
                           r"|Failed to load url (\S{1,300}) \(resolved id: [^)\n]{0,300}\)(?: in (\S{1,300}))?")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")  # the colours of a terminal's report (tsc --pretty)
_IMPORTED_FROM = re.compile(r" (?:imported )?from '?([^'\s]{1,300})'?")  # Jest's ``from 'x'``, Node's ``imported from /x``
_TS_AT = re.compile(r"(\S[^\n]{0,300}?)(?:\(\d+,\d+\)|:\d+:\d+)\s*(?::|-)\s*error TS2307:\s*$")  # tsc's file before it
MAX_PACKAGES = 5000  # directories above removed files whose package.json is read for the name it states


def _importer(text, match):
    """The importer a Node message names beside ``match`` (one of _NODE_MISSING), as written, or None:
    Vite's and vite-node's in the match, Jest's ``from 'x'`` and Node's ``imported from x`` after it on
    its line, tsc's file at its line's start, else the first line of a ``Require stack:`` that follows."""
    if match.group(2) is not None:
        return match.group(3)
    if match.group(4) is not None:
        return match.group(5).rstrip(".") if match.group(5) else None
    start, end = text.rfind("\n", 0, match.start()) + 1, text.find("\n", match.end())
    end = len(text) if end < 0 else end
    after = _IMPORTED_FROM.match(text, match.end(), end)
    if after:
        return after.group(1)
    before = _TS_AT.search(text[max(start, match.start() - 2 * MAX_TOKEN):match.start()])
    if before:
        return before.group(1).strip()
    rest = text[end + 1:end + 1 + 2 * MAX_TOKEN].split("\n")
    for index, line in enumerate(rest[:3]):
        if line.strip() == "Require stack:":
            following = rest[index + 1].strip() if index + 1 < len(rest) else ""
            return following[2:].strip() if following.startswith("- ") else following or None
    return None


def _node_missing(text, plan, project, gone, removed):
    """What Node's messages in ``text`` name that the selection removed: ``[(key, entry)]``, an entry
    ``{"module": the specifier, "file"?: the removed file it resolves to, "capabilities"}``.

    A path (relative, or absolute: an absolute path is cut to the longest of its ends that is a path
    of the plan's inventory or of what was removed, else to the longest that lies in a directory of
    one) is resolved as es_modules.resolve resolves it,
    against the importer the message names. A bare specifier (``pkg``, ``@scope/pkg``, ``pkg/sub``)
    names a package of the workspace: of the directories above removed files, the one whose
    package.json states that name, read (dependencies._name) in the original repository (the plan's
    ``root``, else the tree the project was read in). Only where neither can be read is the name
    taken from the directory by convention: its last part is the package's name (with a scope, its
    last two parts or its last part alone). The capabilities are the removed owners of the file a
    sub-path resolves to, else of the package's removed files where the selection keeps no file of
    the package (of one it keeps a part of, only a removed file the specifier resolves to is named:
    which removed file its entry was cannot be told). What names nothing removed (a package that
    is not installed, a file that is kept) is not there."""
    from . import es_modules
    text = _ANSI.sub("", text)
    known = {*gone, *(name for name in plan.get("inventory") or () if isinstance(name, str))}
    files = set(gone)
    kept = known - files
    directories = {str(parent) for path in known for parent in PurePosixPath(path).parents if str(parent) != "."}

    def owned(paths):
        return sorted({name for path in paths for name in gone[path]} & removed)

    def cut(path):
        """The path of the tree that ``path`` (as a message writes it) is, or the path itself."""
        path = path[len("file://"):] if path.startswith("file://") else path
        if path.startswith("/"):
            parts = path.strip("/").split("/")
            tails = ["/".join(parts[start:]) for start in range(len(parts))]
            # A path of the plan, else a file of a directory of the plan (a test file the plan does not count).
            return (next((tail for tail in tails if tail in known or es_modules.resolve("./" + tail, "", files)), None)
                    or next((tail for tail in tails if "/" in tail and tail.rpartition("/")[0] in directories), None))
        path = posixpath.normpath(path)
        if path in known:
            return path
        ending = [name for name in known if name.endswith("/" + path)]  # written from a directory below the top
        return ending[0] if len(ending) == 1 else path

    packages, top = None, next((Path(place) for place in (plan.get("root"), getattr(project, "root", None))
                                if isinstance(place, (str, Path)) and Path(place).is_dir()), None)

    def package(name):
        """The directories of removed source whose package is ``name`` (the shallowest, by convention)."""
        nonlocal packages
        if packages is None:
            from .dependencies import _name
            above = sorted({str(parent) for path in files for parent in PurePosixPath(path).parents if str(parent) != "."})
            packages = {}
            for directory in above[:MAX_PACKAGES]:
                parts = directory.split("/")
                stated = [_name(top / directory / "package.json")] if top is not None else [parts[-1], "/".join(parts[-2:])]
                for each in dict.fromkeys(item for item in stated if item):
                    packages.setdefault(each, []).append(directory)
        if top is not None:
            return packages.get(name, [])
        found = packages.get(name) or packages.get(name.rpartition("/")[2]) or []
        shallow = min((directory.count("/") for directory in found), default=0)
        return [directory for directory in found if directory.count("/") == shallow]

    hits = []
    for match in _NODE_MISSING.finditer(text):
        specifier = next(group for group in match.group(1, 2, 4) if group is not None)
        if ":" in specifier.split("/")[0] and not specifier.startswith("/"):
            continue  # node:fs, a URL: nothing of the project
        importer = _importer(text, match)
        target, paths = None, []
        if specifier.startswith("/"):
            tail = cut(specifier)
            target = tail and es_modules.resolve("./" + tail, "", files)
        elif es_modules.is_relative(specifier):
            place = importer and cut(importer)
            target = place and es_modules.resolve(specifier, place, files)
        else:
            parts = specifier.split("/")
            size = 2 if specifier.startswith("@") else 1
            for directory in package("/".join(parts[:size])):
                sub = "/".join(parts[size:])
                target = target or es_modules.resolve("./" + sub if sub else "./", directory + "/package.json", files)
                if not any(path.startswith(directory + "/") for path in kept):  # a package the selection keeps a part of
                    paths += [path for path in files if path.startswith(directory + "/")]
        if target:
            hits.append((("file", target), {"module": specifier, "file": target, "capabilities": owned([target])}))
        elif paths:
            hits.append((("package", specifier), {"module": specifier, "capabilities": owned(paths)}))
    return hits


def missing(output, project, found, plan):
    """What a failing check's ``output`` names that the tree no longer has: ``{"module"}`` (with
    ``name`` for an import that asks a module for one, and ``file`` for a Node module whose removed
    file is known), or ``{"file"}``, the first it names, with ``capabilities``, the removed
    capabilities that have what it names (of every such module and file the output names, not of
    the first alone), and ``more``, how many others it names; None where the output names nothing
    the scope removed (a registration that a removed module made at import leaves no such name).

    Read, in this order, from Python's own messages for a module that is not there (``cannot
    import name``, ``No module named``), from Node's and its test runners' (_node_missing: Node's
    ``Cannot find module 'X'`` with its ``Require stack:`` and, of ES modules, ``Cannot find
    module|package 'X' imported from ...``; Jest's ``Cannot find module 'X' from 'importer'``;
    Vite's and vitest's ``Failed to resolve import "X" from "importer"`` and ``Failed to load url
    X``; TypeScript's ``error TS2307: Cannot find module 'X'`` after the importing file), where a
    specifier counts when it resolves to a removed file or names a package of removed source, and
    from the paths the output writes: a path (a word with a directory in it) counts when it is a
    removed file, or the end of exactly one, or, where it is neither, ends with exactly one that
    lies in a directory (an absolute path of the tree). A file the tree leaves out because it goes with
    capabilities kept whole as the original's (the lists' ``kept``) is named the same way, with
    ``kept_with``, those capabilities, and none under ``capabilities``: they are kept already, and
    what a candidate lacks is the file. It names what the report shows; it decides nothing."""
    removed = set(_names((plan.get("selection") or {}).get("removed")))
    owners = _owners(plan)

    def of_module(module):
        while module:
            if project.status(module) == "removed":
                file = project.owner(module)
                below = [name for name in project.directories.get(module, ()) if name in project.removed]
                own = set(owners.get(file, ())) if file else set().union(*(owners.get(name, ()) for name in below))
                return sorted(own & removed)
            module = module.rpartition(".")[0]
        return None

    hits = {}  # what is named -> the entry, in the order the kinds are read
    for match in _NO_NAME.finditer(output):
        capabilities = of_module(match.group(2) + "." + match.group(1))
        if capabilities is None and project.resolve(match.group(2), match.group(1))[0] == "removed":
            capabilities = of_module(project.resolve(match.group(2), match.group(1))[1] or "")
        if capabilities is not None:
            hits.setdefault(("name", match.group(2), match.group(1)),
                            {"module": match.group(2), "name": match.group(1), "capabilities": capabilities})
    for match in _NO_MODULE.finditer(output):
        capabilities = of_module(match.group(1))
        if capabilities is not None:
            hits.setdefault(("module", match.group(1)), {"module": match.group(1), "capabilities": capabilities})
    beside_kept = found.get("kept") or {}
    gone = {**found["source"], **found["resources"], **beside_kept}
    if "Cannot find " in output or "Failed to " in output:
        for key, entry in _node_missing(output, plan, project, gone, removed):
            hits.setdefault(key, entry)
    ends = {}
    for path in gone:
        ends.setdefault(PurePosixPath(path).name, []).append(path)
    for token in dict.fromkeys(_NOT_PATH.split(output)):  # each word once, in the order they stand
        token = token.strip("./-")
        # A path has a directory in it: a bare file name in a log line may be any file of that name.
        if "/" not in token or len(token) > MAX_TOKEN or token.rpartition("/")[2] not in ends:
            continue
        named = [path for path in ends[token.rpartition("/")[2]] if path == token or path.endswith("/" + token)]
        if not named:
            # The other way round: a longer path that ends with the file's whole path, as an interpreter writes
            # one for a file that is not there (the tree's own directory before it). Only for a file in a
            # directory: a file at the top is the end of any path that ends with its name.
            named = [path for path in ends[token.rpartition("/")[2]] if "/" in path and token.endswith("/" + path)]
        if len(named) == 1:
            hits.setdefault(("file", named[0]), {
                "file": named[0], "capabilities": sorted(set(gone[named[0]]) & removed),
                # A file beside capabilities kept whole: they are kept already, and what is missing is the file.
                **({"kept_with": list(beside_kept[named[0]])} if named[0] in beside_kept else {})})
    if not hits:
        return None
    first = next(iter(hits.values()))
    return {**first, "capabilities": sorted({name for item in hits.values() for name in item["capabilities"]}),
            **({"more": len(hits) - 1} if len(hits) > 1 else {})}


def explains(entry, row):
    """Whether a check's failure on a candidate (``row``: its item of a comparison's ``checks``) is
    the one the scope baseline tree already shows (``entry``: what the job's record keeps of the
    check: ``cases``, ``exit_code``).

    Only a failure by a verdict of the candidate's run (_verdict): a run that timed out, could not
    start or did not carry the verifier's cases is the candidate's own matter. Where the tree's
    run lost cases, every case the candidate loses must be one of them, and it must lose one: a
    case beyond those is the candidate's own, and the check then stays its author's to repair.
    Where the tree's run reported no lost case (a check judged by its exit status or its output),
    the candidate's run must have ended as the tree's did (the same exit status) and must have
    lost no case either. A run that failed tells no more apart: what it printed holds paths and
    cannot be compared. A run that ended with exit status 0 failed by what it printed (the tree's
    listing lacks what the removed capability registered), and that can be decided exactly: the
    candidate must have printed what the tree printed (``output_sha256``: the two digests the
    record keeps of such a run). Any other output is the candidate's own, and an entry without
    the digests (an earlier version's record, a tree that printed two things in two runs) excuses
    no such run."""
    if not _verdict(row):
        return False
    lost = lost_cases(row)
    if entry.get("cases"):
        return bool(lost) and set(lost) <= set(entry["cases"])
    current = row.get("current") or {}
    if lost or current.get("exit_code") != entry.get("exit_code"):
        return False
    if entry.get("exit_code") == 0:
        printed = entry.get("output_sha256")
        return isinstance(printed, list) and len(printed) == 2 and _digests(current) == printed
    return True


def designed(tree, tests, shown, beside=(), passed=None, unbuilt=None):
    """Run designed files in the scope baseline ``tree`` as a candidate's checks are run, each
    compared with what its trial showed on the original: ``{path: {"cases": the cases lost there or
    None, "output": the end of what the check printed}}`` for the files that regressed. ``passed``
    (a set the caller gives) gets the paths of the files that passed there. A file in neither was
    not tried, or gave no verdict.

    ``tree`` is any prepared worktree of the job: the control run of the files that failed in the
    scope baseline tree is this function on the job's unchanged original (execution._scope_trial).

    ``tests`` are files a design accepted (each with ``path``, ``content`` and its ``check``),
    ``shown`` names for each check the sealed original baseline of the trial that ran it, and
    ``beside`` are the design's other accepted files, which are in the tree while these run (a
    file may import from another of its leaf, as it did in its trial). The
    files are written into the tree for the run and taken out again; a path the tree holds
    already is left alone and its file is not tried. A check that gave no verdict there (it ran
    out of time, could not start, its report could not be read: _verdict) is not refused for that.
    ``unbuilt`` (a dict the caller gives) gets, by path, the run of each file of a compiled language
    whose build gave no program there: no verdict by this function's rule, and the caller's to
    judge (whether the tree builds at all is not known here)."""
    from . import verification as legacy
    from .repair_policy import unstable_checks
    tree, written, made = Path(tree), [], []
    groups = {}
    for test in tests:
        target = tree / test["path"]
        if target.exists() or target.is_symlink() or any(parent.is_symlink() for parent in target.parents
                                                         if parent != tree and tree in parent.parents):
            continue
        groups.setdefault(shown[test["check"]["name"]], []).append(test)
    found = {}
    present = [test for test in beside if not (tree / test["path"]).exists() and not (tree / test["path"]).is_symlink()]
    try:
        for test in [*present, *(test for group in groups.values() for test in group)]:
            target = tree / test["path"]
            if target.exists():
                continue  # listed twice
            for parent in reversed(target.parents):
                if tree in parent.parents and not parent.exists():
                    parent.mkdir()
                    made.append(parent)
            target.write_text(test["content"], encoding="utf-8")
            written.append(target)
        for path, group in groups.items():
            baseline = legacy._load_baseline(Path(path))
            names = {test["check"]["name"]: test["path"] for test in group}
            checks = [check for check in baseline["checks"] if check["name"] in names]
            results = [result for result in baseline["results"] if isinstance(result, dict) and result.get("name") in names]
            previous = {result["name"]: result for result in results}
            unstable, flaky = unstable_checks(results, baseline["issues"])
            rows = legacy._run_checks_of(  # a tree that is neither the original nor a candidate: a side of its own
                "scope", tree, legacy.as_candidate([legacy.with_case_report(check) for check in checks], results),
                {name: baseline["verification_inputs"][name] for name in names if name in baseline["verification_inputs"]},
                set(), timeouts=legacy.candidate_timeouts(checks, results))
            for check, current in zip(checks, rows):
                before = previous.get(check["name"])
                if before is None or before.get("status") != "passed" or before.get("exit_code") != 0:
                    continue
                status, reason = legacy.compare_result(check, before, current, unstable, flaky)
                if _verdict({"status": status, "reason": reason, "current": current}):
                    found[names[check["name"]]] = {
                        "cases": lost_cases({"baseline": legacy.judged_baseline(check, before, unstable)[0], "current": current}),
                        "output": _said(current)}
                elif unbuilt is not None and legacy.build_outcome(current) == "failed":
                    unbuilt[names[check["name"]]] = current
                elif status == "passed" and passed is not None:
                    passed.add(names[check["name"]])
    finally:
        for target in written:
            target.unlink(missing_ok=True)
        for parent in reversed(made):
            try:
                parent.rmdir()
            except OSError:
                pass  # a run left something there: the tree's own files are as they were all the same
    return found


# ---- the job's record --------------------------------------------------------------------------------------------

def load(job_dir):
    """The job's record of its scope baseline (RECORD), or None: the job made none, or the file
    cannot be read, or what it holds is no such record (_shaped). A file that holds something
    else, or is nested too deep to be read, is taken for no record rather than failing the step
    that reads it: a freeze then makes its record anew, a comparison is given nothing, and a
    delivery says nothing of one."""
    import json
    try:
        record = json.loads((Path(job_dir) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return record if _shaped(record) else None


def _shaped(record):
    """Whether ``record`` has the parts of a record as every reader takes them for granted (the
    freeze, ``failures``, ``summary``): ``checks`` a mapping of mappings, each with a ``missing``
    that is none or a mapping whose ``capabilities`` are a list; ``violations`` a list of
    mappings, ``blocking``, ``unread`` and ``tree`` mappings, where they are there at all."""
    if not isinstance(record, dict) or not isinstance(record.get("checks"), dict):
        return False
    for item in record["checks"].values():
        lacking = item.get("missing") if isinstance(item, dict) else 0
        if not (lacking is None or isinstance(lacking, dict) and isinstance(lacking.get("capabilities", []), list)):
            return False
    violations = record.get("violations", [])
    return (isinstance(violations, list) and all(isinstance(item, dict) for item in violations)
            and isinstance(record.get("blocking", {}), dict) and isinstance(record.get("tree", {}), dict)
            and isinstance(record.get("unread", {}), dict))


def failures(job_dir):
    """{check name: {"cases": the cases it loses in the scope baseline tree or None, "exit_code"}}, as
    the job's record keeps them, with ``output_sha256`` where the record keeps what the check
    printed there (a run that lost no case and ended with exit status 0: explains); {} for a job
    without such a record or without a failure. What a comparison of a candidate is given
    (verify_capability_scope's ``_scope_failures``).

    Only the checks the record attributes to the scope (``attributed``). A run whose tree held a
    kept file that still imports removed code where it is imported, or a kept file the stripper
    could not read, attributes none: every check that imports such a file loses everything in the
    tree, whatever it needs of the removed capability, so the tree says nothing check by check, and
    nothing is taken from a candidate's author on its word."""
    record = load(job_dir)
    if record is None:
        return {}
    return {name: {"cases": list(item["cases"]) if isinstance(item.get("cases"), list) else None,
                   "exit_code": item.get("exit_code"),
                   **({"output_sha256": item["output_sha256"]} if "output_sha256" in item else {})}
            for name, item in record["checks"].items() if isinstance(item, dict) and item.get("attributed") is True}


def summary(record, aliases):
    """The record with its places, for a reader of the record itself: counts, check aliases
    (``aliases``: name -> check-N), capability ids and the paths, lines, names and modules of
    production code. Never a check's name, its cases' names or what it printed. None without a
    record.

    No result of a tool is given this: the capture's and the delivery's get ``counts`` (a result
    is journaled, the controller's context is made of the journal, and that agent's words can
    reach the public result). Its one reader is the run page's server, which reads the record
    and reduces this to counts and capability ids before a page gets it
    (run_dashboard._scope_baseline_shown)."""
    if not isinstance(record, dict):
        return None
    checks = []
    for name, item in sorted(record.get("checks", {}).items(), key=lambda pair: _order(aliases.get(pair[0]))):
        lacking = item.get("missing") or {}
        checks.append({"check": aliases.get(name), "batch": item.get("batch"),
                       # False: found in a tree that held a file that cannot be imported there (``blocking``).
                       "attributed": item.get("attributed") is True,
                       "cases_lost": len(item["cases"]) if isinstance(item.get("cases"), list) else None,
                       **({key: lacking[key] for key in ("file", "module", "name", "more") if key in lacking}),
                       "capabilities": lacking.get("capabilities", [])})
    tree = record.get("tree") or {}
    blocking = record.get("blocking") or {}
    return {"status": record.get("status"), "checks": len(checks),
            "attributed": sum(1 for item in checks if item["attributed"]),
            # The kept files that still import removed code where they are imported, and how many kept files
            # could not be read: while there is one, no check is attributed.
            "blocking": sorted(blocking)[:MAX_NAMED], "unread": (record.get("tree") or {}).get("unread", 0),
            "cases_lost": sum(item["cases_lost"] or 0 for item in checks if item["attributed"]),
            "removed_capabilities": sorted({name for item in checks for name in item["capabilities"]}),
            "failing": checks[:MAX_NAMED], **({"failing_more": len(checks) - MAX_NAMED} if len(checks) > MAX_NAMED else {}),
            "violations": [{key: item.get(key) for key in ("path", "line", "name", "removed_module", "capabilities", "at_import")}
                           for item in (record.get("violations") or [])[:MAX_NAMED]],
            "tree": {key: tree.get(key) for key in ("removed_source", "removed_resources", "files_changed",
                                                    "statements_removed", "statements_shortened")}}


STATES = ("passed", "failed", "undecided", "unavailable", "not_prepared")  # how a record stands (its ``status``)
_TREE_COUNTS = ("removed_source", "removed_resources", "files_changed", "statements_removed", "statements_shortened")


def counts(record, removed=()):
    """The record as a public place may show it: how it stands, counts, and the ids of removed
    capabilities. None without a record.

    A delivery's result is given this. It is in the job's public record, which the review
    service's job route serves whole and a public review relays to every visitor: so no file,
    line, name or module of production code, no check (not by its alias either) and no case is
    in it. The job's own record has them, and the paths are the owner's.

    ``status`` (one of STATES, else None); ``checks`` (the retained checks that fail in the
    tree), ``attributed`` (those of them that fail for the scope) and ``cases_lost`` (the cases
    those lose); ``blocking`` (the kept files that still import removed code where they are
    imported) and ``unread`` (the kept files that could not be read): while there is one of
    either, no check is attributed; ``violations`` (the places in kept code that use a removed
    name) and ``violations_at_import`` (those of them that fail when their module is imported);
    ``removed_capabilities`` (the removed capabilities that have what the failing checks miss,
    sorted) and ``violation_capabilities`` (those the violations name, in the order the record
    names them, as the run page shows them of the record); ``tree`` (what the tree left out and
    changed, five numbers). Every list of the record is counted whole.

    ``removed``: the ids of the capabilities the job's plan removes. An id is shown only if it is
    one of them, so nothing else a record holds in an id's place (a path has the shape of one)
    is passed on. Every value is read by its name and type; anything else counts as none."""
    if not isinstance(record, dict):
        return None
    count = lambda value: type(value) is int and value >= 0
    of = lambda value, kind: value if isinstance(value, kind) else kind()
    held = {name for name in removed if isinstance(name, str)} if isinstance(removed, (list, tuple, set, frozenset)) else set()
    ids = lambda lists: [name for name in dict.fromkeys(name for names in lists for name in _names(names)) if name in held]
    checks = [item for item in of(record.get("checks"), dict).values() if isinstance(item, dict)]
    attributed = [item for item in checks if item.get("attributed") is True]
    violations = [item for item in of(record.get("violations"), list) if isinstance(item, dict)]
    tree = of(record.get("tree"), dict)
    return {"status": record["status"] if record.get("status") in STATES else None,
            "checks": len(checks), "attributed": len(attributed),
            "cases_lost": sum(len(item["cases"]) for item in attributed if isinstance(item.get("cases"), list)),
            "blocking": len(of(record.get("blocking"), dict)), "unread": tree["unread"] if count(tree.get("unread")) else 0,
            "violations": len(violations),
            "violations_at_import": sum(1 for item in violations if item.get("at_import") is True),
            "removed_capabilities": sorted(ids(of(item.get("missing"), dict).get("capabilities") for item in checks)),
            "violation_capabilities": ids(item.get("capabilities") for item in violations),
            # A record whose tree was never built has none of these numbers, and says none.
            "tree": {key: tree[key] for key in _TREE_COUNTS if count(tree.get(key))}}


def _order(alias):
    try:
        return int(str(alias).rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return 1 << 30
