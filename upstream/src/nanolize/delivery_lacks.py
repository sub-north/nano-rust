# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a delivery lacks against the original: a static record for the job's owner.

A candidate starts empty and holds what its authors wrote plus what the verifier keeps. An author
sees no test and is free to merge, split or leave out the original's internal structure, so code
that no check exercises can be left out with no signal at all, and no other record of a job says
which files, module paths, public names or hardware branches of the selected original a delivery
no longer has. ``compare`` reads the original at the plan's commit and the delivery at its own
commit out of one Git repository (a job's candidate worktree holds both), parses the Python files
of both with ``ast`` and returns the NARROW list:

- ``files_gone``: selected files (not carried, not ignored) with no file at the same path;
- ``module_paths_gone``: importable module paths of the original that the delivery no longer
  has (``import a.b.c`` of a user would fail), with where their public names are defined now when
  they were moved;
- ``public_names_gone``: public names that are defined nowhere in the delivery, that nothing the
  job kept uses and that the contract does not name;
- ``contract_names_gone``: the names among them that the contract does name, apart, since that
  is another and louder problem;
- ``hardware_decisions_changed``: functions that make fewer decisions on hardware or platform
  markers than the original's function of that name, each marked "look at it";
- ``other_files_gone``: files of the original that are no source of the job and no tests (a
  README, a licence, examples, data, configuration) with no file at the same path, and
  ``other_files_changed``, how many such files are there and differ. A candidate starts empty,
  so a file nobody is asked to write leaves a delivery with no signal: one delivered branch had
  no README and a pyproject.toml two lines shorter, and no record said so.

Narrow on purpose. On the five delivered runs this was tried on, 78 public names were defined
nowhere in the delivery, and 70 of them were helpers that only the original's own code used:
that is the restructuring a rewrite is for, and a list of it is noise. Such names are counted
(``not_listed``) and never listed. What is listed there is 13 rows, 9 of them real.

Nothing of either tree is imported or run, so the record covers code that cannot run on this
machine as well. It is a record for the owner: never a gate, never a gap, and no author reads
it. It is bounded: a time limit for the whole comparison (SECONDS) and a limit on what is read
(MAX_FILE_BYTES, MAX_BYTES); a comparison that passes one says "not computed" and why
(``not_computed``) instead of failing whoever asked.
"""
from __future__ import annotations

import ast
import os
import posixpath
import re
import subprocess
import time
from pathlib import Path

from . import graph_contract
from .repository import classify, run_git

LIMIT = 50  # rows of each list in a delivery's result (shown); the comparison itself keeps every row
# For one comparison, Git's commands included. The largest delivered run on record (125 selected files, a quarter of
# a million tokens) takes two seconds alone and under four on a busy machine.
SECONDS = 20.0
MAX_FILE_BYTES = graph_contract.MAX_SOURCE  # a larger Python file is not read (unread_files counts it)
MAX_BYTES = 64 * 1024 * 1024  # of Python text read from one commit at once
NAMES = 20  # public names one row of module_paths_gone names
USERS = 3  # files one row of public_names_gone names as the users of its name
LISTS = ("files_gone", "module_paths_gone", "public_names_gone", "contract_names_gone", "hardware_decisions_changed",
         "other_files_gone")
MARKED = "look_at_it"  # every row of hardware_decisions_changed: a count that fell, not a finding
MODULE_LEVEL = "<module>"  # the "function" of a row about the statements of a file outside its functions

NOTE = ("A static comparison of the original's selected files (without the carried ones) with the delivered commit: "
        "files with no file at the same path, module paths that no longer exist, public names that are defined "
        "nowhere in the delivery and that nothing the job kept uses, and functions that make fewer decisions on "
        "hardware or platform markers. Nothing was imported or run. It does not see a name that is kept and behaves "
        "differently, a name that is reached only dynamically, or what a file in another language than Python "
        "defines (such a file is compared by its path alone). Public names that are gone and that only the "
        "original's own kept code used are restructuring and are counted under not_listed, not listed. A record for "
        "the owner: no status, check or author depends on it.")
OTHER_NOTE = ("other_files_gone lists the files the original tracks that are neither source of this job (the plan's "
              "source inventory: what a capability owns, selected or not, and the source every selection keeps) nor "
              "tests nor carried, and that the delivered commit has no file for at the same path: documents such as a "
              "README, licence files, examples, data and configuration files. other_files_changed counts the files of "
              "that kind that are in the delivery and differ from the original's; it names none. Compared by path and "
              "content alone; a file that moved reads as gone.")
# The note of a record whose selection holds TypeScript or JavaScript files (a selection without them keeps NOTE).
NODE_NOTE = ("A static comparison of the original's selected files (without the carried ones) with the delivered commit: "
             "files with no file at the same path, module paths that no longer exist, public names that are defined "
             "nowhere in the delivery and that nothing the job kept uses, and functions that make fewer decisions on "
             "hardware or platform markers (Python files only). Nothing was imported or run. Python files are read "
             "with ast; TypeScript and JavaScript files by their exports, read by the ES-module reader without a parser "
             "(export * and re-exports of files of the project followed). Their module path is the file's path without "
             "its suffix, and a directory's index file is the directory: a .js file written for a .ts file, or a file "
             "that became a directory's index, keeps its module path (files_gone still lists the old path). A name the "
             "reader cannot see (a file it did not read to its end, an export of a form it does not know, what "
             "module.exports is given as a value) is not said to be gone, and compared.by_ecosystem counts such files. "
             "An export the contract fixes (its entry \"Export <name> of <path>\") is a row of contract_names_gone where "
             "the delivered file of that module path does not export the name (not_exported: another file that declares "
             "it does not stand for it) or no delivered file has that module path (module_path_gone). Such a row is "
             "undecided, and no finding, where the delivered file may export more than the reader saw: a CommonJS "
             "file that gives module.exports one value, indexes exports or hands it to a call "
             "(Object.assign(module.exports, ...), exports[\"name\"] = ..., Object.defineProperty(exports, ...), "
             "__exportStar), a file not read to its end, an export * of a package; compared.by_ecosystem.node counts "
             "them (contract_undecided). It does not see a name that is kept and behaves "
             "differently, a name that is reached only dynamically, or what a file of a language no reader knows "
             "defines (compared.not_compared: such a file is compared by its path alone). Public names that are gone and "
             "that only the original's own kept code used are restructuring and are counted under not_listed, not "
             "listed. A record for the owner: no status, check or author depends on it.")
NODE_SHARE = 0.5  # of the time left after Python's part, what the TypeScript and JavaScript part may take
HARDWARE_NOTE = ("Each row is marked look_at_it and is no finding. Decisions are counted function by function: the "
                 "tests and comparisons on device strings, the framework's device API and platform names, and the guarded "
                 "imports of vendor SDKs. A branch that was moved into another function, or merged with another "
                 "test, counts as fewer here. On the five delivered runs this record was tried on, all three "
                 "functions it flagged had kept their branch in another shape.")
REASONS = {
    "time_limit": "the comparison did not end within its time limit",
    "too_large": "the Python files of one commit are more than the comparison reads at once",
    "unreadable": "Git could not list or read the original's commit or the delivered one in the job's repository",
    "no_plan": "the plan names no commit of the original or no selected files",
    "failed": "the comparison itself failed",
}

# What marks code as written for one kind of hardware or one platform. Device strings as torch and the vendors'
# runtimes spell them; the torch device API; the vendors' SDKs by the module a file imports; the platform tests.
_DEVICE = re.compile(r"(cuda|mps|xpu|npu|ascend|rocm|hip|vulkan|opencl|tpu|ipu|xla|mlu|gpu)(:\d+)?\Z", re.I)
_TORCH = re.compile(r"(torch\.cuda\b|torch\.backends\.(mps|cudnn|cuda)\b|torch\.(xpu|npu|mps)\b|\.is_cuda\Z|\.cuda\Z"
                    r"|cuda\.is_available\Z|mps\.is_available\Z|torch\.device\Z)")
_PLATFORM = ("sys.platform", "platform.system", "platform.machine", "platform.platform", "os.name", "os.uname")
_SDKS = ("torch_npu", "mindspore", "acl", "pycuda", "cupy", "tensorrt", "torch_directml", "intel_extension_for_pytorch",
         "openvino", "pynvml", "numba.cuda", "tilelang", "triton", "jax", "onnxruntime", "nvidia")
_WORD = re.compile(r"[A-Za-z_]\w*")


class _Stop(Exception):
    """The comparison ends without an answer, for ``reason`` (a key of REASONS)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def not_computed(reason):
    """The record of a comparison that gave no answer: ``status`` not_computed, the ``reason``'s code
    (REASONS) and a ``note`` that says it in words. No list: nothing was established, and a reader
    must not take the absence of rows for "nothing is gone"."""
    return {"status": "not_computed", "reason": reason,
            "note": "Not computed: " + REASONS.get(reason, REASONS["failed"]) + ". Nothing is said here of what the "
                    "delivery lacks against the original."}


def shown(record, limit=LIMIT):
    """``record`` (compare's) as a delivery's result holds it: each list cut to its first ``limit``
    rows, with ``limit`` and how many rows each list lost to it (``omitted``). ``counts`` stays the
    number of rows the comparison found. A record that was not computed is shown as it is.

    A result is public, and no public record names a test of the original or a file the owner
    left out of the selection. So a row of public_names_gone keeps who uses its name (``used_by``)
    and loses which files do (``users``): those are the files outside the selection, tests among
    them. What a result's rows name is what the plan's public view names already: selected source
    files, the delivery's own files, and names of the selected code."""
    if record.get("status") != "computed":
        return dict(record)
    # A record made before a list was added (other_files_gone) has no rows of it.
    whole = {key: record.get(key) or [] for key in LISTS}
    lists = {key: rows[:limit] for key, rows in whole.items()}
    lists["public_names_gone"] = [{key: value for key, value in row.items() if key != "users"}
                                  for row in lists["public_names_gone"]]
    return {**record, **lists, "limit": limit, "omitted": {key: max(0, len(whole[key]) - limit) for key in LISTS}}


def said(counts, changed=0, compared=None):
    """One sentence that says ``counts`` (a computed record's) and how many other files differ
    (``changed``: its ``other_files_changed``): what a job's event tells its owner. With
    ``compared`` (the record's), it also says what was compared by path alone (_not_compared)."""
    def some(key, one, many):
        return str(counts.get(key, 0)) + " " + (one if counts.get(key, 0) == 1 else many)
    return ("Against the original the delivery lacks " + some("files_gone", "selected file", "selected files")
            + " at the same path, " + some("module_paths_gone", "module path", "module paths") + ", "
            + some("public_names_gone", "public name", "public names") + " that nothing kept uses and "
            + some("contract_names_gone", "name", "names") + " of the contract; "
            + some("hardware_decisions_changed", "function makes", "functions make")
            + " fewer decisions on hardware or platform markers (to be looked at, not a finding). Of the original's "
              "other files (documents, licences, examples, data, configuration) "
            + some("other_files_gone", "is", "are") + " not in the delivery and " + str(changed)
            + (" differs" if changed == 1 else " differ") + "." + _not_compared(compared)
            + " A static record for the owner: no status changes for it.")


def _not_compared(compared):
    """The words of said on what was not compared name by name: "" for a record without
    ``by_ecosystem`` (a selection without TypeScript or JavaScript files, which says what it said
    before)."""
    parts = (compared or {}).get("by_ecosystem") if isinstance(compared, dict) else None
    if not isinstance(parts, dict):
        return ""
    python, node, other = parts.get("python") or {}, parts.get("node") or {}, (compared.get("not_compared") or {})

    def some(count, one, many):
        return str(count) + " " + (one if count == 1 else many)
    if node.get("status") == "not_computed":
        words = (" Public names were compared in " + some(python.get("files", 0), "Python file", "Python files")
                 + "; those of the TypeScript and JavaScript files were not computed: "
                 + ("its files of one commit are more than the comparison reads at once" if node.get("reason") == "too_large"
                    else REASONS.get(node.get("reason"), REASONS["failed"])) + ".")
    else:
        words = (" Public names were compared in " + some(python.get("files", 0), "Python file", "Python files") + " and "
                 + some(node.get("files", 0), "TypeScript or JavaScript file", "TypeScript or JavaScript files") + ".")
    if node.get("incomplete_files") or node.get("delivered_incomplete_files"):
        words += (" The reader did not read " + some(node.get("incomplete_files", 0), "of the original's files", "of the "
                  "original's files") + " and " + some(node.get("delivered_incomplete_files", 0), "delivered file",
                  "delivered files") + " to the end: a name there may be gone or there without its being said.")
    if node.get("contract_undecided"):
        words += (" Of the names of the contract counted above, " + str(node["contract_undecided"]) + (" is" if node[
                  "contract_undecided"] == 1 else " are") + " undecided and may be there: the delivered file exports in a "
                  "form the reader gives no names of.")
    if other.get("files"):
        words += (" " + some(other["files"], "selected file of another language was", "selected files of other languages "
                  "were") + " compared by path alone (" + ", ".join(other.get("listed") or []) + (", ..." if other["files"]
                  > len(other.get("listed") or []) else "") + ").")
    return words


def compare(plan, repository, delivered, ignore=(), seconds=SECONDS):
    """What the commit ``delivered`` lacks against the original of ``plan``, both read out of the Git
    repository ``repository`` (a job's candidate worktree: it holds the plan's commit and the
    delivered one). Returns the record (``status`` computed): the lists (LISTS), each whole
    and in path order; ``counts`` (their lengths); ``files_gone_tokens`` (what the gone files
    measured in the plan); ``other_files_changed`` (how many of the original's other files are
    in the delivery and differ, _other_files); ``not_listed`` (how many public names are gone and
    are not listed, by why); ``compared`` (how much was read, and what could not be); ``note``,
    ``hardware_note`` and ``other_note``.
    Or ``not_computed`` with the reason, after ``seconds`` at most: a commit Git cannot read, a tree
    over the limits and a comparison out of time are answers, never errors, and a file that does
    not parse is counted and left out.

    Compared are the plan's retained files without the files the manifest carries (they are in the
    delivery as the original's) and without ``ignore``: paths the caller knows are not in this
    edition for a reason another record gives (a capability dropped or deselected since the plan).

    A public name is a module-level function, class or constant without a leading underscore, or
    a public method of a public class, in a module no part of whose path starts with one
    underscore. It is "defined nowhere" when no delivered source file (test files apart) defines
    that name at its top level, its own module does not bind it by an import either, and, for a
    method, no delivered class of its class's name has the member itself or through a delivered
    base. Who uses such a name decides where it goes:

    - the contract names it (the exact dotted name, or the name under another module of the
      project, as a package exports it; for a TypeScript or JavaScript file, the export of that
      file: _Node.contract): ``contract_names_gone``, with the contract's names;
    - a file of a kept check names it (the files and inline programs the retained checks name,
      with their conftest.py): counted, not listed. A check that really used it would fail, loudly;
    - other kept source of the original uses it, outside its own definition: counted, not listed;
    - only files outside the selection use it (``used_by`` outside_selection; carried_files where
      a carried file is among them, which then uses a name the delivery no longer has), or
      nothing does (nothing): ``public_names_gone``.

    A use is an identifier of that name: a name, an attribute, a part of an import. So a common
    method name is "used" by any attribute spelled like it, and such a row is not listed: the
    list errs towards silence, and what it lists is worth a look."""
    deadline = time.monotonic() + seconds
    try:
        return _compared(plan, Path(repository), delivered, {name for name in ignore if isinstance(name, str)}, deadline)
    except _Stop as stop:
        return not_computed(stop.reason)


def _check(deadline):
    if time.monotonic() > deadline:
        raise _Stop("time_limit")


def _git(repository, deadline, *arguments, data=None):
    """Git's answer to a command that only reads ``repository``, within what is left of the time."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _Stop("time_limit")
    try:
        result = run_git(repository, *arguments, timeout=remaining, input=b"" if data is None else data)
    except subprocess.TimeoutExpired:
        raise _Stop("time_limit") from None
    except (OSError, subprocess.SubprocessError):
        raise _Stop("unreadable") from None
    if result.returncode:
        raise _Stop("unreadable")
    return result.stdout


def _listed(repository, commit, deadline):
    """{path: (object id, bytes)} for the files of ``commit``. A link is listed with no size: it is
    a file at its path, and its text is a path and nothing to parse. A submodule is no file."""
    found = {}
    for entry in _git(repository, deadline, "ls-tree", "-r", "-l", "-z", commit).split(b"\0"):
        meta, tab, path = entry.partition(b"\t")
        parts = meta.split()
        if tab and len(parts) == 4 and parts[1] == b"blob":
            found[os.fsdecode(path)] = (parts[2], None if parts[0] == b"120000" else int(parts[3]))
    return found


def _texts(repository, listed, paths, deadline):
    """{path: text} for the files ``paths`` of a commit (``listed``: _listed of it), read by one Git
    command. A link and a file over MAX_FILE_BYTES are left out; more than MAX_BYTES together are
    not read at all (the comparison then gives no answer)."""
    wanted = [path for path in paths if listed[path][1] is not None and listed[path][1] <= MAX_FILE_BYTES]
    if sum(listed[path][1] for path in wanted) > MAX_BYTES:
        raise _Stop("too_large")
    if not wanted:
        return {}
    data = _git(repository, deadline, "cat-file", "--batch", data=b"".join(listed[path][0] + b"\n" for path in wanted))
    found, offset = {}, 0
    try:
        for path in wanted:
            header = data.index(b"\n", offset)
            size = int(data[offset:header].split()[2])
            found[path] = data[header + 1:header + 1 + size].decode("utf-8", "replace")
            offset = header + 2 + size
    except (ValueError, IndexError):  # an object Git does not hold answers "missing", with no size
        raise _Stop("unreadable") from None
    return found


def _parsed(text):
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _top_level(body):
    """The statements of a module with those under its if, try and with blocks: what binds a name at
    its top level (a function defined for one platform under an if is a function of the module)."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for part in ("body", "orelse", "finalbody"):
                yield from _top_level(getattr(node, part, None) or [])
            for handler in getattr(node, "handlers", None) or []:
                yield from _top_level(handler.body)


def _dotted(node):
    """``a.b.c`` for an attribute chain on a name, ``.b.c`` for one on anything else, None for no chain."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return "." + ".".join(reversed(parts)) if parts else None


class _Module:
    """What one Python file defines, read without running it: its top-level ``names`` by kind
    (function, class, constant), the names it binds by an import (``bound``), its ``classes`` with
    their members and the last part of each base, its ``functions`` (top-level functions and the
    methods of top-level classes, by qualified name, with their nodes) and the lines of every
    definition (``spans``). A file that does not parse (``tree`` None) defines nothing here."""

    def __init__(self, path, text):
        self.path, self.tree = path, _parsed(text)
        self.names, self.bound, self.classes, self.functions, self.spans = {}, set(), {}, {}, {}
        for node in _top_level(self.tree.body) if self.tree is not None else ():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.names[node.name] = "function"
                self.functions[node.name] = node
                self.spans[node.name] = (node.lineno, node.end_lineno)
            elif isinstance(node, ast.ClassDef):
                self._class(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    for name in [target] if isinstance(target, ast.Name) else getattr(target, "elts", []):
                        if isinstance(name, ast.Name):
                            self.names.setdefault(name.id, "constant")
                            self.spans.setdefault(name.id, (node.lineno, node.end_lineno))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)

    def _class(self, node):
        self.names[node.name] = "class"
        self.spans[node.name] = (node.lineno, node.end_lineno)
        members = {}
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                members[item.name] = "method"
                self.functions[node.name + "." + item.name] = item
                self.spans[node.name + "." + item.name] = (item.lineno, item.end_lineno)
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                    if isinstance(target, ast.Name):
                        members.setdefault(target.id, "attribute")
        self.classes[node.name] = {"members": members,
                                   "bases": [(_dotted(base) or "").split(".")[-1] for base in node.bases]}


def _has_member(classes, name, member, seen=None):
    """Whether a delivered class called ``name`` (in any file) has ``member``, itself or through a
    base that the delivery defines. ``classes``: {class name: [what each file that defines it holds]}."""
    seen = set() if seen is None else seen
    if name in seen:
        return False
    seen.add(name)
    return any(member in found["members"] or any(_has_member(classes, base, member, seen) for base in found["bases"])
               for found in classes.get(name, ()))


def _private(path):
    """Whether a part of the Python file ``path`` starts with one underscore: a module that says of
    itself that it is no public place (``pkg/_parser.py``; ``__init__.py`` and ``__main__.py`` are public)."""
    return any(part.startswith("_") and not part.startswith("__") for part in path[:-3].split("/"))


def _vendor(node):
    """Whether the statement ``node`` imports a vendor SDK (_SDKS)."""
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        names = [node.module or ""]
    else:
        return False
    return any(name == sdk or name.startswith(sdk + ".") for name in names for sdk in _SDKS)


def _markers(node):
    """The kinds of hardware or platform marker under ``node``: device_string, torch_device_api,
    platform_test, vendor_sdk_import."""
    found = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Constant):
            if isinstance(item.value, str) and _DEVICE.match(item.value.strip()):
                found.add("device_string")
        elif isinstance(item, ast.Attribute):
            name = _dotted(item)
            if name and any(name == test or name.endswith("." + test) for test in _PLATFORM):
                found.add("platform_test")
            elif name and _TORCH.search(name):
                found.add("torch_device_api")
        elif _vendor(item):
            found.add("vendor_sdk_import")
    return found


def _decisions(node):
    """How many decisions under ``node`` are made on a hardware or platform marker: the tests of if,
    while, assert and a conditional expression, the filters of a comprehension and the subject of
    a match that hold one; every comparison with one that stands outside such a test
    (``non_blocking=device.type == "cuda"`` decides as an if does); and every try with a handler
    whose own statements import a vendor SDK (the code decides by whether the SDK is there)."""
    count, inside = 0, set()
    for item in ast.walk(node):
        tests = []
        if isinstance(item, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            tests.append(item.test)
        elif isinstance(item, ast.comprehension):
            tests.extend(item.ifs)
        elif isinstance(item, ast.Match):
            tests.append(item.subject)
        elif isinstance(item, ast.Try) and item.handlers and any(_vendor(statement) for statement in item.body):
            count += 1
        for test in tests:
            if _markers(test):
                count += 1
                inside.update(id(part) for part in ast.walk(test))
    for item in ast.walk(node):
        if isinstance(item, ast.Compare) and id(item) not in inside and _markers(item):
            count += 1
            inside.update(id(part) for part in ast.walk(item))
    return count


def _occurrences(tree, wanted):
    """{identifier: its lines} for the identifiers of ``wanted`` that a parsed file uses: names,
    attribute names and the parts of what an import names. A definition's own ``def`` or ``class``
    line is no use; the target of an assignment is one, on the line of the assignment."""
    found = {}
    for item in ast.walk(tree):
        if isinstance(item, ast.Name):
            words = (item.id,)
        elif isinstance(item, ast.Attribute):
            words = (item.attr,)
        elif isinstance(item, (ast.Import, ast.ImportFrom)):
            words = [part for alias in item.names for part in alias.name.split(".")]
        else:
            continue
        for word in words:
            if word in wanted:
                found.setdefault(word, []).append(item.lineno)
    return found


def _users(texts, wanted, deadline):
    """{identifier: the files that use it} for the identifiers of ``wanted`` in the Python ``texts``
    ({path, or any key that sorts: text}). Only a text that spells one of them is parsed."""
    found = {}
    for key in sorted(texts):
        if wanted.isdisjoint(_WORD.findall(texts[key])):
            continue
        _check(deadline)
        tree = _parsed(texts[key])
        for word in _occurrences(tree, wanted) if tree is not None else ():
            found.setdefault(word, []).append(key)
    return found


def _check_files(plan, before):
    """What the retained checks of ``plan`` run, as far as their own words say it: the Python files
    of the original (``before``: its paths) that a check names among its inputs, test nodes or
    arguments (a file, or a directory of tests: every Python file under it), the conftest.py files
    beside and above them, and the programs a check gives inline (after ``-c``)."""
    python = [name for name in before if name.endswith(".py")]
    files, programs = set(), []
    for check in (plan.get("checks") or {}).get("retained") or []:
        if not isinstance(check, dict):
            continue
        argv = [value for value in check.get("argv") or [] if isinstance(value, str)]
        for value in [*(check.get("inputs") or []), *(check.get("test_nodes") or []), *argv]:
            path = value.split("::")[0].rstrip("/") if isinstance(value, str) else ""
            if path.endswith(".py") and path in before:
                files.add(path)
            elif path and not path.startswith(("-", "/")) and classify(path + "/x.py") == "test":
                files.update(name for name in python if name.startswith(path + "/"))
        programs.extend(argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "-c")
    for path in sorted(files):
        directory = posixpath.dirname(path)
        while True:
            if posixpath.join(directory, "conftest.py") in before:
                files.add(posixpath.join(directory, "conftest.py"))
            if not directory:
                break
            directory = posixpath.dirname(directory)
    return files, programs


def _hardware(sides):
    """The rows of hardware_decisions_changed: for every function of the original's compared modules
    that decides on a marker, the delivered function of the same qualified name (in the file at
    the same path, else in any delivered file) that decides most; a row where that is fewer, or
    where the file is there and no function of that name is anywhere. The statements of a file
    outside its functions are compared the same way, as MODULE_LEVEL, with the file at the same
    path (its ``markers`` are the file's). A function of a file that is gone, with no function of
    its name elsewhere, has no row: the file's own row in files_gone says it. ``file_decisions``
    gives each row the count of its whole file on both sides: where the two are equal, the
    branch is most likely still in the file."""
    rows = []
    for path, module in sorted(sides.old.items()):
        if module.tree is None or not _markers(module.tree):
            continue
        _check(sides.deadline)
        whole = _decisions(module.tree)
        if not whole:
            continue
        same = sides.new.get(path)
        there = None if same is None else _decisions(same.tree)
        units = [(qualified, node, _decisions(node)) for qualified, node in module.functions.items()]
        found = []
        for qualified, node, mine in units:
            twins = ([same.functions[qualified]] if same is not None and qualified in same.functions
                     else [twin for _, twin in sides.functions.get(qualified, ())])
            most = max((_decisions(twin) for twin in twins), default=None)
            if mine and most is None and same is not None:
                found.append((qualified, node, "no_function_of_that_name", mine, None))
            elif mine and most is not None and most < mine:
                found.append((qualified, node, "fewer_decisions", mine, most))
        if same is not None:
            mine = whole - sum(count for _, _, count in units)
            theirs = there - sum(_decisions(node) for node in same.functions.values())
            if theirs < mine:
                found.append((MODULE_LEVEL, module.tree, "fewer_decisions", mine, theirs))
        rows.extend({"path": path, "function": function, "state": state,
                     "decisions": {"original": mine, "delivered": theirs},
                     "file_decisions": {"original": whole, "delivered": there},
                     "markers": sorted(_markers(node)), "marked": MARKED}
                    for function, node, state, mine, theirs in found)
    return rows


class _Sides:
    """The two commits as the comparison reads them: the paths of both (``before``, ``after``), the
    selected files that are compared (``selected``) and the carried ones (``carried``), the
    original's selected Python files parsed (``old``), the delivery's Python source parsed (``new``:
    every Python file that is no test; the carried files are in it as the original's and define
    what they define), and what the delivery defines by name: ``defined`` ({top-level name: the
    files that define it}), ``classes`` ({class name: what each file that defines it holds}) and
    ``functions`` ({qualified function: (file, node) of each}).

    ``old`` leaves out a file whose delivered file at the same path cannot be read or parsed
    (``blind`` counts them): every name of it would look gone. ``new`` holds only files that parse."""

    def __init__(self, plan, repository, delivered, ignore, deadline):
        selection, manifest = plan.get("selection") or {}, plan.get("manifest") or {}
        if not isinstance(plan.get("git_head"), str) or not isinstance(selection.get("retained_files"), list):
            raise _Stop("no_plan")
        self.repository, self.deadline = repository, deadline
        # The kept files of this selection (capabilities.carried_paths): one that left with a capability the
        # selection leaves out is in no delivery, and a name only it used is used outside the selection.
        from .capabilities import carried_paths
        self.carried = set(carried_paths(plan))
        self.before = _listed(repository, plan["git_head"], deadline)
        self.after = _listed(repository, delivered, deadline)
        self.selected = sorted({name for name in selection["retained_files"] if isinstance(name, str)
                                and name in self.before and name not in self.carried and name not in ignore})
        self.python = [name for name in self.selected if name.endswith(".py")]
        self.source = sorted(name for name in self.after if name.endswith(".py") and classify(name) != "test")
        self.new = {path: module for path, module in self._modules(self.after, self.source).items()
                    if module.tree is not None}
        read = self._modules(self.before, self.python)
        self.unread, self.unparsed = len(self.python) - len(read), sum(module.tree is None for module in read.values())
        self.old = {path: module for path, module in read.items() if path not in self.after or path in self.new}
        self.blind = len(read) - len(self.old)
        self.defined, self.classes, self.functions = {}, {}, {}
        for path, module in self.new.items():
            for name in module.names:
                self.defined.setdefault(name, []).append(path)
            for name, found in module.classes.items():
                self.classes.setdefault(name, []).append(found)
            for name, node in module.functions.items():
                self.functions.setdefault(name, []).append((path, node))

    def _modules(self, listed, paths):
        texts, found = _texts(self.repository, listed, paths, self.deadline), {}
        for path in paths:
            if path in texts:
                _check(self.deadline)
                found[path] = _Module(path, texts[path])
        return found

    def users(self, paths, wanted):
        """{identifier: the files that use it} for ``wanted`` in the original's Python files ``paths``."""
        return _users(_texts(self.repository, self.before, paths, self.deadline), wanted, self.deadline)


def _missing(sides):
    """The public names of the original's compared modules that the delivery does not have where
    they were: (the rows of those it defines nowhere, {file: {name: the delivered file that defines
    it}} for those another module defines, how many of the first are in private modules and so
    in no row, how many public names the original has)."""
    rows, moved, hidden, public = [], {}, 0, 0
    for path, module in sides.old.items():
        same, private = sides.new.get(path), _private(path)
        for name, kind in module.names.items():
            if name.startswith("_"):
                continue
            public += 1
            if same is not None and (name in same.names or name in same.bound):
                continue
            if sides.defined.get(name):
                moved.setdefault(path, {})[name] = sides.defined[name]
            elif private:
                hidden += 1
            else:
                rows.append({"path": path, "name": name, "kind": kind, "word": name})
        for name, found in module.classes.items():
            methods = [member for member, kind in found["members"].items() if kind == "method" and not member.startswith("_")]
            public += 0 if name.startswith("_") else len(methods)
            if name.startswith("_") or name not in sides.classes:
                continue  # a class that is gone is one name, among the names above, and its methods went with it
            for member in methods:
                if _has_member(sides.classes, name, member):
                    continue
                if private:
                    hidden += 1
                else:
                    rows.append({"path": path, "name": name + "." + member, "kind": "method", "word": member})
    return rows, moved, hidden, public


def _explained(plan, sides, rows, named, modules):
    """Who names or uses each public name the delivery defines nowhere (``rows``: _missing's), in
    compare's order: (the rows of public_names_gone, the rows of contract_names_gone, how many
    rows a kept check's file names, how many other kept source uses). ``named``: the contract's
    names; ``modules``: {Python file of the original: its dotted module}. Files beyond the
    selected ones are read only while a name is still unexplained."""
    project, by_tail = {dotted for dotted in modules.values() if dotted}, {}
    for name in named:
        parts = name.split(".")
        for size in (1, 2):
            if len(parts) > size:
                by_tail.setdefault(".".join(parts[-size:]), []).append(name)
    contract, unexplained = [], []
    for row in rows:
        # The contract's own name for it: at its place, or under another module of the project (a package
        # exports it). A method of another class that merely ends alike is another name.
        there = [name for name in by_tail.get(row["name"], ()) if name[:-len(row["name"]) - 1] in project]
        if there:
            contract.append({"path": row["path"], "name": row["name"], "kind": row["kind"],
                             "state": "defined_nowhere", "contract": there[:USERS]})
        else:
            unexplained.append(row)
    if not unexplained:
        return [], contract, 0, 0
    wanted = {row["word"] for row in unexplained}
    check_files, programs = _check_files(plan, sides.before)
    check_files -= set(sides.python)
    in_checks = {*sides.users(sorted(check_files), wanted),
                 *_users({str(index): text for index, text in enumerate(programs)}, wanted, sides.deadline)}
    in_kept = {}
    for path, module in sides.old.items():
        _check(sides.deadline)
        for word, lines in (_occurrences(module.tree, wanted) if module.tree is not None else {}).items():
            in_kept.setdefault(word, []).append((path, lines))
    by_check, by_source, unused = 0, 0, []
    for row in unexplained:
        first, last = sides.old[row["path"]].spans.get(row["name"], (0, 0))
        if row["word"] in in_checks:
            by_check += 1
        elif any(path != row["path"] or any(not first <= line <= last for line in lines)
                 for path, lines in in_kept.get(row["word"], ())):
            by_source += 1
        else:
            unused.append(row)
    gone = []
    if unused:
        outside = [name for name in sorted(sides.before)
                   if name.endswith(".py") and name not in sides.old and name not in check_files]
        elsewhere = sides.users(outside, {row["word"] for row in unused})
        for row in unused:
            users = sorted(elsewhere.get(row["word"], ()), key=lambda name: (name not in sides.carried, name))
            gone.append({"path": row["path"], "name": row["name"], "kind": row["kind"],
                         "used_by": "carried_files" if users and users[0] in sides.carried
                         else "outside_selection" if users else "nothing",
                         **({"users": users[:USERS]} if users else {})})
    return gone, contract, by_check, by_source


def _module_paths(sides, files_gone, moved, named, modules, imported):
    """The rows of module_paths_gone, and the rows of contract_names_gone that follow from them. A
    module path is gone when its Python file is gone, no delivered file is that dotted module, and
    (for a package's __init__.py) its directory holds no Python file any more either: it would
    still import, as a namespace package. A private module is no path a user imports. Each row
    says where the module's public names are defined now (``moved_to``; a constant only where one
    file alone defines it, since a name like ``logger`` is in many) and which are defined nowhere
    (``defined_nowhere``), for its first NAMES names. A name the contract fixes under a module
    path that is gone cannot be reached there, wherever it is defined now: such names are rows of
    contract_names_gone."""
    now = {graph_contract.module_name(name, sides.after, imported) for name in sides.source}
    rows, contract = [], []
    for path in files_gone:
        dotted = modules.get(path)
        if not dotted or dotted in now or _private(path):
            continue
        if posixpath.basename(path) == "__init__.py" and any(
                name.startswith(posixpath.dirname(path) + "/") for name in sides.source):
            continue
        module = sides.old.get(path)
        kinds = {name: kind for name, kind in module.names.items() if not name.startswith("_")} if module is not None else {}
        places, nowhere = {}, []
        for name in sorted(kinds)[:NAMES]:
            there = moved.get(path, {}).get(name)
            if there is None:
                nowhere.append(name)
            elif kinds[name] != "constant" or len(there) == 1:
                places.setdefault(there[0], []).append(name)
        under = [name for name in named if name.startswith(dotted + ".")]
        rows.append({"path": path, "module": dotted, "public_names": len(kinds), "moved_to": dict(sorted(places.items())),
                     "defined_nowhere": nowhere, **({"names_omitted": len(kinds) - NAMES} if len(kinds) > NAMES else {}),
                     "contract_names": len(under)})
        contract.extend({"path": path, "name": name[len(dotted) + 1:], "kind": "name", "state": "module_path_gone",
                         "contract": [name]} for name in under)
    return rows, contract


def _other_files(plan, sides, ignore):
    """(the original's other files that the delivery has no file for at the same path, sorted; how
    many of its other files are in the delivery and differ). Other files: what the original
    tracks that is no source of the job (the plan's source inventory, which holds what every
    capability owns, selected or not, so the files of a capability that is not in this edition are
    none of them; for a plan without it, the files with a source suffix), no selected file (those
    are files_gone's), no test, not carried and not in ``ignore``. Compared by their object ids:
    nothing of them is read."""
    inventory = plan.get("inventory")
    source = set(inventory) if isinstance(inventory, dict) else {name for name in sides.before if classify(name) == "source"}
    selected = {name for name in (plan.get("selection") or {}).get("retained_files") or [] if isinstance(name, str)}
    other = sorted(name for name in sides.before if name not in source and name not in selected
                   and name not in sides.carried and name not in ignore and classify(name) != "test")
    return ([name for name in other if name not in sides.after],
            sum(sides.before[name][0] != sides.after[name][0] for name in other if name in sides.after))


def _compared(plan, repository, delivered, ignore, deadline):
    sides = _Sides(plan, repository, delivered, ignore, deadline)
    files_gone = [name for name in sides.selected if name not in sides.after]
    # How the project spells its modules: the leading parts of the contract's names are the evidence for a
    # namespace package (graph_contract.module_name), on both sides alike.
    kept = {name for name in (plan.get("selection") or {}).get("kept") or [] if isinstance(name, str)}
    named = graph_contract.names(plan.get("manifest"), kept or None)
    imported = {".".join(parts[:end]) for parts in (name.split(".") for name in named) for end in range(1, len(parts) + 1)}
    modules = {name: graph_contract.module_name(name, sides.before, imported)
               for name in sides.before if name.endswith(".py")}

    rows, moved, hidden, public = _missing(sides)
    names_gone, contract_gone, by_check, by_source = _explained(plan, sides, rows, named, modules)
    module_paths, under_paths = _module_paths(sides, files_gone, moved, named, modules, imported)
    # The exports of ES modules the contract fixes (path:export), held against the delivered files below.
    fixed = graph_contract.es_names(plan.get("manifest"), kept or None)
    node = _node_part(plan, sides, files_gone, fixed) if _node_selected(sides) else None
    other = _other_languages(sides.selected)
    if node is not None:
        node["compared"]["by_ecosystem"]["python"] = {"files": len(sides.old), "public_names": public}
        names_gone += node["rows"]
        contract_gone = contract_gone + node["contract"]
        module_paths = sorted(module_paths + node["module_paths"], key=lambda row: row["path"])
        by_check, by_source = by_check + node["by_check"], by_source + node["by_source"]
        moved = {**moved, **node["moved"]}
    gone = set(files_gone)
    other_gone, other_changed = _other_files(plan, sides, ignore)
    lists = {"files_gone": files_gone, "module_paths_gone": module_paths,
             "public_names_gone": sorted(names_gone, key=lambda row: (row["path"], row["name"])),
             "contract_names_gone": sorted(contract_gone + under_paths, key=lambda row: (row["path"], row["name"])),
             "hardware_decisions_changed": _hardware(sides), "other_files_gone": other_gone}
    inventory = (plan.get("size_measurement") or {}).get("inventory") or {}
    return {"status": "computed", **lists, "counts": {key: len(lists[key]) for key in LISTS},
            "files_gone_tokens": sum(entry.get("tokens") or 0 for entry in map(inventory.get, files_gone)
                                     if isinstance(entry, dict)),
            "other_files_changed": other_changed,
            # Gone and in no row: the restructuring a rewrite is for, a name a check's file spells, a private module's
            # name; and the names that are defined in another module than theirs, whose own module is still there.
            "not_listed": {"used_by_kept_source": by_source, "named_by_kept_check": by_check, "in_private_modules": hidden,
                           "defined_in_another_module": sum(len(names) for path, names in moved.items() if path not in gone)},
            "compared": {"selected_files": len(sides.selected), "python_files": len(sides.old), "public_names": public,
                         "unread_files": sides.unread, "unparsed_files": sides.unparsed,
                         "delivered_unread_or_unparsed": sides.blind, **(node["compared"] if node is not None else {}),
                         **({"not_compared": {"files": len(other), "listed": other[:NAMES]}} if other else {})},
            "note": NOTE if node is None else NODE_NOTE, "hardware_note": HARDWARE_NOTE, "other_note": OTHER_NOTE}


def _node_part(plan, sides, files_gone, fixed=()):
    """_Node's comparison within NODE_SHARE of the time left, and read only as far as it needs: where
    the time or the size limit runs out, Python's part of the record stands and
    ``compared.by_ecosystem.node`` says the rest was not computed, and why. ``fixed``: the exports the
    contract names (graph_contract.es_names)."""
    deadline = time.monotonic() + max(0.0, sides.deadline - time.monotonic()) * NODE_SHARE
    try:
        return _Node(plan, sides, deadline).compared(files_gone, fixed)
    except _Stop as stop:
        if stop.reason == "unreadable":
            raise
        return {"rows": [], "contract": [], "module_paths": [], "by_check": 0, "by_source": 0, "moved": {},
                "compared": {"by_ecosystem": {"node": {"status": "not_computed", "reason": stop.reason}}}}


def _node_selected(sides):
    from . import ecosystems
    return any(ecosystems.of_path(name) == ecosystems.NODE for name in sides.selected)


def _other_languages(paths):
    """The source files of ``paths`` of a language no reader here knows (carried_joins._other_files)."""
    from .carried_joins import _other_files
    return _other_files(paths)


def _module_key(path):
    """The module path of a file of the node ecosystem: its path without the suffix, and a directory's
    ``index`` file is the directory. So ``src/a.ts``, ``src/a.js`` (written for it), ``src/a.d.ts`` and
    ``src/a/index.ts`` are one module path, the one ``import "./a"`` names."""
    from . import es_modules
    for suffix in (".d.ts", ".d.mts", ".d.cts", *es_modules.SUFFIXES):
        if path.lower().endswith(suffix):
            path = path[:-len(suffix)]
            break
    return posixpath.dirname(path) if posixpath.basename(path) == "index" else path


# The line a compiler writes into every CommonJS file it makes: it defines no export a user takes.
_ES_MARK = re.compile(r"""Object\s*\.\s*defineProperty\s*\(\s*exports\s*,\s*["']__esModule["']""")
# ``exports`` or ``module.exports`` indexed, or handed to a call: Object.assign(module.exports, {...}),
# Object.defineProperty(exports, "name", ...), exports["name"] = ..., __exportStar(require("./x"), exports).
_EXPORTS_ELSEWHERE = re.compile(r"(?<![\w$.])(?:module\s*\.\s*)?exports\s*(?:\[|,|\))")


def _unread_commonjs(text, record):
    """Whether a file exports by a CommonJS form whose names the reader does not give: ``module.exports`` is
    one value that is no object of plain keys (the reader's export ``=``: ``module.exports = api``, a
    function with properties), or ``exports`` is indexed or handed to a call (_EXPORTS_ELSEWHERE). The
    reader marks none of these undecided, so a name such a file does export would read as not exported.
    Decided by the file's text, strings and comments with it: it errs towards saying that a file may
    export more."""
    if any(item["name"] == "=" for item in record["exports"]):
        return True
    return isinstance(text, str) and _EXPORTS_ELSEWHERE.search(_ES_MARK.sub("", text)) is not None


class _Lazy:
    """The records of one commit's node files (es_modules.read), as a mapping that reads a file when it is
    first asked for and once: the texts of ``paths`` come from Git in one command at the first need, a
    record is parsed at its first need (``texts`` lets a caller look for a word before parsing)."""

    def __init__(self, node, listed, paths):
        self.node, self.listed, self.paths, self._texts, self._records = node, listed, paths, None, {}

    @property
    def texts(self):
        if self._texts is None:
            self._texts = self.node._texts(self.listed, sorted(self.paths))
        return self._texts

    def get(self, path):
        from . import es_modules
        from .repository import MODULE_SUFFIXES, is_text
        if path not in self._records:
            text = self.texts.get(path) if path in self.paths else None
            if text is not None and Path(path).suffix.lower() in MODULE_SUFFIXES and not is_text(text):
                text = None  # a recording under a module's suffix is no module to read (repository.module_file)
            if text is not None:
                _check(self.node.deadline)
            self._records[path] = None if text is None else es_modules.read(text, path)
        return self._records[path]

    def __contains__(self, path):
        return self.get(path) is not None

    def __getitem__(self, path):
        found = self.get(path)
        if found is None:
            raise KeyError(path)
        return found

    def spelling(self, word):
        """The paths whose text holds ``word`` as a word, sorted: the only ones worth parsing for it."""
        pattern = re.compile(r"(?<![\w$])" + re.escape(word) + r"(?![\w$])")
        return [path for path, text in sorted(self.texts.items()) if pattern.search(text)]


class _Node:
    """The comparison of the original's selected TypeScript and JavaScript files with the delivery's,
    by their exports (es_modules.read). A public name of such a file is a name it exports (``export
    *`` and re-exports of files of the project followed); it is gone where the delivered file of the
    same module path (_module_key) does not export it and no delivered file of the node ecosystem
    declares it (``default`` is the module's own: never defined elsewhere). Who uses it comes from
    the import records of the original's node files, as for Python: a selected file (not listed),
    a test file a kept check names (not listed), else the users outside the selection, or nothing."""

    def __init__(self, plan, sides, deadline):
        from . import ecosystems
        self.plan, self.sides, self.deadline = plan, sides, deadline
        self.selected = [name for name in sides.selected if ecosystems.of_path(name) == ecosystems.NODE]
        self.before = {name for name in sides.before if ecosystems.of_path(name) == ecosystems.NODE}
        self.after = {name for name in sides.after if ecosystems.of_path(name) == ecosystems.NODE
                      and classify(name) != "test" and not ecosystems.is_test_name(name)}
        self.old, self.new = _Lazy(self, sides.before, self.before), _Lazy(self, sides.after, self.after)

    def _texts(self, listed, paths):
        return _texts(self.sides.repository, listed, paths, self.deadline)

    def exported(self, records, files, path, seen=frozenset(), own=False):
        """({public name: kind} of the file ``path``, whether it may export more than that): its
        exports with ``export *`` of a file of ``files`` followed (``default`` is not given by it).
        ``own``: only the names the file declares itself, as a Python module's public names are what
        it defines (a name it passes on is the public name of the file it comes from)."""
        from . import es_modules
        record = records.get(path)
        if record is None or path in seen:
            return {}, record is None
        names, opened = {}, not record["complete"] or any(
            item["what"] in ("export", "module_exports", "pattern") for item in record["undecided"]) \
            or _unread_commonjs(records.texts.get(path), record)
        for item in record["exports"]:
            if item["name"] == "=" or own and item["kind"] in ("reexport", "name"):
                continue  # the module itself, no name; or a name this file passes on from another
            if item["name"] != "*":
                names.setdefault(item["name"], item["kind"])
                continue
            source = es_modules.resolve(item["from"], path, files) if item["from"] else None
            if source is None:
                opened = opened or not es_modules.is_relative(item["from"])
                continue
            more, wider = self.exported(records, files, source, seen | {path})
            names.update({name: kind for name, kind in more.items() if name != "default" and name not in names})
            opened = opened or wider
        return names, opened

    def check_files(self):
        """The original's node test files that the retained checks name: a file, or a directory above it."""
        found = set()
        for check in (self.plan.get("checks") or {}).get("retained") or []:
            if not isinstance(check, dict):
                continue
            for value in [*(check.get("inputs") or []), *(check.get("test_nodes") or []), *(check.get("argv") or [])]:
                path = value.split("::")[0].rstrip("/") if isinstance(value, str) else ""
                if path and not path.startswith(("-", "/")):
                    found.update(name for name in self.before if name == path or name.startswith(path + "/"))
        return found

    def users(self, path, wanted):
        """{name: the original's node files that import it from ``path``}; a namespace import, ``import
        x = require()`` and a re-export of the whole file use every name of ``wanted``."""
        from . import es_modules
        found, stem = {}, posixpath.basename(_module_key(path))
        # Only a file whose text spells the file's name, or names its directory as "." or "..", can import it.
        near = {user for user, text in self.old.texts.items() if re.search(r"""["'](\.\.?)/?["']""", text)}
        for user in sorted(set(self.old.spelling(stem)) | near):
            record = self.old.get(user)
            if user == path or record is None:
                continue
            for entry in record["imports"]:
                if not es_modules.is_relative(entry["specifier"]) or es_modules.resolve(
                        entry["specifier"], user, self.before) != path:
                    continue
                names = {item["name"] for item in entry["names"]}
                if entry["form"] == "reexport" and [item["as"] for item in entry["names"]] == ["*"]:
                    continue  # export * passes every name on and uses none, as a star import in Python
                for name in wanted if names & {"*", "="} or entry["form"] == "require" else names & wanted:
                    found.setdefault(name, set()).add(user)
        return found

    def contract(self, fixed, by_key):
        """The rows of contract_names_gone for the exports the contract fixes (``fixed``: ``path:export``,
        graph_contract.es_names) of the selected files: the delivered file of the same module path
        (``by_key``) does not export the name, with ``export *`` and re-exports followed (``not_exported``:
        the contract fixes the export of that file, so another file that declares the name does not stand
        for it), or no delivered file has that module path (``module_path_gone``). The module itself
        (``=``) is there where its file is. Where the delivered file may export more than was read (a
        CommonJS form the reader gives no names of, _unread_commonjs; a file not read to its end; an
        ``export *`` of a package) the row is ``undecided``, never ``not_exported``: the name may be
        there. With them, {path: how many names the contract fixes there}."""
        selected, wanted = set(self.selected), {}
        for item in fixed:
            path, _, name = item.rpartition(":")
            if path in selected:
                wanted.setdefault(path, set()).add(name)
        rows = []
        for path in sorted(wanted):
            twins = sorted(by_key.get(_module_key(path), ()), key=lambda name: name != path)
            kinds = self.exported(self.old, self.before, path)[0] if path in self.old else {}
            there, opened = self.exported(self.new, self.after, twins[0]) if twins else ({}, False)
            for name in sorted(wanted[path]):
                if twins and (name == "=" or name in there):
                    continue
                rows.append({"path": path, "name": name, "kind": kinds.get(name, "name"),
                             "state": "module_path_gone" if not twins else "undecided" if opened else "not_exported",
                             "contract": [path + ":" + name]})
        return rows, {path: len(names) for path, names in wanted.items()}

    def compared(self, files_gone, fixed=()):
        sides, selected, known = self.sides, set(self.selected), {}

        def declared(name):
            """The delivered node files that declare ``name`` themselves (read only where the text spells it)."""
            if name not in known:
                known[name] = [path for path in self.new.spelling(name) if any(
                    item["name"] == name and item["kind"] not in ("reexport", "name", "commonjs")
                    for item in (self.new.get(path) or {}).get("exports") or ())]
            return known[name]
        by_key = {}
        for path in sorted(self.after):
            by_key.setdefault(_module_key(path), []).append(path)
        rows, moved, public, blind = [], {}, {}, 0
        for path in self.selected:
            if path not in self.old:
                continue
            names, _ = self.exported(self.old, self.before, path, own=True)
            public[path] = names
            if not names:
                continue
            twins = sorted(by_key.get(_module_key(path), ()), key=lambda name: name != path)
            there, opened = self.exported(self.new, self.after, twins[0]) if twins else ({}, False)
            if opened:
                blind += 1  # the delivered file may export more than was read: none of its names is said gone
                continue
            for name, kind in sorted(names.items()):
                if name in there:
                    continue
                if name != "default" and declared(name):
                    moved.setdefault(path, {})[name] = declared(name)
                else:
                    rows.append({"path": path, "name": name, "kind": kind})
        # A name the contract fixes is a row of contract_names_gone (contract), whoever uses it: not one of these.
        contract, counted = self.contract(fixed, by_key)
        named = set(fixed)
        rows = [row for row in rows if row["path"] + ":" + row["name"] not in named]
        checks, by_check, by_source, gone = self.check_files(), 0, 0, []
        for path in sorted({row["path"] for row in rows}):
            users = self.users(path, {row["name"] for row in rows if row["path"] == path})
            for row in (row for row in rows if row["path"] == path):
                who = users.get(row["name"], set())
                if who & selected:
                    by_source += 1
                elif who & checks:
                    by_check += 1
                else:
                    listed = sorted(who, key=lambda name: (name not in sides.carried, name))
                    gone.append({**row, "used_by": "carried_files" if listed and listed[0] in sides.carried
                                 else "outside_selection" if listed else "nothing", **({"users": listed[:USERS]} if listed else {})})
        module_paths = []
        for path in files_gone:
            if path not in selected or by_key.get(_module_key(path)):
                continue
            names = public.get(path, {})
            places, nowhere = {}, []
            for name in sorted(names)[:NAMES]:
                there = moved.get(path, {}).get(name)
                if there is None:
                    nowhere.append(name)
                else:
                    places.setdefault(there[0], []).append(name)
            module_paths.append({"path": path, "module": _module_key(path), "public_names": len(names),
                                 "moved_to": dict(sorted(places.items())), "defined_nowhere": nowhere,
                                 **({"names_omitted": len(names) - NAMES} if len(names) > NAMES else {}),
                                 "contract_names": counted.get(path, 0)})
        incomplete = sum(not self.old[path]["complete"] for path in self.selected if path in self.old)
        undecided = sum(row["state"] == "undecided" for row in contract)
        return {"rows": gone, "contract": contract, "module_paths": module_paths, "by_check": by_check, "by_source": by_source,
                "moved": moved,
                "compared": {"by_ecosystem": {
                    "node": {"files": len(public), "public_names": sum(map(len, public.values())),
                             "unread_files": len(self.selected) - len([path for path in self.selected if path in self.old]),
                             "incomplete_files": incomplete, "delivered_incomplete_files": blind,
                             # Only where there are some: a record without them has the keys it had.
                             **({"contract_undecided": undecided} if undecided else {})}}}}
