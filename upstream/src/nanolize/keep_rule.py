# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which files of a repository are device kernel code, and what else of it is compiled.

The entry option ``carry=auto`` keeps device kernel code as the original's: a hand-written GPU
kernel is what an owner least wants an author to write again from a description, and what a
machine without the device cannot test. This module finds it, by reading files and parsing
Python: nothing of the repository is imported or run. It answers two questions for a conversion
(graph_contract.convert):

- what the rule keeps (``kept``): a compiled extension whose device source is at least
  DEVICE_SHARE of it, as a whole; the device files alone of an extension below that; with a kept
  extension its build files (the files its own recipe declares beside the sources, and the
  build scripts written in Python in its directories; never the repository's top-level build
  entry); a Python file of which KERNEL_SHARE or more is kernel code for a device; and the
  small ``__init__.py`` of a directory whose other source files are all kept. Never a test file.
  And, for another reason, the files an ecosystem's own tools read as they are (the table
  ``project_files``: a Node project's package.json, lock file, version file, and the
  configuration of its compiler and test runner, as the table of ecosystems names them): no
  author writes a lock file again from a description. Only where the measured files hold source
  of that ecosystem: a repository without it is surveyed as it always was.
- what else is compiled (``candidates``): extensions without device source, compiled files under
  no declared input, Python kernels for the processor (numba without ``.cuda``, Cython's pure
  mode), and the hinted files (a decorator of an imported library that no table knows covers
  half of a file: for the host to read and confirm). Listed for the owner, kept only by a word.

An extension is what one preparation recipe builds: every file a compiler reads that is no
Python (COMPILED), at or below any of the paths that recipe declares it builds from, together.
Without declared inputs no extension is known, and every compiled file is a candidate; the
survey's ``notes`` say so in words, and name an input that is no path or names nothing.

The tables are data (keep_rule.json, beside this file): the suffixes, the kernel compilers and
constructors with why each is one, and the decorators that are never a hint.
"""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path, PurePosixPath

from .repository import classify

TABLES = json.loads(Path(__file__).with_name("keep_rule.json").read_text(encoding="utf-8"))
DEVICE = frozenset(TABLES["device_suffixes"])
COMPILED = frozenset(TABLES["compiled_suffixes"])
DEVICE_SHARE = 0.25  # an extension is kept whole when this share of its tokens is device source
KERNEL_SHARE = 0.50  # a Python file is kept when this share of its tokens is kernel code for a device
BUILDER_SHARE = 0.50  # a function that is this much decorated kernels counts whole (the closure pattern of kernel DSLs)
MIN_SOURCE_CHARS = 200  # a string is kernel source by its marks only when it is at least this long
MIN_KERNEL_TOKENS = 50  # a file with fewer kernel tokens is no kernel file whatever its share; an __init__.py below it is empty
MAX_READ = 2 * 1024 * 1024  # bytes of one Python file that are parsed
MAX_PATHS = 40  # the paths one candidate names to type; a group of more says how many it leaves out
MAX_EVIDENCE = 240  # characters of the evidence a kept file carries
# The kinds of a candidate, and of what the rule keeps (device_kernel alone).
DEVICE_KERNEL, COMPILED_CODE, PROCESSOR_KERNEL, HINTED = "device_kernel", "compiled", "processor_kernel", "hinted"
PROJECT_FILES = "project_files"  # the kind of what an ecosystem's own tools read as it is (the table project_files)


def _dotted(node):
    """The dotted name of an expression that is a name, an attribute chain, or a call of one
    (``functools.partial(f, ...)`` stands for ``f``); None for anything else."""
    parts = []
    while True:
        if isinstance(node, ast.Call):
            inner = _dotted(node.func)
            if inner and inner.rsplit(".", 1)[-1] == "partial" and node.args:
                return _dotted(node.args[0])
            node = node.func
        elif isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Name):
            parts.append(node.id)
            return ".".join(reversed(parts))
        else:
            return None


class _Python:
    """One parsed Python file: what its names stand for through its imports and its bindings."""

    def __init__(self, text):
        self.text, self.lines, self.tree = text, text.splitlines(), ast.parse(text)
        self.alias, self.relative, self.bound = {}, {}, {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    if item.asname:
                        self.alias[item.asname] = item.name
                    else:
                        self.alias.setdefault(item.name.split(".")[0], item.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for item in node.names:
                    local = item.asname or item.name
                    if node.level == 0 and node.module:
                        self.alias[local] = node.module + "." + item.name
                    self.relative[local] = (node.module or "", node.level, item.name)
        # name = <dotted> | <dotted>(...), and def name(...): return <dotted>(...): a compiler under another name.
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target = _dotted(node.value)
                if target:
                    self.bound[node.targets[0].id] = target
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Call):
                        target = _dotted(inner.value)
                        if target:
                            self.bound.setdefault(node.name, target)

    def resolve(self, name, seen=()):
        """``name`` as written here: the dotted name it stands for; None for no name."""
        if not name:
            return None
        head, _, rest = name.partition(".")
        if head in self.bound and head not in seen:
            base = self.resolve(self.bound[head], (*seen, head))
        else:
            base = self.alias.get(head, head)
        return base + ("." + rest if rest else "") if base else None


def _of_table(full, table):
    """The library of ``table`` whose entry names the last part of the dotted name ``full``, or None."""
    if not full or "." not in full:
        return None
    root, leaf = full.split(".", 1)[0], full.rsplit(".", 1)[-1]
    return root if root in table and leaf in table[root]["names"] else None


def _exported(parsed, compilers):
    """The kernel decorators a project passes on or wraps under its own names: {path: {name:
    (library, dotted name)}}, followed through the imports between its own files (three rounds:
    a decorator is seldom passed on more often)."""
    modules = {}
    for path in parsed:
        parts = list(PurePosixPath(path).with_suffix("").parts)
        parts = parts[:-1] if parts and parts[-1] == "__init__" else parts
        for start in range(len(parts)):
            modules.setdefault(".".join(parts[start:]), path)
    found = {path: {} for path in parsed}
    for _ in range(3):
        for path, item in parsed.items():
            for name in {*item.alias, *item.bound}:
                full = item.resolve(name)
                library = _of_table(full, compilers)
                if library:
                    found[path][name] = (library, full)
            for local, (module, level, name) in item.relative.items():
                if level:
                    base = list(PurePosixPath(path).parent.parts)
                    base = base[:len(base) - (level - 1)] if level > 1 else base
                    target = ".".join([*base, *(module.split(".") if module else [])])
                else:
                    target = module
                source = modules.get(target) or modules.get(target + "." + name)
                if source and name in found.get(source, {}):
                    found[path][local] = found[source][name]
    return found


def _span_tokens(lines, spans, encoder):
    """The tokens of the union of the 1-based inclusive line ``spans`` of ``lines``."""
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    text = "\n".join("\n".join(lines[start - 1:end]) for start, end in merged)
    return len(encoder.encode_ordinary(text)) if text else 0


def kernel_code(item, exported, encoder, compilers):
    """What of the Python file ``item`` is kernel code: ``{"class": "device" | "processor",
    "tokens", "kernel_tokens", "share", "evidence": [sentences]}``; None where nothing is.

    Kernel code is a function or class whose decorator resolves, through the file's imports (and
    the names the project passes a decorator on by: ``exported``), to a kernel compiler of
    ``compilers``; a function such a compiler is called on (``fn = numba.njit(impl)`` counts like
    the decorator); the function such definitions are made in, when it is mostly them
    (BUILDER_SHARE); and a string that holds source for another compiler: one given to a
    constructor of the table, or one of MIN_SOURCE_CHARS or more that holds a mark of
    ``source_marks`` and reads as code (a docstring that shows C code is none). Each piece is for
    a device or for the processor (numba without ``.cuda`` or a device ``target``, Cython's pure
    mode, C source for cffi: code that runs and is tested on any machine). ``device_tokens`` and
    ``device_share`` count the pieces for a device alone: a file is kernel code for a device by
    that share of its tokens, not by how many of its marks are a device's (one small CUDA kernel
    beside a large processor kernel made the whole file "99% kernel code for a device"). The
    class is device where more of the kernel tokens are a device's."""
    constructors = TABLES["kernel_constructors"]
    decorated, strings, evidence, device = [], [], {}, []  # device: the spans that are for one

    def note(what, line, group, span):
        entry = evidence.setdefault(what, [0, line])
        entry[0] += 1
        if group == "device":
            device.append(span)

    def compiler(node):
        name = _dotted(node)
        full = item.resolve(name)
        library = _of_table(full, compilers)
        if library:
            return library, full
        return exported.get((name or "").split(".")[0])  # a decorator the project wraps or passes on

    def group_of(library, full, written=None):
        if library not in TABLES["processor_compilers"] or ".cuda." in full + ".":
            return "device"
        # numba.jit(target="cuda"): the compiler of the processor, told to compile for a device.
        named = [keyword.value.value for keyword in getattr(written, "keywords", ())
                 if keyword.arg in ("target", "device") and isinstance(keyword.value, ast.Constant)]
        return "device" if any(isinstance(value, str) and value.lower() in TABLES["device_targets"] for value in named) \
            else "processor"

    parents = {child: node for node in ast.walk(item.tree) for child in ast.iter_child_nodes(node)}
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(item.tree):
        if isinstance(node, (*definitions, ast.ClassDef)):
            found, written = next(((made, deco) for deco in node.decorator_list for made in [compiler(deco)] if made),
                                  (None, None))
            if found:
                span = (min([node.lineno, *(deco.lineno for deco in node.decorator_list)]), node.end_lineno)
                decorated.append((*span, node))
                note("@" + found[1], node.lineno, group_of(*found, written), span)
        elif isinstance(node, ast.Call):
            full = item.resolve(_dotted(node.func))
            library = _of_table(full, constructors)
            for inner in (inner for arg in [*node.args, *(keyword.value for keyword in node.keywords)]
                          for inner in ast.walk(arg)) if library else ():
                if isinstance(inner, ast.Constant) and isinstance(inner.value, str) and len(inner.value) >= 20:
                    strings.append((inner.lineno, inner.end_lineno))
                    note("source given to " + full, inner.lineno,
                         "processor" if library in TABLES["processor_constructors"] else "device", strings[-1])
    defined, taken = {}, {id(node) for _, _, node in decorated}
    for node in ast.walk(item.tree):
        if isinstance(node, definitions):
            defined.setdefault(node.name, node)
    for node in ast.walk(item.tree):  # the call form of a decorator, for a function this file defines
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in defined:
            found, target = compiler(node.func), defined[node.args[0].id]
            if found and id(target) not in taken:
                taken.add(id(target))
                decorated.append((target.lineno, target.end_lineno, target))
                note(found[1] + "(" + target.name + ")", node.lineno, group_of(*found, node), (target.lineno, target.end_lineno))
    for node in ast.walk(item.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) >= MIN_SOURCE_CHARS:
            marks = {language for mark, language in TABLES["source_marks"] if mark in node.value}
            if marks and ";" in node.value and ("{" in node.value or "(" in node.value) \
                    and not isinstance(parents.get(node), ast.Expr):
                strings.append((node.lineno, node.end_lineno))
                languages = marks - set(TABLES["processor_languages"])
                note(sorted(languages or marks)[0] + " source in a string", node.lineno,
                     "device" if languages else "processor", strings[-1])
    if not decorated and not strings:
        return None
    spans = [(start, end) for start, end, _ in decorated]
    builders = {}
    for _, _, node in decorated:  # the outermost function a decorated definition is made in
        outer, top = parents.get(node), None
        while outer is not None and not isinstance(outer, ast.Module):
            top = outer if isinstance(outer, definitions) else top
            outer = parents.get(outer)
        if top is not None:
            builders[id(top)] = top
    for top in builders.values():
        inside = [(start, end) for start, end, _ in decorated if top.lineno <= start and end <= top.end_lineno]
        whole = _span_tokens(item.lines, [(top.lineno, top.end_lineno)], encoder)
        if whole and _span_tokens(item.lines, inside, encoder) >= BUILDER_SHARE * whole:
            spans.append((top.lineno, top.end_lineno))
            # A function that builds kernels is a device's where most of what it builds is.
            if 2 * _span_tokens(item.lines, [span for span in inside if span in device], encoder) \
                    >= _span_tokens(item.lines, inside, encoder):
                device.append((top.lineno, top.end_lineno))
    total = len(encoder.encode_ordinary(item.text))
    kernel = _span_tokens(item.lines, [*spans, *strings], encoder)
    for_device = _span_tokens(item.lines, device, encoder)
    said = ["%s x%d (line %d)" % (what, count, line)
            for what, (count, line) in sorted(evidence.items(), key=lambda pair: (-pair[1][0], pair[0]))]
    return {"class": "device" if 2 * for_device >= kernel else "processor", "tokens": total,
            "kernel_tokens": kernel, "share": kernel / total if total else 0.0, "device_tokens": for_device,
            "device_share": for_device / total if total else 0.0, "evidence": said[:3]}


def hinted(item, roots, encoder, compilers):
    """The decorators of an imported library that no table knows and that cover KERNEL_SHARE of
    the Python file ``item``: ``[{"decorator", "library", "share", "functions"}]``. A hint, for a
    person or a host to judge by reading the file: the table of kernel compilers cannot be
    complete. Never one: a decorator of the standard library, of the project itself (``roots``:
    its top-level module names), of a library of ``never_a_hint`` (test frameworks, web
    frameworks, array frameworks whose decorators wrap ordinary code), or of an object the file
    makes itself (a command group, a registry)."""
    covered = {}
    for node in ast.walk(item.tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for deco in node.decorator_list:
                written = _dotted(deco) or ""
                full = item.resolve(written) or ""
                root = full.split(".")[0]
                if (written.split(".")[0] in item.alias and root and "." in full and root not in roots
                        and root not in TABLES["never_a_hint"] and root not in sys.stdlib_module_names
                        and root not in compilers):
                    covered.setdefault(full, []).append((node.lineno, node.end_lineno))
    total = len(encoder.encode_ordinary(item.text))
    found = []
    for full, spans in sorted(covered.items()):
        tokens = _span_tokens(item.lines, spans, encoder)
        if total and tokens >= KERNEL_SHARE * total and tokens >= MIN_KERNEL_TOKENS:
            found.append({"decorator": full, "library": full.split(".")[0], "share": tokens / total, "functions": len(spans)})
    return found


def _under(name, path):
    return name == path or name.startswith(path.rstrip("/") + "/")


def declared_input(value):
    """A path a preparation recipe declares it builds from, as it is read: relative to the
    repository's top with ``/`` between its names, so ``./pkg/ops/`` and `` pkg/ops `` are
    ``pkg/ops``; None for what is no such path (no text, an absolute path, one that leaves the
    tree or is the top itself, a pattern: ``pkg/ext/*.c`` would name a file no tree holds). The
    job reads a recipe's inputs the same way (job_tools.freeze.recipe_input; a test holds the
    two together): before, the conversion took them as they were typed, so ``./csrc`` kept
    nothing in a run whose delivery then read the same recipe as ``csrc``."""
    if (not isinstance(value, str) or not value.strip() or "\\" in value or "\0" in value
            or any(mark in value for mark in "{*?[]")):
        return None
    path = PurePosixPath(value.strip())
    if path.is_absolute() or not path.parts or any(part in ("..", ".") for part in path.parts):
        return None
    return path.as_posix()


def recipe_groups(inputs):
    """``inputs`` as the declared inputs of each recipe: ``(groups, refused)``. ``inputs`` is a
    list with one list of paths for each recipe, or a flat list of paths, which is one recipe's
    (what a host passes that has one recipe, or does not say which path is whose). Each path as
    declared_input reads it, once; ``refused``: the values that are no path, as they were given."""
    values = list(inputs or ())
    if all(isinstance(value, str) for value in values):
        values = [values] if values else []
    groups, refused = [], []
    for value in values:
        paths = []
        for item in value if isinstance(value, (list, tuple)) else [value]:
            path = declared_input(item)
            if path is None:
                refused.append(item if isinstance(item, str) else repr(item))
            elif path not in paths:
                paths.append(path)
        if paths:
            groups.append(paths)
    return groups, refused


def recipe_inputs(config):
    """The declared inputs of each preparation recipe of a job or a review (the ``inputs`` of its
    ``prepare_checks`` entries), for survey: one list for each recipe that declares any."""
    return [check["inputs"] for check in config.get("prepare_checks") or []
            if isinstance(check, dict) and isinstance(check.get("inputs"), list) and check["inputs"]]


def _named(paths):
    """The inputs of one recipe in a sentence: ``input a`` or ``inputs a, b`` (the first three)."""
    return ("input " if len(paths) == 1 else "inputs ") + ", ".join(paths[:3]) + (" ..." if len(paths) > 3 else "")


CANDIDATE_SECONDS = 60  # how long a review's start or a delivery reads a tree for what else could be kept
MAX_CANDIDATES = 200  # the groups a receipt, a page or a result names; a repository of many extensions has tens
TIME_LIMIT, NOT_READ = "time_limit", "not_read"  # why candidates gives no answer


def candidates(plan, inputs, *, selected=False, seconds=CANDIDATE_SECONDS):
    """What of the original of ``plan`` could be kept as it is and is not: ``(groups, reason)``.

    The groups are survey's candidates, by the paths ``inputs`` that the preparation recipes
    declare they build from (recipe_inputs of the job or the review; what ``carry=auto`` would keep, the other compiled code, kernels for
    the processor, files that use a library no table knows), each ``{"paths", "files", "tokens",
    "kind", "by_rule", "capabilities", "hint"}`` as a conversion's report lists them, at most
    MAX_CANDIDATES. What the plan's manifest carries is none of them: a measurement leaves it out.
    ``capabilities``: the capabilities that own a file of the group. ``selected``: for an edition
    that is made (a delivery), of what its selection holds alone: the files of capabilities that
    were left out are not read, so no group names one. A review lists them all, since its reader
    still chooses.

    ``reason`` is None, or why there is no answer and the list is empty: TIME_LIMIT when reading
    the tree took longer than ``seconds`` (it parses every Python file once), NOT_READ when the
    plan or the tree could not be read. It never raises: who asks (a review that starts, a
    delivery) goes on without the list."""
    try:
        measured = (plan.get("size_measurement") or {}).get("inventory") or {}
        retained, source = set(plan["selection"]["retained_files"]), set(plan["inventory"])
        owners = {}
        for node in plan["capabilities"]:
            for name in node["files"]:
                owners.setdefault(name, set()).add(node["id"])
        # A file that is no production source (a Cython file is configuration to a measurement) has no owner
        # and is in every edition.
        tokens = {name: entry["tokens"] for name, entry in measured.items()
                  if not selected or name in retained or name not in source}
        from . import ecosystems
        found = survey(plan["root"], tokens, inputs or (),
                       deadline=time.monotonic() + seconds if seconds is not None else None,
                       python=ecosystems.selection_has_python(plan))
        listed = [{**{key: item[key] for key in ("paths", "files", "tokens", "kind", "by_rule", "paths_left_out")
                      if key in item},
                   "capabilities": sorted(set().union(*(owners.get(name, set()) for name in item["members"]))),
                   "hint": item["hint"]}
                  for item in found["candidates"]]
    except TimeoutError:  # before OSError, of which it is one
        return [], TIME_LIMIT
    except (OSError, KeyError, TypeError, ValueError, SyntaxError, RecursionError, MemoryError):
        return [], NOT_READ
    return listed[:MAX_CANDIDATES], None


MAX_MANIFEST_DIRECTORIES = 2000  # directories of measured files that are looked at for a manifest


def declares(root, tokens, ecosystem):
    """Whether the tree at ``root`` declares ``ecosystem``, as the verifier asks it
    (verification.declared_ecosystems): a manifest of it lies in the tree and the tree holds source
    of it. The suffix of one file is not that: a Python project with a browser script and no
    package.json declares no Node, and a version file or a compiler's settings in it are not a Node
    project's.

    Asked of the measured files (``tokens``) first. In a tree that declares the ecosystem its
    manifest is the verifier's and no measurement counts it, so where the measured files hold the
    source and no manifest, the directories that hold measured files and the ones above them are
    looked at for one (at most MAX_MANIFEST_DIRECTORIES of them, the top first)."""
    import os

    from . import ecosystems
    from .repository import is_skipped_dir
    from .verification import declared_ecosystems
    names = [name for name in tokens if isinstance(name, str)]
    if not ecosystems.has_source(names, ecosystem):
        return False
    if ecosystem in declared_ecosystems(names):
        return True
    directories = {PurePosixPath(*PurePosixPath(name).parts[:depth]).as_posix() if depth else ""
                   for name in names for depth in range(len(PurePosixPath(name).parts))}
    for directory in sorted(directories, key=lambda item: (item.count("/") + bool(item), item))[:MAX_MANIFEST_DIRECTORIES]:
        if any(is_skipped_dir(part) for part in PurePosixPath(directory).parts):
            continue
        try:
            listing = [entry.name for entry in os.scandir(Path(root) / directory) if entry.is_file(follow_symlinks=False)]
        except OSError:
            continue
        if ecosystem in ecosystems.declared(listing):
            return True
    return False


def survey(root, tokens, inputs=(), confirmed=(), deadline=None, python=True):
    """What ``carry=auto`` keeps of the repository at ``root`` and what else of it is compiled.

    ``tokens``: {path: tokens} of the files a rule may name, as the size measurement counts them
    (its source and configuration files: a Cython or Fortran file is configuration there and
    owned by no capability, and the manifest's ``carry`` can still name it). ``inputs``: the paths
    the preparation recipes declare they build from (files and directories), one list for each
    recipe; a flat list of paths is one recipe's (recipe_groups). ``confirmed``:
    libraries a host confirmed as kernel compilers after reading a hinted file (their decorators
    of any name count, for a device). ``deadline`` (time.monotonic): reading Python files after
    it is a TimeoutError, for a caller that must not wait on a large tree. ``python``: whether the
    job the tree is surveyed for holds Python source (its plan's selection, ecosystems.selection_has_python;
    a conversion, which has no selection yet, asks the files it measures). The compiled code
    that is listed for an owner to keep is the extension code of a Python project; in a project
    without Python source the files a compiler reads are its own code, which a job rewrites (a Go
    module, a Rust crate, a C library), and none is listed as compiled code. Device source is
    judged the same either way.

    Returns ``{"kept": {path: {"tokens", "by", "evidence"}}, "candidates": [...], "notes":
    [sentences], "hints": {library: [paths]}}``. ``notes`` say, in words a host passes on, where
    the rule could not judge compiled code: a declared input that is no path or names nothing,
    device source that no recipe declares. ``by`` is extension, device_source, build_file, python_kernel or
    package_init, and the evidence one sentence. A candidate is ``{"paths", "files", "tokens",
    "kind", "by_rule", "hint", "members"}`` (``members``: its files, for the caller; no report
    holds them): ``by_rule`` true for what is kept (so that the list says what
    ``carry=auto`` would keep when it was not asked for), false for the other compiled code and
    the hinted files, each group with the path to type (a directory where the group is all of
    its compiled or source files, else the files). A test file (repository.classify) is in
    neither. Without declared inputs no extension is known: compiled code is then a candidate,
    device source too, and only Python kernel files are kept."""
    root = Path(root)
    names = sorted(name for name in tokens if classify(name) != "test")
    recipes, not_paths = recipe_groups(inputs)
    compiled = [name for name in names if PurePosixPath(name).suffix.lower() in COMPILED]
    own_language = not python  # the files a compiler reads are this project's own code: no candidates of them
    kept, groups, notes = {}, [], []

    def keep(name, by, evidence):
        kept.setdefault(name, {"tokens": tokens[name], "by": by, "evidence": evidence[:MAX_EVIDENCE]})

    def group(paths, kind, by_rule, hint):
        """One candidate: the files ``paths`` of ``kind``, each named by the highest directory of
        which they are every file a path under ``carry=`` would take (so that the text to type
        keeps these files and no other), else by itself."""
        paths, taken = sorted(paths), set(paths)
        whole, asked = set(), set()
        for name in paths:
            for directory in map(str, PurePosixPath(name).parents):
                # Each directory is asked once: a group of thousands of files in a few directories would
                # otherwise walk every file of the repository for each of its own.
                if directory != "." and directory not in asked:
                    asked.add(directory)
                    if all(other in taken for other in names if _under(other, directory)):
                        whole.add(directory)
        outer = sorted(directory for directory in whole
                       if not any(_under(directory, other) and directory != other for other in whole))
        typed = outer + [name for name in paths if not any(_under(name, directory) for directory in outer)]
        groups.append({"paths": typed[:MAX_PATHS], "files": len(paths), "tokens": sum(tokens[name] for name in paths),
                       "kind": kind, "by_rule": by_rule, "hint": hint[:MAX_EVIDENCE], "members": paths,
                       # A list that every receipt, page and result holds is bounded: what it leaves out is counted.
                       **({"paths_left_out": len(typed) - MAX_PATHS} if len(typed) > MAX_PATHS else {})})

    # Compiled extensions. One recipe builds one extension: its declared inputs together, the files it names
    # one by one and the directories alike. (Before, each declared path was an extension of its own: a recipe
    # that lists its sources had "extensions" of one file each, so the quarter line and "as a whole" never
    # applied, and the C++ beside a kernel file was left to rewrite.) A file that inputs of several recipes
    # cover belongs to the recipe whose input is the deepest, the first of them where they are the same.
    extensions = {}
    for name in compiled:
        covering = [(-len(path), index) for index, paths in enumerate(recipes) for path in paths if _under(name, path)]
        extensions.setdefault(min(covering)[1] if covering else None, []).append(name)
    for home, members in sorted(extensions.items(), key=lambda pair: (pair[0] is None, pair[0] or 0)):
        device = [name for name in members if PurePosixPath(name).suffix.lower() in DEVICE]
        whole, share = sum(tokens[name] for name in members), sum(tokens[name] for name in device)
        percent = "%d%%" % round(100 * share / whole) if whole else "0%"
        where = None if home is None else _named(recipes[home])
        if home is not None and device and share >= DEVICE_SHARE * whole:
            said = "a compiled extension at the declared %s whose device source is %s of it" % (where, percent)
            for name in members:
                keep(name, "extension", said)
            # Its build files go with it, so that the capability of the extension can be kept as a whole: the
            # files its own recipe declares beside the sources, and the build scripts written in Python that lie
            # in its directories (a second setup.py inside the extension left the kernel capability "partly
            # rewritten" for one build script). Never the repository's own top-level build entry, which also
            # packages the code that is rewritten, and never a file another recipe declares.
            inside = {path for path in recipes[home] if path not in tokens}  # its directories
            built = [name for name in names if name not in members and "/" in name and (
                name in recipes[home] and PurePosixPath(name).suffix.lower() not in COMPILED
                or PurePosixPath(name).name in TABLES["build_files"] and any(_under(name, path) for path in inside))]
            for name in built:
                keep(name, "build_file", "a build file of the kept extension at the declared " + where)
            group([*members, *built], DEVICE_KERNEL, True, said)
            continue
        if device and home is not None:  # below the line: the device files themselves
            said = "device source (%s of the compiled extension at the declared %s: below a quarter, so the rest " \
                   "is not kept)" % (percent, where)
            for name in device:
                keep(name, "device_source", said)
            group(device, DEVICE_KERNEL, True, said)
        elif device:  # no recipe says that a build compiles it: for the owner to name, or for a recipe to declare
            group(device, DEVICE_KERNEL, False, "device source under no declared input of a recipe: declare the "
                  "recipe's inputs for carry=auto to judge it, or name the path")
        rest = [name for name in members if name not in device]
        if rest and not own_language:
            group(rest, COMPILED_CODE, False,
                  ("compiled code at the declared %s without device source" % where if not device else
                   "the compiled code around %s of device source at the declared %s" % (percent, where))
                  if home is not None else "compiled code under no declared input of a recipe")
    # What a host passes on where the rule could not judge compiled code as its owner meant it: an input that
    # is no path or names nothing, and device source that no recipe declares.
    for value in not_paths:
        notes.append("The declared input %r is no path of the repository (a pattern, an absolute path or one that "
                     "leaves the tree is not read): write the file or the directory, from the repository's top." % value)
    for paths in recipes:
        for path in paths:
            if not any(_under(name, path) for name in tokens) and not (root / path).exists():
                notes.append("The declared input %s names nothing of the repository: no file was judged by it." % path)
    loose = [name for name in extensions.get(None, ()) if PurePosixPath(name).suffix.lower() in DEVICE]
    if loose:
        notes.append("%d %s of device source (%d tokens) %s under no declared input of a preparation recipe%s: "
                     "carry=auto keeps a compiled extension only where a recipe declares what it builds from, so %s "
                     "listed as a candidate and not kept. Declare the recipe's inputs, or name the path under carry=."
                     % (len(loose), "file" if len(loose) == 1 else "files", sum(tokens[name] for name in loose),
                        "lies" if len(loose) == 1 else "lie", "" if recipes else " (no recipe declares any input)",
                        "it is" if len(loose) == 1 else "they are"))
    # Python files that are mostly kernel code.
    try:
        from .code_size import _tokenizer
        encoder = _tokenizer()
    except Exception:  # no tokenizer here: no share can be measured, and no Python file is named
        encoder = None
    compilers = {**TABLES["kernel_compilers"], **{library: {"names": _Every(), "why": "confirmed by the host"}
                                                  for library in confirmed if isinstance(library, str)}}
    parsed = {}
    for name in names if encoder is not None else ():
        if not name.endswith(".py"):
            continue
        _in_time(deadline)
        try:
            target = root / name
            if target.stat().st_size <= MAX_READ:
                parsed[name] = _Python(target.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            continue
    exported = _exported(parsed, compilers)
    python = [name for name in names if name.endswith((".py", ".pyi"))]
    roots = {PurePosixPath(name).parts[0].removesuffix(".py") for name in python} | {
        PurePosixPath(name).parts[1] for name in python
        if len(PurePosixPath(name).parts) > 2 and PurePosixPath(name).parts[0] in ("src", "python", "lib")}
    device_files, processor_files, hints, by_library = {}, {}, {}, {}
    for name, item in parsed.items():
        _in_time(deadline)
        found = kernel_code(item, exported.get(name, {}), encoder, compilers)
        if found and found["device_share"] >= KERNEL_SHARE and found["device_tokens"] >= MIN_KERNEL_TOKENS:
            device_files[name] = "%d%% kernel code for a device: %s" % (
                round(100 * found["device_share"]), "; ".join(found["evidence"]))
        elif found and found["share"] >= KERNEL_SHARE and found["kernel_tokens"] >= MIN_KERNEL_TOKENS:
            # Kernel code of which less than half of the file is for a device: it runs on any machine.
            processor_files[name] = "%d%% kernel code, %d%% of the file for a device: %s" % (
                round(100 * found["share"]), round(100 * found["device_share"]), "; ".join(found["evidence"]))
        elif not found:
            for hint in hinted(item, roots, encoder, compilers):
                hints.setdefault(name, hint)
                by_library.setdefault(hint["library"], []).append(name)
    for name, said in device_files.items():
        keep(name, "python_kernel", said)
    # The small __init__.py of a directory whose other source files are all kept: the directory can then be one
    # kept capability (in one project the two kernel packages each had an empty one, and stayed "rewritten").
    source = [name for name in names if name in python or name in compiled]
    for directory in sorted({str(PurePosixPath(name).parent) for name in device_files}):
        inside = [name for name in source if str(PurePosixPath(name).parent) == directory]
        init = [name for name in inside if PurePosixPath(name).name == "__init__.py" and name not in kept]
        others = [name for name in inside if name not in init]
        if init and others and all(name in kept for name in others) and tokens[init[0]] < MIN_KERNEL_TOKENS:
            keep(init[0], "package_init", "the small __init__.py of a directory whose other source files are all kept")

    def by_directory(found):
        directories = {}
        for name in found:
            directories.setdefault(str(PurePosixPath(name).parent), []).append(name)
        return sorted(directories.items())
    for directory, members in by_directory([name for name, entry in kept.items()
                                            if entry["by"] in ("python_kernel", "package_init")]):
        group(members, DEVICE_KERNEL, True, kept[next(name for name in members if kept[name]["by"] == "python_kernel")]["evidence"])
    for directory, members in by_directory(processor_files):
        group(members, PROCESSOR_KERNEL, False, processor_files[members[0]])
    for library, members in sorted(by_library.items()):
        first = hints[members[0]]
        group(members, HINTED, False, "the decorator %s of the library %s, which no table knows, covers %d%% of a file: "
              "read one file, and keep them when the decorated functions are kernels" % (
                  first["decorator"], library, round(100 * first["share"])))
    # What the tools of an ecosystem read as it is (the table project_files, by the files the table of
    # ecosystems names for it): kept like kernel code, for another reason, which the table gives.
    from . import ecosystems
    for ecosystem, why in sorted(TABLES.get("project_files", {}).items()):
        if not declares(root, tokens, ecosystem):
            # The tree declares no such project (a manifest and source of it, as the verifier asks): a
            # package.json beside the documents, a version file of another tool or a browser script in a
            # Python project makes no Node project, and such a repository is judged as it was.
            continue
        own = set(ecosystems.lock_files((ecosystem,))) | set(ecosystems.version_files((ecosystem,)))
        members = [name for name in names if name not in kept
                   and (ecosystems.verifier_owner(name) == ecosystem or PurePosixPath(name).name in own)]
        for name in members:
            keep(name, "project_file", why)
        if members:
            group(members, PROJECT_FILES, True, why)
    return {"kept": kept, "candidates": groups, "notes": notes,
            "hints": {library: sorted(members) for library, members in sorted(by_library.items())}}


def _in_time(deadline):
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("reading the tree for kernel code took longer than its caller waits")


class _Every:
    """The names of a library a host confirmed: every decorator of it counts."""

    def __contains__(self, name):
        return True
