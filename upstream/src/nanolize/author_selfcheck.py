# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A check an author can run on its own drafts before handing them in. It runs no test.

An author learns that a file does not compile, or that the frozen checks import a module or a
name its drafts do not provide, only after its drafts were integrated and compared: a whole round
for what the workspace alone could have told it. ``install`` puts two files into a workspace's
control directory: ``required-imports.json`` (what the frozen checks import from the project:
static_imports.required_imports, an interface list with no check name or test path) and
``selfcheck.py``, a script that needs nothing but Python:

    python .nanolize-rewrite/selfcheck.py

It does four things, and runs no test:

- it compiles every Python file of the workspace;
- it imports every public module of the drafts, in one child process: the modules the frozen
  checks import and those whose declarations the knowledge registers. An import that fails is
  reported with the error's type and the draft line it came from; one that fails for a
  dependency this interpreter does not have is listed apart. A failed import is for the author
  to look at and never decides the exit status: an extension module that is not built in an
  authoring workspace fails to import in correct drafts too;
- it compares the drafts' public names and their parameters with the declarations the frozen
  knowledge registers (its interface records, in the two wordings the understanding stage
  writes: a file's declaration inventory, and one public callable or class by its dotted name),
  says how many interface records it could and could not read, and lists the required modules
  and names the drafts lack;
- it lists the files that lie where no candidate takes a file from (UNDELIVERED, which the script
  of a Node selection holds too): those in a directory nanolize never inspects or measures, which
  the save refuses (rewrite.integrate, ``unmeasured``), and the build output directories at the top
  of the workspace, which it leaves out. An author learned of the first from a refused save and of
  the second not at all. Whether a module shadows another is not looked for: the names that count
  come from the checks and their environments, which the script does not read.

It reads only the workspace. ``--static`` leaves the imports out: then it executes none of the
drafts' code. Nothing of the verifier is read or touched: no check, no test, no baseline.

The verifier's own check (static_imports) is the authority, and the script never says more than it:
the verifier maps files to module names with the packaging the candidate declares (a src layout,
setuptools' package_dir), which the script does not read, so it takes a file under any leading
directories as the module its last path parts spell, treats a file larger than the verifier reads
as one that may define anything, and reports no missing import at all once the drafts declare
package_dir (a module may then live under another name's directory, and what it defines cannot
be told from here). What it lists is missing for the verifier too; a clean report is no promise
(tests/test_author_selfcheck.py holds the two against each other).

A compiled extension module is no Python file. The verifier counts one as a module a candidate has
where it is built, or where the packaging declares it and can still build it (static_imports:
_declared), and the script holds that rule in a copy: its ``standin`` and ``declared_extensions`` are
carried_joins.standin and static_imports.declared_extensions statement for statement (the tests hold
them together). So drafts whose extension is declared and not built are no longer sent back for a
missing import, and a declaration whose source files are all gone still is. A file the job keeps as
the original's is in every candidate and in no workspace, so the script takes a source file, or a
built module, at a path the contract lists among the carried files as there, and where that list is
cut, any source file. A built file is the module at its place from the roots the verifier knows
without package_dir, never by every end of its path: a binary that lies elsewhere stands in for
nothing. A ``setup.py`` or ``pyproject.toml`` that the job keeps as the original's is no draft either,
and it is the file that declares the extension: what it declares is read at the installation, from
the plan's own tree (_kept_packaging), and handed to the script beside it (KEPT_PACKAGING), which
holds those declarations to the same rule as the ones it reads itself. Before, the script listed such
an extension as missing in correct drafts, which is the false report this rule is there to take
away. A package_dir of such a kept file is handed on in the same way, where the verifier's own
reading of it (check_scope._aliases) puts a package elsewhere than at the top or under ``src/``,
the two places the script reads without it: the script then reports no missing import at all, as
it does where the drafts declare package_dir, instead of listing every module that lives under
another name's directory. A kept file that only says what the script reads anyway (the package
under ``src/``) leaves the script's list as it is, and a kept ``setup.cfg`` is not read: the
verifier does not read one either. Two cases are left in which the script lists what the verifier
does not: a ``pyproject.toml`` of the workspace under an interpreter older than Python 3.11, and a
kept packaging file that the installation could not take as the one the plan measured (it
changed, is gone, or the plan says nothing of it), which the handed file names (``unread``). The
script's first lines and the author's prompt say that a module may be listed though nothing is
wrong, and what to do.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import records
from .static_imports import required_imports

CONTROL = ".nanolize-rewrite"
REQUIRED, SCRIPT_NAME = "required-imports.json", "selfcheck.py"
# Beside them: the Python files the job keeps as the original's, every one (install). The contract lists the
# kept files for an author to read, and of many it lists only some (rewrite.MAX_CARRIED_PATHS): read from
# there, a kept module the list had no room for was reported as a missing import, exit status 1, and the
# author who then wrote the file had the whole of its output refused for a file at a kept path.
KEPT = "kept-modules.json"
# What the packaging the job keeps as the original's declares of extension modules, for the script.
KEPT_PACKAGING = "kept-extensions.json"

# What both scripts hold of the directories from which the save takes no file: one text, so that the two
# cannot differ. A script reads nothing but its workspace, so it carries a copy of the judge's names
# (repository.SKIP_DIRS and UNMEASURED_DIRS, rewrite.TOP_LEVEL_OUTPUT_DIRS, the control directory and
# repository.is_private_state) and of its rule (rewrite._directory_kind, as rewrite.integrate applies it to a
# workspace's files); tests/test_author_selfcheck.py holds the copy against them. It uses the script's ROOT,
# LISTED and os.
UNDELIVERED = r'''

# The directories from which the save takes no file, by the names and the rule it reads them with.
NOT_COPIED = {".git", ".nanolize", ".lma", "graphify-out", ".codegraph", ".ua", ".understand-anything", ".venv", "venv",
              "env", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build",
              "vendor", ".next", ".tox", ".nox", "site-packages", "target", ".nanolize-rewrite"}
UNMEASURED = {"build", "dist", "env", "target", "vendor", ".next"}  # of those, the ones that may hold real source
TOP_LEVEL_OUTPUT = {"build", "dist", "target", ".next"}             # at the top of the workspace: build output


def private(name):
    """Whether ``name`` is version control's or nanolize's own: no part of what an author hands in."""
    return name in {".git", ".nanolize-rewrite", ".nanolize", ".lma"} or name.startswith(".nanolize-")


def directory_kind(parts):
    """How the save reads the directory whose path from the top of this workspace is ``parts``:
    "unmeasured" (nanolize neither inspects nor measures it, and a file written there is refused),
    "output" (build output at the top level: left out of the candidate, without a refusal), "apart"
    (version control, nanolize's own files, caches and environments: neither delivered nor refused)
    or "normal"."""
    for index, part in enumerate(parts):
        if private(part):
            return "apart"
        if part not in NOT_COPIED:
            continue
        if part not in UNMEASURED:
            return "apart"
        if part == "env" and os.path.isfile(os.path.join(ROOT, *parts[:index + 1], "pyvenv.cfg")):
            return "apart"  # a virtual environment
        return "output" if index == 0 and part in TOP_LEVEL_OUTPUT else "unmeasured"
    return "normal"


def undelivered():
    """What lies in this workspace where no candidate takes a file from, as {key: paths}, a key only
    where there is a path: ``unmeasured_files``, the files in unmeasured directories, which the save
    refuses; ``not_delivered``, the build output directories at the top level that hold a file, which
    it leaves out."""
    refused, left_out = [], []
    for base, dirs, names in os.walk(ROOT):
        parts = [] if base == ROOT else os.path.relpath(base, ROOT).split(os.sep)
        kept = []
        for name in sorted(dirs):
            kind, path = directory_kind(parts + [name]), os.path.join(base, name)
            if kind == "output" and any(files for _, _, files in os.walk(path)):
                left_out.append("/".join(parts + [name]))
            elif kind in ("normal", "unmeasured") and not os.path.islink(path):
                kept.append(name)
        dirs[:] = kept
        if directory_kind(parts) == "unmeasured":
            refused += ["/".join(parts + [name]) for name in sorted(names) if not private(name)
                        and os.path.isfile(os.path.join(base, name)) and not os.path.islink(os.path.join(base, name))]
    found = {}
    for key, paths in (("unmeasured_files", refused), ("not_delivered", left_out)):
        if paths:
            found[key] = paths[:LISTED]
            if len(paths) > LISTED:
                found[key + "_not_listed"] = len(paths) - LISTED
    return found
'''

SCRIPT = r'''"""Check these drafts without running a test: python .nanolize-rewrite/selfcheck.py [--static]

1. Compiles every Python file here.
2. Imports every public module of these drafts in a child process (the modules the frozen checks
   import and those whose declarations the knowledge registers) and reports each import that
   fails. --static leaves this step out: then none of your code is executed.
3. Lists the modules and names that the frozen checks import (required-imports.json beside this
   file) and these drafts certainly do not provide (a carried file, named in contract.json, is
   provided: it is in every candidate and is not yours to write), and compares your public names and their
   parameters with the declarations the knowledge registers for each file (interface_differences:
   for you to confirm; the comparison counts them for the owner and does not fail on them).
4. Lists the files that lie where no candidate takes a file from, when there are any:
   unmeasured_files, those in a directory that nanolize neither inspects nor measures (vendor; env,
   unless it is a virtual environment; build, dist, target or .next below the top of the workspace),
   which the save refuses: move them; and not_delivered, the directories build, dist, target and
   .next at the top of the workspace that hold a file, which are build output and are left out.

A compiled extension module is provided like a Python file, and may define any name: a built one (a
file that ends in .so or .pyd, at the module's place from the top of this workspace or from src/),
and one that setup.py or pyproject.toml at the top of this workspace declares, unless every source
file its declaration names is missing (a carried file is not). What is read as a declaration in
setup.py: a call with a literal name of a class whose name ends in Extension from setuptools,
distutils, numpy.distutils, Cython, pybind11 or torch.utils.cpp_extension (BuildExtension is none),
of a class that setup.py derives from one, or of a name it assigns one to; and a literal .pyx path
given to Cython's cythonize. In pyproject.toml, which an interpreter older than Python 3.11 does not
read: the names under [tool.setuptools] ext-modules and [tool.maturin] module-name. An extension
module that is built any other way (a computed name, a pattern given to cythonize, a build that
neither file declares) may be listed as missing though nothing is wrong: write no Python file in its
place. A setup.py or pyproject.toml that is kept as the original's is not in this workspace: the
extension modules it declares, and whether its package_dir puts a package elsewhere than at the top
or under src/, stand in kept-extensions.json beside this script and count as what the files here
declare. A kept file that kept-extensions.json names under unread could not be read when this
script was installed: a module it declares (an extension module; with a package_dir of its own, any
module) may then be listed as missing though nothing is wrong: write no Python file in its place.

Exit status 1 when a file does not compile or a required import is missing, which the comparison
finds too, or a file lies in an unmeasured directory, which the save refuses. A failed import is
listed and does not decide the exit status: it can fail for a reason outside these drafts (an
extension module that is not built here). It runs no test and reads nothing outside this
workspace. A clean report is no promise: the comparison decides, and it knows your packaging
better.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SKIP = {".git", ".nanolize-rewrite", "__pycache__", ".venv", "venv", "env", "node_modules", "build", "dist", ".tox",
        ".pytest_cache", ".mypy_cache"}
LARGE = 2 * 1024 * 1024  # bytes; the comparison does not read a larger source file, and takes it to define anything
LISTED = 100             # entries of one kind a report names; the rest are counted
IMPORT_SECONDS = 600     # all imports together (--import-timeout N)
EXTENSIONS = (".so", ".pyd")  # how the file of a built extension module ends
# The modules whose classes make an extension module in a setup.py, and where Cython's cythonize comes from.
PACKAGING = ("setuptools", "distutils", "numpy.distutils", "Cython", "pybind11", "torch.utils.cpp_extension")
INVENTORY = re.compile(r"declaration/type inventory for (\S+?\.py)(?=[\s.,;:]|$)")
SIGNATURE = re.compile(r"Signature: ([A-Za-z_][\w.]*)\((.*)\)(?:\s*->.*)?$")
# The child that imports the modules, one after another, and says after each what it found.
IMPORTER = (
    "import importlib, json, os, sys, traceback\n"
    "root, names, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]\n"
    "found = {}\n"
    "for name in names:\n"
    "    with open(out, 'w') as stream:\n"
    "        json.dump({'started': name, 'found': found}, stream)\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "    except BaseException as error:\n"
    "        here = [frame for frame in traceback.extract_tb(error.__traceback__)\n"
    "                if os.path.abspath(frame.filename).startswith(root + os.sep)]\n"
    "        found[name] = {'error': type(error).__name__,\n"
    "                       'needs': getattr(error, 'name', None) if isinstance(error, ImportError) else None,\n"
    "                       'at': os.path.relpath(here[-1].filename, root).replace(os.sep, '/') + ':' + str(here[-1].lineno)\n"
    "                             if here else None}\n"
    "with open(out, 'w') as stream:\n"
    "    json.dump({'started': None, 'found': found}, stream)\n")


def python_files():
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(name for name in dirs if name not in SKIP and not name.startswith("."))
        for name in sorted(names):
            if name.endswith(".py"):
                yield os.path.relpath(os.path.join(base, name), ROOT).replace(os.sep, "/")


def standin(name, suffixes=EXTENSIONS):
    """The path of the Python file at whose place the file ``name`` stands, where it ends in one of
    ``suffixes`` and has a name before its first dot (pkg/core.cpython-311-x86_64-linux-gnu.so:
    pkg/core.py). None for any other file."""
    head, _, base = name.rpartition("/")
    stem = base.split(".", 1)[0]
    return (head and head + "/") + stem + ".py" if stem and base.endswith(suffixes) else None


def declared_extensions(setup, pyproject):
    """({dotted name: the source files each of its declarations names as literals}, the literal paths given
    to Cython's cythonize): the extension modules that the text of a setup.py and the parsed pyproject.toml
    (None: there is none) declare, by what the first lines of this file read as a declaration. Nothing
    is run. A call of a class that setup.py derives names no source file: its arguments are its own."""
    named, paths, origin, local = {}, [], {}, {}

    def dotted(node):
        """The dotted name a name or an attribute of one was imported as; None for anything else."""
        if isinstance(node, ast.Attribute):
            base = dotted(node.value)
            return base and base + "." + node.attr
        return origin.get(node.id) if isinstance(node, ast.Name) else None

    def makes(node):
        """2 where ``node`` is a class of PACKAGING that makes an extension module or a name the file
        assigns one to, 1 where it is a class the file derives from one, else 0."""
        if isinstance(node, ast.IfExp):
            return max(makes(node.body), makes(node.orelse))
        name = dotted(node) or ""
        if (name.endswith("Extension") and not name.endswith(".BuildExtension")
                and name.startswith(tuple(module + "." for module in PACKAGING))):
            return 2
        return local.get(node.id, 0) if isinstance(node, ast.Name) else 0

    def literals(node):
        items = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
        return [item.value for item in items if isinstance(item, ast.Constant) and isinstance(item.value, str)]

    try:
        nodes = list(ast.walk(ast.parse(setup))) if setup is not None else []
    except (SyntaxError, ValueError, RecursionError):
        nodes = []
    for node in nodes:
        if isinstance(node, ast.Import):  # ``import a.b`` binds a, ``import a.b as c`` binds c to a.b
            origin.update({alias.asname or alias.name.split(".")[0]: alias.name.split(".")[0] if not alias.asname else alias.name
                           for alias in node.names})
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            origin.update({alias.asname or alias.name: node.module + "." + alias.name for alias in node.names})
    for node in nodes:
        if isinstance(node, ast.ClassDef) and any(makes(base) for base in node.bases):
            local[node.name] = 1
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and makes(node.value)):
            local[node.targets[0].id] = max(makes(node.value), local.get(node.targets[0].id, 0))
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        given, made = {item.arg: item.value for item in node.keywords}, makes(node.func)
        name = given.get("name", node.args[0] if node.args else None)
        if made and isinstance(name, ast.Constant) and isinstance(name.value, str):
            named.setdefault(name.value, []).append(
                literals(given.get("sources", node.args[1] if len(node.args) > 1 else None)) if made == 2 else [])
        elif (dotted(node.func) or "").startswith("Cython.") and dotted(node.func).endswith(".cythonize") and node.args:
            paths.extend(literals(node.args[0]))
    tool = pyproject.get("tool") if isinstance(pyproject, dict) else None
    tables = [tool.get(key) if isinstance(tool, dict) else None for key in ("setuptools", "maturin")]
    listed = tables[0].get("ext-modules") if isinstance(tables[0], dict) else None
    for item in listed if isinstance(listed, list) else []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            sources = item.get("sources")
            named.setdefault(item["name"], []).append(
                [source for source in (sources if isinstance(sources, list) else []) if isinstance(source, str)])
    if isinstance(tables[1], dict) and isinstance(tables[1].get("module-name"), str):
        named.setdefault(tables[1]["module-name"], []).append([])
    return named, paths


def extension_modules():
    """The compiled extension modules a candidate of these drafts has, as the comparison counts them. A
    built one (a file that ends in .so or .pyd and is no link) and a literal .pyx path given to
    cythonize are the module at that place from the top of this workspace, and from src/ (the roots
    the comparison knows without a declared package_dir, under which this script reports nothing).
    One that setup.py or pyproject.toml at the top declares (declared_extensions) is the module of
    its dotted name where a source file its declaration names is there, or where it names none as a
    literal; a path that leads out of this workspace is not looked at. So is one that such a file
    declares which the job keeps as the original's: its declarations stand in kept-extensions.json. A file is there where it is
    here or is a carried file (contract.json: carried_files.paths); where that list names not every
    carried file, any source file may be one."""
    try:
        with open(os.path.join(HERE, "contract.json"), encoding="utf-8") as stream:
            kept = json.load(stream).get("carried_files") or {}
        kept, cut = {path for path in kept.get("paths") or [] if isinstance(path, str)}, bool(kept.get("paths_not_listed"))
    except (OSError, ValueError, AttributeError, TypeError):
        kept, cut = set(), False

    def text(name):
        path = os.path.join(ROOT, name)
        try:
            if os.path.isfile(path) and not os.path.islink(path) and os.path.getsize(path) <= LARGE:
                with open(path, encoding="utf-8") as stream:
                    return stream.read()
        except (OSError, UnicodeError):
            pass
        return None

    def inside(paths):
        return [path for path in paths if not os.path.isabs(path) and ".." not in path.split("/")]

    def there(path):
        try:
            return cut or os.path.normpath(path).replace(os.sep, "/") in kept or os.path.isfile(os.path.join(ROOT, path))
        except ValueError:
            return False

    try:
        import tomllib  # Python 3.11 and later
        pyproject = tomllib.loads(text("pyproject.toml") or "")
    except (ImportError, ValueError, RecursionError):
        pyproject = None
    try:
        named, paths = declared_extensions(text("setup.py"), pyproject)
    except RecursionError:  # an expression nested deeper than the reader follows: nothing is declared
        named, paths = {}, []
    try:  # what the packaging that the job keeps as the original's declares: that file is in no workspace
        with open(os.path.join(HERE, "kept-extensions.json"), encoding="utf-8") as stream:
            more = json.load(stream)
        for name, declarations in (more.get("named") or {}).items():
            named.setdefault(name, []).extend(declarations)
        paths = [*paths, *(more.get("paths") or [])]
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    found = {name for name, declarations in named.items()
             if any(not inside(sources) or any(map(there, inside(sources))) for sources in declarations)}
    places = [standin(path, (".pyx",)) for path in inside(paths) if there(path)]
    places += [standin(path) for path in sorted(kept)]  # a built module the job keeps as the original's
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(name for name in dirs if name not in SKIP and not name.startswith("."))
        places += [standin(os.path.relpath(os.path.join(base, name), ROOT).replace(os.sep, "/")) for name in sorted(names)
                   if not os.path.islink(os.path.join(base, name))]
    for place in filter(None, places):
        parts = place[:-3].split("/")
        parts = parts[:-1] if parts[-1] == "__init__" else parts
        found.update(".".join(parts[start:]) for start in ((0, 1) if parts[:1] == ["src"] else (0,)) if parts[start:])
    return found


def module_names(path):
    """Every module name this file could have: its path, and its path under any leading directories
    (src/, lib/python/, ...), since which of them is a source root is the packaging's to say."""
    parts = path[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return [".".join(parts[start:]) for start in range(len(parts))]


def carried():
    """The Python files the verifier puts into every candidate unchanged: every one of them, from
    kept-modules.json beside this script. Where that file is not there, the ones contract.json
    names (carried_files.paths), which of many kept files names only some. They are not among
    these drafts and are not yours to write (a draft at such a path is refused), so a module at
    one of them is provided, whatever a check imports from it."""
    try:
        with open(os.path.join(HERE, "kept-modules.json"), encoding="utf-8") as stream:
            paths = json.load(stream)
        if not isinstance(paths, list):
            raise ValueError("no list")
    except (OSError, ValueError):
        try:
            with open(os.path.join(HERE, "contract.json"), encoding="utf-8") as stream:
                paths = (json.load(stream).get("carried_files") or {}).get("paths") or []
        except (OSError, ValueError, AttributeError):
            return []
    return [path for path in paths if isinstance(path, str) and path.endswith(".py")]


def remapped():
    """Whether the drafts, or the packaging the job keeps as the original's (kept-extensions.json),
    declare package_dir: a module can then live under another name's directory."""
    for name in ("setup.py", "setup.cfg", "pyproject.toml"):
        try:
            with open(os.path.join(ROOT, name), encoding="utf-8") as stream:
                text = stream.read()
        except (OSError, UnicodeError):
            continue
        if "package_dir" in text or "package-dir" in text:
            return True
    try:  # the same of the packaging that the job keeps as the original's, which is in no workspace
        with open(os.path.join(HERE, "kept-extensions.json"), encoding="utf-8") as stream:
            return json.load(stream).get("package_dir") is True
    except (OSError, ValueError, AttributeError):
        return False


def defined(tree):
    names, opened = set(), False

    def target(node):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for item in node.elts:
                target(item)
        elif isinstance(node, ast.Starred):
            target(node.value)

    def visit(nodes):
        nonlocal opened
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                opened = opened or node.name == "__getattr__"
            elif isinstance(node, ast.Import):
                names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                opened = opened or any(alias.name == "*" for alias in node.names)
                names.update(alias.asname or alias.name for alias in node.names)
            elif isinstance(node, ast.Assign):
                for item in node.targets:
                    target(item)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                target(node.target)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                target(node.target)
                visit(node.body + node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        target(item.optional_vars)
                visit(node.body)
            else:
                for field in ("body", "orelse", "finalbody"):
                    body = getattr(node, field, None)
                    if isinstance(body, list):
                        visit(body)
                for handler in getattr(node, "handlers", []):
                    visit(handler.body)

    visit(tree.body)
    return names, opened


def parameters(arguments):
    """The parameter names of a def's arguments (an ast.arguments), in order, with * and ** marked."""
    names = [item.arg for item in arguments.posonlyargs + arguments.args]
    if arguments.vararg:
        names.append("*" + arguments.vararg.arg)
    names += [item.arg for item in arguments.kwonlyargs]
    if arguments.kwarg:
        names.append("**" + arguments.kwarg.arg)
    return names


BOUND = "bound"  # what a class body binds by assignment: offered, and what it is cannot be read here


def declared(tree):
    """The functions and methods a module declares: {qualified name: parameter names}; classes too, as None,
    and a name a class body binds otherwise (an assignment: an alias of a function, a wrapped one; an
    import; the target of a loop or a with) as BOUND."""
    found = {}

    def bind(target, prefix):
        if isinstance(target, ast.Name):
            found.setdefault(prefix + target.id, BOUND)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                bind(item, prefix)
        elif isinstance(target, ast.Starred):
            bind(target.value, prefix)

    def visit(nodes, prefix):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[prefix + node.name] = parameters(node.args)
            elif isinstance(node, ast.ClassDef):
                found.setdefault(prefix + node.name, None)
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.If, ast.Try)):
                visit(getattr(node, "body", []) + getattr(node, "orelse", []), prefix)
                if prefix:  # a class body: what its handlers and its finally bind is the class's too
                    visit([item for handler in getattr(node, "handlers", []) for item in handler.body]
                          + getattr(node, "finalbody", []), prefix)
            elif not prefix:
                continue  # a module's other bindings are read by defined()
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    bind(target, prefix)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                bind(node.target, prefix)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name != "*":
                        found.setdefault(prefix + (alias.asname or alias.name.split(".")[0]), BOUND)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                bind(node.target, prefix)
                visit(node.body + node.orelse, prefix)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        bind(item.optional_vars, prefix)
                visit(node.body, prefix)
    visit(tree.body, "")
    return found


def offers(have, name):
    """Whether a module's declarations offer a qualified name: it declares it, or a class body binds
    it or a name above it without a def (what such a name holds cannot be read here)."""
    return name in have or unread(have, name)


def unread(have, name):
    """Whether a class body binds ``name``, or a name above it, without a def."""
    parts = name.split(".")
    return any(have.get(".".join(parts[:cut])) == BOUND for cut in range(1, len(parts) + 1))


def public(name):
    """Whether a qualified name is part of a module's public interface: no private part, dunder methods aside."""
    parts = name.split(".")
    return all(not part.startswith("_") or (part.startswith("__") and part.endswith("__") and index == len(parts) - 1 and index)
               for index, part in enumerate(parts))


def call_parts(text):
    """``(dotted name, argument text)`` of a "name(arguments)" at the start of ``text``, the
    arguments up to the bracket that closes the first; None when it does not read as one."""
    head = re.match(r"([A-Za-z_][\w.]*)\(", text)
    if not head:
        return None
    depth = 0
    for index in range(head.end() - 1, len(text)):
        depth += text[index] in "([{"
        depth -= text[index] in ")]}"
        if depth == 0:
            return head.group(1), text[head.end():index]
    return None


def signature(arguments):
    """The parameter names of a declaration's argument text; None when it cannot be read."""
    try:
        return parameters(ast.parse("def f(" + arguments + "): pass").body[0].args)
    except (SyntaxError, ValueError, RecursionError):
        return None


def registered():
    """The declarations the frozen knowledge registers (its interface records), in the two wordings
    the understanding stage writes them in:

    - a file's inventory ("... declaration/type inventory for <path>" and "Signature: name(...)"
      lines): ``files`` {path: {qualified name: parameter names, or None when unreadable}};
    - one public name ("Public callable pkg.module.Name.method(...)", "Public class pkg.module.Name"):
      ``dotted`` {dotted name: parameter names, or None for a class or an unreadable signature}.

    ``read`` and ``not_read`` count the interface records in and not in one of these wordings: what
    is not read is not compared, and the report says how many that is."""
    files, dotted, read, not_read = {}, {}, 0, 0
    try:
        stream = open(os.path.join(HERE, "knowledge", "contracts.jsonl"), encoding="utf-8")
    except OSError:
        return {"files": files, "dotted": dotted, "read": 0, "not_read": 0}
    with stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("kind") != "interface" or not isinstance(record.get("statement"), str):
                continue
            statement = record["statement"]
            where = INVENTORY.search(statement)
            if where:
                read += 1
                names = files.setdefault(where.group(1), {})
                for row in statement.splitlines():
                    found = SIGNATURE.match(row.strip())
                    if found:
                        names[found.group(1)] = signature(found.group(2))
            elif statement.startswith("Public callable "):
                parts = call_parts(statement[len("Public callable "):])
                read += bool(parts)
                not_read += not parts
                if parts:
                    dotted[parts[0]] = signature(parts[1])
            elif re.match(r"Public class [A-Za-z_][\w.]*[A-Za-z0-9_](?=[\s.]|$)", statement):
                read += 1
                dotted.setdefault(re.match(r"Public class ([A-Za-z_][\w.]*[A-Za-z0-9_])", statement).group(1), None)
            else:
                not_read += 1
    return {"files": files, "dotted": dotted, "read": read, "not_read": not_read}


def interface_differences(declarations, bound=None):
    """Where the drafts' public names differ from what the knowledge registers: a registered file
    the drafts lack, a public name a file or module lacks, a public callable whose parameters
    differ. ``declarations``: {path: declared(tree)} of the drafts; ``bound``: {path: (the names
    the module binds at its top level, whether it may bind any name)}.

    A file's inventory is compared with the draft file at the same path, as the comparison counts
    signature changes. A dotted name is compared with the one draft module its longest leading
    part names, and only as far as that module itself shows: a name it defines is compared with
    its parameters; a name it merely binds (an import, an assignment), in the module or in a class
    body, is offered and is looked at no further; one it does not bind at all is missing. A
    registered callable that a class body binds without a def is listed under bound_not_compared:
    its parameters cannot be read here, and the comparison, which reads defs alone, counts it as a
    changed signature. Nothing is said where it cannot be told:
    two draft files that could be the module, a name without a module part, a module that only
    a file under other leading directories could be (lib/pkg/mod.py for pkg.mod: which directory
    is a source root is the packaging's to say), a part of a package that such a file could be,
    drafts or kept packaging that declare package_dir, a module that may bind any name (a star import, setattr, a
    module __getattr__: what it defines above may be bound anew below)."""
    known, bound, provided = registered(), bound or {}, set(carried())
    missing_files, missing_names, changed, bound_only, compared, seen = [], [], [], [], 0, set()
    for path, names in sorted(known["files"].items()):
        wanted = {name: value for name, value in names.items() if public(name)}
        if not wanted:
            continue
        if path not in declarations:
            if path not in provided:  # a carried file is in every candidate: not one these drafts lack
                missing_files.append(path)
            continue
        compared += 1
        have = declarations[path]
        if have is None:
            continue  # it did not compile: reported there
        for name, value in sorted(wanted.items()):
            seen.add((path, name))
            if not offers(have, name):
                missing_names.append({"file": path, "name": name})
            elif value is not None and unread(have, name):
                bound_only.append({"file": path, "name": name})
            elif value is not None and isinstance(have.get(name), list) and have[name] != value:
                changed.append({"file": path, "name": name, "registered": value, "found": have[name]})
    modules, possible, elsewhere = {}, set(), remapped()
    for path in declarations:
        name = importable_name(path)
        if name:
            modules.setdefault(name, []).append(path)
        possible.update(module_names(path))  # what the file could be under any leading directories
    for path in provided:  # a name of a carried module is not one these drafts lack
        possible.update(module_names(path))
    for name, value in sorted(known["dotted"].items()):
        parts = name.split(".")
        owner = next((cut for cut in range(len(parts) - 1, 0, -1) if ".".join(parts[:cut]) in modules), None)
        if owner is None:
            # No draft module, as this workspace imports it, is a leading part of the name. It is
            # missing only when no draft file could be one under another source root either.
            if (len(parts) > 1 and not elsewhere
                    and not any(".".join(parts[:cut]) in possible for cut in range(1, len(parts)))):
                missing_names.append({"module": None, "name": name})
            continue
        paths, inner = modules[".".join(parts[:owner])], ".".join(parts[owner:])
        if len(paths) != 1 or not public(inner) or (paths[0], inner) in seen:
            continue  # two files could be this module; or the name is private; or its file's inventory compared it
        path = paths[0]
        seen.add((path, inner))
        have, (names, opened) = declarations[path], bound.get(path, (set(), True))
        if have is None or opened:
            continue
        first = inner.split(".")[0]
        if first not in have:
            # Not bound here at all: missing, unless it may be a part of this package that lives
            # where this script does not look (another source root, a directory package_dir names).
            if first not in names and not elsewhere and ".".join(parts[:owner + 1]) not in possible:
                missing_names.append({"file": path, "name": inner})
            continue  # bound by an import or an assignment: offered, and what it is cannot be read here
        if not offers(have, inner):
            missing_names.append({"file": path, "name": inner})
        elif value is not None and unread(have, inner):
            bound_only.append({"file": path, "name": inner})
        elif value is not None and isinstance(have.get(inner), list) and have[inner] != value:
            changed.append({"file": path, "name": inner, "registered": value, "found": have[inner]})
    report = {"files_compared": compared, "records_read": known["read"], "records_not_read": known["not_read"]}
    for key, rows in (("missing_files", missing_files), ("missing_names", missing_names), ("changed_parameters", changed)):
        report[key] = rows[:LISTED]
        if len(rows) > LISTED:
            report[key + "_not_listed"] = len(rows) - LISTED
    if bound_only:  # only when there is one: offered, not compared, and counted as changed by the comparison
        report["bound_not_compared"] = bound_only[:LISTED]
        if len(bound_only) > LISTED:
            report["bound_not_compared_not_listed"] = len(bound_only) - LISTED
    return report


def importable_name(path):
    """The module name ``path`` is imported by with this workspace (and its src/) on the path; None
    for a file that no import statement names (a script with a dash, a private or setup file)."""
    parts = path[:-3].split("/")
    if parts[0] == "src" and len(parts) > 1 and os.path.isdir(os.path.join(ROOT, "src")):
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or parts[-1] in {"setup", "conftest", "__main__"} or not all(part.isidentifier() for part in parts):
        return None
    return None if any(part.startswith("_") for part in parts) else ".".join(parts)


def import_modules(names, seconds):
    """Import ``names`` in one child process; returns what failed, what only lacked a dependency
    of this interpreter, and the module the child was importing when it ended early (or None)."""
    roots = [path for path in (os.path.join(ROOT, "src"), ROOT) if os.path.isdir(path)]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join(roots + [os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else roots)}
    with tempfile.TemporaryDirectory() as scratch:
        listed, out = os.path.join(scratch, "names.json"), os.path.join(scratch, "found.json")
        with open(listed, "w") as stream:
            json.dump(names, stream)
        try:
            subprocess.run([sys.executable, "-B", "-c", IMPORTER, ROOT, listed, out], cwd=scratch, env=environment,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=seconds, check=False)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            with open(out) as stream:
                result = json.load(stream)
        except (OSError, ValueError):
            result = {"started": names[0] if names else None, "found": {}}
    own = {name.split(".")[0] for name in names}
    failed, lacking = [], {}
    for name, item in sorted(result["found"].items()):
        needs = item.get("needs")
        if item.get("error") == "ModuleNotFoundError" and needs and needs.split(".")[0] not in own:
            # A module that is none of the drafts' own: not installed here, and not the drafts' failure.
            lacking[needs.split(".")[0]] = lacking.get(needs.split(".")[0], 0) + 1
        else:
            failed.append({"module": name, "error": item.get("error"), "at": item.get("at"),
                           **({"needs": needs} if needs else {})})
    return failed, lacking, result.get("started")
''' + UNDELIVERED + r'''

def main():
    static = "--static" in sys.argv[1:]
    seconds = IMPORT_SECONDS
    if "--import-timeout" in sys.argv[1:-1]:
        try:
            seconds = max(1, int(sys.argv[sys.argv.index("--import-timeout") + 1]))
        except ValueError:
            pass
    modules, broken, declarations, bound = {}, [], {}, {}
    for path in python_files():
        declarations[path] = None
        try:
            with open(os.path.join(ROOT, path), encoding="utf-8") as stream:
                text = stream.read()
            tree = ast.parse(text, filename=path)
            compile(tree, path, "exec")
            names, opened = defined(tree)
            declarations[path] = declared(tree)
            opened = (opened or len(text.encode("utf-8")) > LARGE
                      or any(mark in text for mark in ("globals()", "__getattr__", "setattr(")))
        except (SyntaxError, ValueError, UnicodeError, RecursionError, OSError) as error:
            broken.append({"file": path, "line": getattr(error, "lineno", None), "error": type(error).__name__})
            names, opened = set(), True
        bound[path] = (names, opened)
        for name in module_names(path):
            found = modules.setdefault(name, [set(), False])
            found[0] |= names
            found[1] = found[1] or opened
    for path in carried():  # in every candidate, whatever it defines: nothing imported from it is missing
        for name in module_names(path):
            modules.setdefault(name, [set(), False])[1] = True
    for name in extension_modules():  # no Python file, and it may define any name
        modules.setdefault(name, [set(), False])[1] = True
    try:
        with open(os.path.join(HERE, "required-imports.json"), encoding="utf-8") as stream:
            required = json.load(stream)
    except (OSError, ValueError):
        required = []
    missing, elsewhere = [], remapped()
    for item in ([] if elsewhere else required):  # under package_dir nothing can be told from the paths alone
        module, names = item.get("module"), item.get("names") or []
        parent, _, leaf = (module or "").rpartition(".")
        if module not in modules:
            provided = parent in modules and (modules[parent][1] or leaf in modules[parent][0])
            if not provided:
                missing.append({"module": module, "names": []})
            continue
        known, opened = modules[module]
        lacking = [] if opened else [name for name in names if name not in known and module + "." + name not in modules]
        if lacking:
            missing.append({"module": module, "names": lacking})
    report = {"python_files": len(list(python_files())), "do_not_compile": broken, "missing_imports": missing,
              "required_modules": len(required)}
    if elsewhere:
        report["imports_not_checked"] = ("these drafts, or the packaging the job keeps as the original's, declare "
                                         "package_dir; the comparison reads it, this script does not")
    report["interface_differences"] = interface_differences(declarations, bound)
    nowhere = undelivered()
    report.update(nowhere)
    failed = []
    if static:
        report["imports"] = "not run (--static)"
    else:
        # The public modules: what the frozen checks import and what the knowledge registers
        # declarations for, as far as these drafts have the file and it compiles.
        unreadable = {item["file"] for item in broken}
        wanted = {item.get("module") for item in required if isinstance(item.get("module"), str)}
        files = {name: path for path in declarations if path not in unreadable
                 for name in [importable_name(path)] if name}
        public_files = set(registered()["files"]) & set(declarations)
        names = sorted(name for name, path in files.items() if name in wanted or path in public_files)
        failed, lacking, unfinished = import_modules(names, seconds) if names else ([], {}, None)
        report["imports"] = {"modules": len(names), "failed": failed[:LISTED]}
        if len(failed) > LISTED:
            report["imports"]["failed_not_listed"] = len(failed) - LISTED
        if lacking:
            report["imports"]["dependencies_not_installed_here"] = lacking
        if unfinished:
            report["imports"]["ended_while_importing"] = unfinished
        if failed or unfinished:
            report["imports"]["note"] = ("An import can fail for a reason that is not these drafts' (an extension "
                                         "module that is not built here, a dependency whose own import fails): "
                                         "look at each, and fix those your drafts cause.")
    print(json.dumps(report, indent=2))
    return 1 if broken or missing or "unmeasured_files" in nowhere else 0


if __name__ == "__main__":
    sys.exit(main())
'''


# The self-check of a workspace whose selected capabilities are all Node source (rewrite.selected_ecosystem):
# it has no Python draft to compile or import. SCRIPT above is what every other workspace gets. Why the compiler
# was not asked is said as it is: a job's workspace never holds the project's tsconfig.json, which is the
# verifier's, and it holds the installed packages wherever its runner lends them (dependencies: the sessions of
# the Claude runners find them in their workspace), so "no installed TypeScript" was not true of every job.
SCRIPT_NODE = r'''"""Check these drafts' types without running a test: python .nanolize-rewrite/selfcheck.py

Where this workspace holds a tsconfig.json at its top, an installed TypeScript (node_modules/typescript)
and a node on PATH, the project's own compiler checks the types of the files here and writes nothing
(tsc --noEmit, with incremental and composite builds off), and each error is listed by its file, line
and code (typescript). A job's authoring workspace holds no tsconfig.json at its top (the project's own
is the verifier's file), whether or not the job lends it the project's installed packages: the report
then names what is missing in one sentence, and the types are checked by the project's own checks after
the drafts are handed in. Write no tsconfig.json at the top yourself: it is the verifier's file, and the
save leaves one out of the candidate. Where the project has a tsconfig.json, it is among the files this
workspace is lent, and the report names it (reference_tsconfig): the compiler's options are read there.

It also lists the files that lie where no candidate takes a file from, when there are any:
unmeasured_files, those in a directory that nanolize neither inspects nor measures (vendor; env, unless
it is a virtual environment; build, dist, target or .next below the top of the workspace), which the
save refuses: move them; and not_delivered, the directories build, dist, target and .next at the top of
the workspace that hold a file, which are build output and are left out.

Exit status 1 when a file lies in an unmeasured directory, which the save refuses, and 0 otherwise: what
a compiler reports is for you to look at, and it can report a file that is not yours to write. It runs
no test and reads nothing outside this workspace.
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LENT = os.path.join(HERE, "reference", "tsconfig.json")  # the project's own, where it has one and it is lent
LISTED = 100           # errors a report names; the rest are counted
TYPES_SECONDS = 600    # the compiler's check of the whole workspace
# What the compiler needs here, each with the words for its absence, in the order a report names them.
NEEDED = ("no tsconfig.json at the top of this workspace", "no installed TypeScript (node_modules/typescript)",
          "no node on PATH")
NOT_ASKED = ": types are checked by the project's own checks after the save"
TYPE_ERROR = re.compile(r"^(?P<file>[^\s(][^(\n]{0,300})\((?P<line>\d+),\d+\): error (?P<code>TS\d+): ")
BUILD_INFO = "tsconfig.tsbuildinfo"  # what an incremental build writes beside its configuration


def typescript():
    """What the project's own TypeScript compiler says of the types of this workspace's files, where the
    workspace can run it; else why it was not asked. Nothing is written, and the workspace is as it was."""
    config = os.path.join(ROOT, "tsconfig.json")
    compiler = os.path.join(ROOT, "node_modules", "typescript", "bin", "tsc")
    node = shutil.which("node")
    missing = [words for words, there in zip(NEEDED, (os.path.isfile(config), os.path.isfile(compiler), node)) if not there]
    if missing:
        return {"run": False, "reason": ", ".join(missing) + NOT_ASKED}
    left = os.path.join(ROOT, BUILD_INFO)
    there = os.path.lexists(left)
    try:
        done = subprocess.run([node, compiler, "--noEmit", "--incremental", "false", "--composite", "false",
                               "--pretty", "false", "-p", config], cwd=ROOT, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=TYPES_SECONDS)
    except (OSError, subprocess.SubprocessError) as error:
        return {"run": False, "reason": "the compiler did not answer (" + type(error).__name__ + ")"}
    finally:
        if not there and os.path.isfile(left) and not os.path.islink(left):
            os.remove(left)  # written by this run: the workspace holds what it held
    found = [match.groupdict() for match in map(TYPE_ERROR.match, done.stdout.splitlines()) if match]
    errors = [{"file": item["file"].replace(os.sep, "/"), "line": int(item["line"]), "code": item["code"]} for item in found]
    report = {"run": True, "errors": len(errors), "first": errors[:LISTED]}
    if errors:
        report["note"] = ("The compiler's own messages are in its output: run it yourself for them. An error in a "
                          "file that is not yours to write is not yours to fix.")
    elif done.returncode:
        report["exit_code"] = done.returncode  # it ended with an error it did not report as a type error
    return report
''' + UNDELIVERED + r'''

def main():
    report = {"typescript": typescript()}
    if os.path.isfile(LENT):
        report["reference_tsconfig"] = os.path.relpath(LENT, ROOT).replace(os.sep, "/")
    nowhere = undelivered()
    report.update(nowhere)
    print(json.dumps(report, indent=2))
    return 1 if "unmeasured_files" in nowhere else 0


if __name__ == "__main__":
    sys.exit(main())
'''


def install(authoring, scope_evidence, plan=None):
    """Put the self-check and what it checks against into ``authoring``'s control directory; returns
    how many modules the frozen checks import from the project. With ``plan``, only the checks that
    run on a candidate count: those its selection retains, without the ones whose scope the baseline
    could not settle (they never run). A check of a capability the selection left out, or one that
    has to be adapted first, asks nothing of an author.

    It installs them again in a workspace an author has written (a change of contract, the next
    call in an implementation workspace): each file is replaced as a whole, so a link an author
    left in its place is replaced too and never written through."""
    control = Path(authoring) / CONTROL
    unsettled = {issue.get("check") for issue in (scope_evidence or {}).get("issues", []) if isinstance(issue, dict)}
    retained = None if plan is None else {check["name"] for check in plan["checks"]["retained"]} - unsettled
    required = required_imports(scope_evidence, retained)
    records.write_bytes(control / REQUIRED, (json.dumps(required, indent=1) + "\n").encode("utf-8"))
    node = False
    if plan is not None:
        from .rewrite import _node_selection
        node = _node_selection(plan)  # a plan that does not say what it selects gets the script every workspace got
    records.write_bytes(control / SCRIPT_NAME, (SCRIPT_NODE if node else SCRIPT).encode("utf-8"))
    # Every Python file the job keeps as the original's, from the plan: what the script takes as provided.
    # Without a plan nothing says which they are, and a list an earlier installation left would be another
    # plan's: it goes, and the script reads what the contract names.
    kept = None
    if plan is not None:
        from .capabilities import carried_paths
        try:
            kept = [path for path in carried_paths(plan) if path.endswith(".py")]
        except (KeyError, TypeError, AttributeError):
            kept = None
    if kept is None:
        (control / KEPT).unlink(missing_ok=True)
    else:
        records.write_bytes(control / KEPT, (json.dumps(kept, indent=1) + "\n").encode("utf-8"))
    # And what the packaging the job keeps declares of extension modules and of package_dir: without a plan,
    # or where the job keeps neither file, a list an earlier installation left goes, as the one above does.
    declared = None
    if plan is not None:
        try:
            declared = _kept_packaging(plan)
        except (KeyError, TypeError, AttributeError, OSError, ValueError):
            declared = None
    if declared is None:
        (control / KEPT_PACKAGING).unlink(missing_ok=True)
    else:
        records.write_bytes(control / KEPT_PACKAGING, (json.dumps(declared, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return len(required)


def _kept_packaging(plan):
    """What the ``setup.py`` and the ``pyproject.toml`` that the job of ``plan`` keeps as the original's
    declare, as the script takes it beside itself (KEPT_PACKAGING): ``{"named": {dotted name: the
    source files each declaration names}, "paths": the literal paths given to cythonize,
    "package_dir": whether one of them puts a package elsewhere than at the top or under src/,
    "unread": the kept ones that could not be taken}``. The first two are
    static_imports.declared_extensions, the reading the verifier has of a candidate's own packaging;
    the third is the verifier's reading of package_dir (check_scope._aliases: literal declarations
    of these two files, never ``setup.cfg``) held against the two places the script reads without
    one. None where the job keeps neither file. A kept file is in every candidate and in no
    workspace, so the script cannot read what it declares: it listed the extension as missing in
    correct drafts, and with a kept package_dir every module that lives under another name's
    directory. Read under the plan's own root, and only from a file that is still the one the plan
    measured (by its hash), as what a kept Python file binds is (rewrite._carried_names), and that
    is no larger than the verifier reads of a candidate (check_scope.MAX_SOURCE_BYTES): a file that
    changed, is gone, is larger or cannot be read declares nothing, and is named under ``unread``."""
    import hashlib
    import tempfile
    import tomllib
    from .capabilities import carried_paths
    from .check_scope import MAX_SOURCE_BYTES, _aliases
    from .static_imports import declared_extensions

    kept = {"setup.py", "pyproject.toml"} & set(carried_paths(plan))
    if not kept:
        return None
    root, measured = Path(plan["root"]), (plan.get("size_measurement") or {}).get("excluded_files", {})

    def text(name):
        if name not in kept or not root.is_absolute():
            return None
        try:
            if (root / name).stat().st_size > MAX_SOURCE_BYTES:
                return None
            data = (root / name).read_bytes()
            return data.decode("utf-8") if hashlib.sha256(data).hexdigest() == (measured.get(name) or {}).get("sha256") else None
        except (OSError, ValueError):  # ValueError: a text that is no UTF-8, a root no file system takes
            return None

    texts = {name: text(name) for name in sorted(kept)}
    try:
        pyproject = tomllib.loads(texts.get("pyproject.toml") or "")
    except (ValueError, RecursionError):
        pyproject = None
    try:
        named, paths = declared_extensions(texts.get("setup.py"), pyproject)
    except RecursionError:
        named, paths = {}, []
    try:
        with tempfile.TemporaryDirectory() as scratch:  # the verifier's reader takes a directory
            for name, said in texts.items():
                if said is not None:
                    Path(scratch, name).write_text(said, encoding="utf-8")
            aliases = _aliases(Path(scratch))
    except (OSError, ValueError, AttributeError, TypeError, RecursionError):  # nothing could be read of it
        aliases = {}

    def elsewhere(package, directory):
        """Whether ``directory`` is another place for ``package`` than the two the script reads without a
        declaration: the top of the workspace and src/ ("" is the root of every package)."""
        import posixpath
        place, here = posixpath.normpath(directory or "."), package.replace(".", "/")
        return place not in ((here, "src/" + here) if package else (".", "src"))
    return {"named": named, "paths": paths, "unread": sorted(name for name, said in texts.items() if said is None),
            "package_dir": any(elsewhere(package, directory) for package, directory in aliases.items())}
