# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether the files a job keeps as the original's still fit the code its authors wrote, read without running anything.

A kept file (the manifest's ``carry``) is in every candidate byte for byte, beside code that an
author rewrote. Kept means the bytes. Whether the kept code still works there is another
question, and the only thing that asked it was an import probe at the delivery
(check_trial.carried_imports): it imports each kept module once, stops at the first name that is
gone, and sets a module aside that does not import in the original either. That is exactly a
backend for hardware this machine does not have, whose vendor package is absent: it fails on
both sides, so nothing ever looked at its joins.

check reads them: for each kept Python file, the names its module-level imports take from the
project's own modules whose files are not kept, and whether the candidate's tree still has a
module of that name that binds them. Nothing is imported and nothing runs, so a module that
cannot be imported here is read like any other, and every missing name of a file is found at
once. A miss is told to the author of the rewritten file (for_author: a kept file is never
edited); what is still missing at the delivery is a gap of it (job_tools.acceptance).

Only what is certain is reported, as static_imports does for the checks' imports: an import the
kept module makes unconditionally when it is imported (a statement of the module's own body: not
one under ``if`` or ``try``, not one inside a function), of a name the original's module provides
and the candidate's does not, while nothing in the candidate's module could provide it another
way: a construct of its syntax tree that makes names when the module runs (_opens: a module
``__getattr__``, a write to the module's own names, ``exec``), or a star import from a module
that has one or cannot be read. A word in a comment or a string opens nothing. What it does not see (GUARDS): a
name used as an attribute of an imported module, an import made conditionally or inside a
function, a module named by a string at run time, and what a name that is still there does.

compile_options is the second, weaker reading, for kept sources that a compiler reads: the
compile-option marks (OPTION) in the text of the build definitions, held against the original's.
The kept sources are compiled by a build file that an author may have written anew, and the same
bytes built without ``-O3`` are not the same code.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import re
from pathlib import Path

from .check_scope import MAX_SOURCE_BYTES, _modules
from .static_imports import _python_files, _target_names

MAX_MISSING = 200   # the missing names one report lists; it counts the rest
MAX_TOLD = 50       # the entries one author call is told, each with at most MAX_NAMES names
MAX_NAMES = 20
MAX_MARKS = 40      # the option marks one comparison lists on each side
GUARDS = ("byte-identical; names checked: every name a kept file imports unconditionally, at its module's top "
          "level, from a rewritten module was looked for in the candidate's source. imports counts the ones that "
          "could be decided, and none of those is missing unless missing names it; undecided counts the names of "
          "modules that may bind a name in a way the reader does not follow (a module __getattr__, a write to the "
          "module's own names through globals(), vars(), sys.modules or setattr on the module, exec, a star import "
          "from a module that does one of these or cannot be read, a built extension at the module's place), which "
          "are neither missing nor found: with one of them the status is undecided, not passed. "
          "Not checked: a name used as an attribute of an imported module, an import made conditionally or "
          "inside a function, a star import of the kept file, a name that the rewritten module itself imports from "
          "a module that lacks it, a module named by a string at run time, and the behaviour at the join, which "
          "is not verified here")
# A build definition, by its file name (lower case) or its suffix: what says how kept sources are compiled.
BUILD_NAMES = frozenset({"setup.py", "setup.cfg", "pyproject.toml", "cmakelists.txt", "meson.build", "makefile",
                         "gnumakefile", "build.bazel", "binding.gyp", "cargo.toml", "build.rs", "sconstruct", "wscript"})
BUILD_SUFFIXES = (".cmake", ".mk", ".bzl")
MAX_BUILD_FILES = 200
# The sources a compiler reads, by suffix: a job that keeps one compares the build definitions' options.
COMPILED = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".metal", ".cl", ".ocl", ".m",
            ".mm", ".rs", ".f", ".f90", ".pyx", ".pxd")
# A compile option that decides how fast, or for which processor, the compiled sources run, as a build
# definition writes it. A mark is the matched text: the comparison is of these words, nothing is built.
OPTION = re.compile(r"-O[0-3sg]\b|-Ofast\b|-f?fast-math\b|--use_fast_math\b|-march=[\w.+-]+|-mtune=[\w.+-]+"
                    r"|-mavx\w*|-msse[\w.]*|-mfma\b|-funroll-loops\b|-fopenmp\b|-flto\b|-DNDEBUG\b|-std=[\w+]+"
                    r"|(?<![\w/.-])-[DU][A-Za-z_]\w*|opt-level\s*=\s*\S+|CMAKE_BUILD_TYPE\s+\w+|-gencode\b|-arch=[\w.+-]+")
OPTIONS_NOTE = ("A hint and no gap. A comparison of words in the text of the build definitions that both trees hold at "
                "the same path, nothing is built: it does not see a build file one tree alone has, the list of "
                "sources, include directories, link libraries, an option a variable or an environment sets, or one "
                "moved into another file, and it reports an option that was only written another way.")


def kept(plan):
    """The files the plan keeps as the original's, as a set: the manifest's ``carry`` without the
    files that went with capabilities the selection leaves out (capabilities.carried_paths), which
    no candidate holds."""
    from .capabilities import carried_paths
    return set(carried_paths(plan))


# What stands in for a module that is no Python file (_standins): a built extension, by its suffix, and, in a
# job whose owner declared preparation recipes, a source a recipe can build into a module of that name.
EXTENSIONS = (".so", ".pyd")
BUILT_FROM = (".pyx", ".c", ".cc", ".cpp", ".cxx", ".cu", ".m", ".mm", ".rs", ".f", ".f90")
# How a module's own names (the dictionary globals() gives) and the module object are only read (_opens): any
# other use of them may bind a name.
_NAMES_READ = frozenset({"get", "keys", "values", "items", "copy", "__contains__", "__getitem__", "__len__", "__iter__"})
_READERS = frozenset({"__import__", "eval", "dict", "sorted", "list", "len", "set", "tuple", "iter", "frozenset",
                      "print", "isinstance", "repr", "str", "id", "type", "bool", "getattr", "hasattr", "dir",
                      "getmembers", "inspect.getmembers"})
_BLOCKS = ("body", "orelse", "finalbody", "handlers", "cases")


def _resolved(node, own, package):
    """The dotted module an ``import from`` statement takes its names from, a relative one read against
    the importing module ``own`` (``package``: its file is a package's ``__init__``); None where the
    statement names none that can be said (a relative import of a module without a name)."""
    base = node.module or ""
    if not node.level:
        return base or None
    if own is None:
        return None
    parts = own.split(".") if package else own.split(".")[:-1]
    if node.level - 1 > len(parts):
        return None
    return ".".join([*parts[:len(parts) - (node.level - 1)], *([base] if base else [])]) or None


def _imports(tree, own, package):
    """What the parsed module ``tree`` imports when it is imported, whatever else happens: the
    statements of its own body, as ``(module, name or None, line)``. ``own`` is the module's dotted
    name where the tree's layout gives it one and ``package`` whether its file is a package's
    ``__init__``: a relative import is resolved against them (_resolved), and left out where the
    module has no name. ``name`` None: the module itself is imported (``import pkg.core``)."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            found.extend((alias.name, None, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            base = _resolved(node, own, package)
            if base:
                found.extend((base, alias.name, node.lineno) for alias in node.names if alias.name != "*")
    return found


def _dotted(node):
    """``a.b.c`` for the expression ``node`` where it is a name or attributes of one; None otherwise."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _opens(tree, own=None):
    """Whether the parsed module ``tree`` (its dotted name ``own``, where it has one) holds a construct
    that can give the module a name which none of its statements shows: then a name it does not
    bind is undecided, and without one such a name is missing.

    Read in the syntax tree, wherever the construct stands in the file (a function the module
    calls when it is imported is the usual place of ``globals()[name] = ...``, and the reader
    follows no call):

    - ``exec(...)``;
    - a use that is no reading of the module's own names: of ``globals()``, of ``vars()`` or
      ``locals()`` at the module's top level, of ``vars(module)`` or ``module.__dict__``
      (``globals()[name] = ...``, ``globals().update(...)``, the dictionary handed to a call that
      is not known to only read it);
    - a use that is no reading of the module object, which is ``sys.modules[__name__]`` (any key
      but the literal name of another module), ``importlib.import_module(__name__)`` or
      ``__import__(__name__)``: ``setattr`` on it, an attribute of it that is assigned or
      deleted, the object handed to a call that is not known to only read it;
    - ``sys.modules[__name__] = ...`` (the key ``__name__`` or the module's literal name), which
      puts another object in the module's place. Under another key it registers another
      module, as a loader of plugins does, and opens nothing;
    - the same of a name that one of these was assigned to (``this = sys.modules[__name__]``).

    Before, a module was open as soon as its text held one of eight words (``importlib``,
    ``setattr(``, ``__dict__`` ...) anywhere: a comment, a docstring, ``import importlib.metadata``,
    ``self.__dict__.update`` in a class or ``setattr`` on some object made a name that is gone
    "undecided", and the check of it passed. A module-level ``__getattr__`` and a star import
    open a module too; _module reads those."""
    parent, nested, pending = {}, set(), [(tree, False)]
    while pending:
        node, inside = pending.pop()
        deeper = inside or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef))
        for child in ast.iter_child_nodes(node):
            parent[id(child)] = node
            if deeper:
                nested.add(id(child))
            pending.append((child, deeper))
    aliases = {}

    def this(key):
        """Whether the key of ``sys.modules`` is this module for certain: ``__name__`` or its literal name."""
        return (isinstance(key, ast.Name) and key.id == "__name__"
                or isinstance(key, ast.Constant) and own is not None and key.value == own)

    def kind(node):
        """"names" where the expression is the dictionary of the module's own names, "module" where
        it is the module object, None for anything else."""
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Call):
            called = _dotted(node.func)
            if called == "globals" and not node.args:
                return "names"
            if called in ("vars", "locals") and not node.args and not node.keywords:
                return None if id(node) in nested else "names"  # in a function or a class: that one's own names
            if called == "vars" and len(node.args) == 1 and kind(node.args[0]) == "module":
                return "names"
            if (called in ("importlib.import_module", "import_module", "__import__") and node.args
                    and isinstance(node.args[0], ast.Name) and node.args[0].id == "__name__"):
                return "module"
            return None
        if isinstance(node, ast.Subscript):
            holder, key = _dotted(node.value), node.slice
            if holder == "sys.modules":  # any key but the literal name of another module
                return None if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                                and own is not None and key.value != own) else "module"
            return "module" if holder == "modules" and this(key) else None
        if isinstance(node, ast.Attribute) and node.attr == "__dict__":
            return "names" if kind(node.value) == "module" else None
        return None

    nodes = list(ast.walk(tree))
    for _ in range(2):  # twice: a name assigned from a name that was assigned one
        for node in nodes:
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) else [])
            found = kind(node.value) if targets and node.value is not None else None
            for target in targets if found else []:
                if isinstance(target, ast.Name):
                    aliases.setdefault(target.id, found)

    def binds(node, found):
        """Whether the use made of ``node``, the module's names or the module object, may bind a name."""
        up = parent.get(id(node))
        if isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
            return this(node.slice)  # sys.modules[__name__] = ...: another object stands where the module was
        if isinstance(up, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and up.value is node:
            targets = up.targets if isinstance(up, ast.Assign) else [up.target]
            return not all(isinstance(target, ast.Name) for target in targets)  # a name for it: read where it is used
        if isinstance(up, (ast.Expr, ast.Compare, ast.BinOp, ast.FormattedValue)):
            return False  # also ``"%(name)s" % vars()`` and ``globals() | more``, which make a text or a new dictionary
        if isinstance(up, ast.Call) and any(node is argument for argument in up.args):
            called = _dotted(up.func)
            return not (called in _READERS or called == "vars" and found == "module")  # vars(module): its names
        if isinstance(up, ast.keyword):
            return up.arg is not None  # ``**globals()`` reads
        if found == "names":
            if isinstance(up, ast.Subscript) and up.value is node:
                return not isinstance(up.ctx, ast.Load)
            if isinstance(up, ast.Attribute) and up.value is node:
                return up.attr not in _NAMES_READ
            return not (isinstance(up, (ast.For, ast.AsyncFor, ast.comprehension)) and up.iter is node)
        if isinstance(up, ast.Attribute) and up.value is node:
            return up.attr != "__dict__" and not isinstance(up.ctx, ast.Load)  # its __dict__ is judged as the names
        return True

    for node in nodes:
        if isinstance(node, ast.Call) and _dotted(node.func) in ("exec", "builtins.exec"):
            return True
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            continue  # the name being assigned
        found = kind(node)
        if found and binds(node, found):
            return True
    return False


def _bound(tree, own=None, package=False):
    """``(plain, imported, stars)`` for the parsed module ``tree``: what it binds at its top level
    when it is imported, read so that a name the module may bind is never said to be missing.

    ``plain``: the names bound by something other than an ``import from``: a function, a class, an
    assignment (also one by ``:=`` anywhere in a statement of the module, and a capture of a
    ``match`` statement), a loop's or a ``with``'s target, an ``import``, and every name a
    ``global`` statement anywhere in the file declares (a function the module calls may bind
    it). In whatever block of the module the statement stands, but one under ``if
    TYPE_CHECKING``, which no import runs; a name a later ``del`` removes is none.
    ``imported``: {name: {(the module it is taken from, the name there)}} for the names bound by
    an ``import from`` alone: whether such a name is there depends on that module (check asks).
    ``stars``: the modules it takes every name from (``from m import *``), by dotted name; None
    for one that cannot be said (a relative one in a module without a name). What they give is
    read by _module, which has the tree's layout."""
    plain, imported, stars = set(), {}, []

    def visit(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                plain.add(node.name)
                continue
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
                visit(node.orelse)
                continue
            if isinstance(node, ast.Import):
                plain.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                source = _resolved(node, own, package)
                for alias in node.names:
                    if alias.name == "*":
                        stars.append(source)
                    else:
                        imported.setdefault(alias.asname or alias.name, set()).add((source, alias.name))
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        plain.discard(target.id)
                        imported.pop(target.id, None)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    _target_names(target, plain)
            elif isinstance(node, ast.AnnAssign):
                if node.value is not None:
                    _target_names(node.target, plain)
            elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor)):
                _target_names(node.target, plain)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        _target_names(item.optional_vars, plain)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    for inner in ast.walk(case.pattern):
                        name = getattr(inner, "name", None) if isinstance(inner, (ast.MatchAs, ast.MatchStar)) \
                            else getattr(inner, "rest", None) if isinstance(inner, ast.MatchMapping) else None
                        if isinstance(name, str):
                            plain.add(name)
                    visit(case.body)
            # A name bound by ``:=`` in any expression of the statement itself (its blocks are visited below).
            for field, value in ast.iter_fields(node):
                if field not in _BLOCKS:
                    for item in value if isinstance(value, list) else [value]:
                        if isinstance(item, ast.AST):
                            for inner in ast.walk(item):
                                if isinstance(inner, ast.NamedExpr):
                                    _target_names(inner.target, plain)
            for field in ("body", "orelse", "finalbody"):
                block = getattr(node, field, None)
                if isinstance(block, list) and not isinstance(node, ast.Match):
                    visit(block)
            for handler in getattr(node, "handlers", None) or []:
                visit(handler.body)

    visit(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            plain.update(node.names)
    return plain, {name: sources for name, sources in imported.items() if name not in plain}, stars


def _parsed(root, name):
    try:
        path = Path(root, name)
        if path.is_symlink() or path.stat().st_size > MAX_SOURCE_BYTES:
            return None
        return ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _module(root, modules, module, cache):
    """``(plain, imported, opened)`` for the module ``module`` of the tree at ``root`` (``modules``: its
    layout; a name that maps to several files is all of them), read once: _bound's names, and
    whether the module is open, which is that it may have a name the reader cannot see.

    Open: a file that cannot be read; a construct that makes names when the module runs (_opens);
    a ``__getattr__`` of the module, however it is bound; and a star import from a module that
    is open itself or that the reader cannot read (one of another project, an extension, one
    whose own star imports come back to this module). A star import from a module of the tree
    that can be read opens nothing: every name that module binds is taken to be given (``plain``),
    also one that a star import would leave out (an underscore name, one outside ``__all__``),
    since saying a name is there that is not is the error this reader may make. Before, every
    star import opened its module, so no name of it could ever be missing."""
    key = (str(root), module)
    if key in cache:
        return cache[key] or (set(), {}, True)  # None: being read, in a circle of star imports
    cache[key] = None
    plain, imported, opened = set(), {}, False
    for name in sorted(modules[module]):
        try:
            path = Path(root, name)
            if path.is_symlink() or path.stat().st_size > MAX_SOURCE_BYTES:
                raise ValueError("not read")
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names, taken, stars = _bound(tree, module, name.endswith("/__init__.py") or name == "__init__.py")
            made = _opens(tree, module)
        except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError, MemoryError):
            opened = True
            continue
        plain |= names
        for bound, sources in taken.items():
            imported.setdefault(bound, set()).update(sources)
        opened = opened or made
        for source in stars:
            if source is None or source == module or source not in modules:
                opened = True
            else:
                given, more, also = _module(root, modules, source, cache)
                plain |= given | set(more)
                opened = opened or also
    opened = opened or "__getattr__" in plain or "__getattr__" in imported
    cache[key] = (plain, {name: sources for name, sources in imported.items() if name not in plain}, opened)
    return cache[key]


def _original_files(plan):
    """The files of the original that ``plan`` names: its production files (``inventory``), those its
    capabilities own, the measured ones and the kept ones."""
    measured = plan.get("size_measurement") or {}
    return ({name for node in plan.get("capabilities") or [] if isinstance(node, dict) for name in node.get("files") or []
             if isinstance(name, str)}
            | {name for source in (plan.get("inventory"), measured.get("inventory")) for name in source or {}
               if isinstance(name, str)} | kept(plan))


def _layout(root, files, *more):
    """{module: files} for the Python ``files`` of a tree, as the packaging of the tree at ``root``
    and of each tree of ``more`` lays them out (check_scope._modules reads where a tree says its
    packages lie), and the dotted names above them: a package without an ``__init__`` is a name
    one can import all the same."""
    modules = {}
    for base in (root, *more):
        for module, found in _modules(Path(base), {"inventory": list(files)}).items():
            modules.setdefault(module, set()).update(found)
    return modules, {".".join(parts[:end]) for parts in (module.split(".") for module in modules) for end in range(1, len(parts))}


def _decide(modules, above, standins, root, cache, module, name, submodule):
    """Whether the tree at ``root`` (its layout ``modules`` and ``above``, _layout) gives an importer
    ``name`` of ``module`` (None: the module itself): "there", "missing" or "undecided".

    ``submodule``: the original had a module ``module.name``, so the import is of that module
    first: it is there when the tree has one (a file, a package, a directory of modules). Else
    the name is there when the module binds it. Bound by an ``import from`` of the module's own,
    it is only as good as where it is taken from: one taken from the module itself (``from .
    import core`` in a package's ``__init__``) needs the submodule, which is not there; one taken
    from elsewhere is taken to be there. Undecided, never missing: a name of a module that may
    bind any name (_module: open), and a module that is no Python file where an extension stands
    at its place (``standins``: _standins)."""
    def has(dotted):
        return dotted in modules or dotted in above

    whole = module if name is None else module + "." + name
    if (name is None or submodule) and has(whole):
        return "there"
    if name is None:
        return "undecided" if whole in standins else "missing"
    if module not in modules:
        return "undecided" if module in standins else "missing"
    plain, imported, opened = _module(root, modules, module, cache)
    if name in plain or has(whole):
        return "there"
    if name in imported:
        own = {there for source, there in imported[name] if source == module}
        return "there" if len(own) < len(imported[name]) or any(has(module + "." + there) for there in own) else "missing"
    return "undecided" if opened or whole in standins else "missing"


def _standins(tree, recipes=False):
    """The paths of the tree's files that can be a module this reader cannot read, each without
    its suffixes and with ``.py`` in their place: a built extension (EXTENSIONS: ``core.so``,
    ``core.cpython-311-x86_64-linux-gnu.so``, ``core.pyd``) and, with ``recipes`` (the job's owner
    declared preparation recipes, which may build one), a source that a recipe can build into a
    module of that name (BUILT_FROM: ``core.pyx``, ``core.c``).

    Before, every file of another kind with the module's stem stood in for it: an author who
    removed ``pkg/core.py`` and left ``pkg/core.md``, ``core.json`` or ``core.pyi`` made "the
    module is gone" undecided, and so did ``core.c`` in a job that builds nothing."""
    suffixes = EXTENSIONS + (BUILT_FROM if recipes else ())
    return sorted({found for found in (standin(name, suffixes) for name in _listed(tree)) if found})


def standin(name, suffixes=EXTENSIONS):
    """The path of the Python file at whose place the file ``name`` stands, where it ends in one of
    ``suffixes`` (a built extension module: EXTENSIONS) and has a name before its first dot: the path
    without its suffixes and with ``.py`` in their place (``pkg/core.cpython-311-x86_64-linux-gnu.so``:
    ``pkg/core.py``). None for any other file. It is the one spelling of this: the reading of the
    checks' imports asks here too (static_imports), and the author's self-check, a script that stands
    alone, holds a copy of this function, which tests/test_author_selfcheck.py holds to it."""
    head, _, base = name.rpartition("/")
    stem = base.split(".", 1)[0]
    return (head and head + "/") + stem + ".py" if stem and base.endswith(suffixes) else None


def check(plan, tree, original=None, recipes=False):
    """The joins between the kept files and the rewritten code in ``tree``, a candidate of ``plan``:
    ``{"checked_files", "imports", "undecided", "missing", "omitted", "not_read", "status",
    "guards"}``, or None where the manifest keeps no Python file.

    ``checked_files``: the kept Python files that were read; ``not_read``: those that could not be
    (not there, no UTF-8, no syntax: nothing is said of their imports). ``imports``: the names
    they import from modules of the project whose original file is not kept and of which the
    reader could say whether the candidate provides them; ``undecided``: the ones it could not
    (_decide), which are neither missing nor found. ``missing``: the decided ones the candidate
    does not provide, each ``{"carried_file", "imports_from", "module", "name"}``: the kept file,
    the original's file of the module it imports from (the rewritten file: what its author has
    to provide), the module's dotted name and the name (None: the module itself is imported and
    the candidate has none of that name). An entry with ``"left_out": True`` is the selection's
    doing and no author's: the module's original file belongs to capabilities the selection
    leaves out, so no candidate holds it. At most MAX_MISSING, ``omitted`` counts the rest.
    ``status``: failed with a missing name; else not_checked where no kept file could be read;
    else undecided where a name could not be decided (nothing is said to be missing, and not
    every name was found: before, such a result said passed, also where it had decided no name
    at all); else passed. ``recipes``: the job's owner declared preparation recipes, so a source
    that one of them can build may stand at a module's place (_standins).

    A module is the project's when one of the original's files (the plan's) is a module of that
    name. Both trees are read by the same layouts: the candidate's own packaging and, with
    ``original`` (the original's tree), the original's too, so that packaging an author wrote
    another way does not move every module. With ``original`` a name is held against the
    original's module too: one the original does not provide either was never there, and is no
    doing of the rewrite.

    A job that keeps TypeScript or JavaScript files (the node ecosystem's sources and
    declarations) has them read too (_node: the ES-module reader, by file paths and not by
    module names), and one that keeps source of a language neither reader knows (_other_files:
    Go, Rust, C) has it counted as not compared. Such a record is _joined's: the same keys, each
    count the sum over what was read, and beside them ``by_ecosystem`` (where a kept file of node
    was read) and ``not_compared``. A job that keeps only Python files has the record it had,
    key for key; None only where the manifest keeps none of these files."""
    carried = kept(plan)
    names = sorted(name for name in carried if name.endswith(".py"))
    node, other = _node_files(carried, tree), _other_files(carried)
    if not names and not node and not other:
        return None
    found = _python(plan, tree, original, recipes, carried, names) if names else None
    if not node and not other:
        return found
    return _joined(found, _node(plan, tree, original, carried, node) if node else None, other)


def _python(plan, tree, original, recipes, carried, names):
    """check for the kept Python files ``names``: the record a job that keeps only Python files has."""
    tree = Path(tree)
    roots = (tree,) if original is None else (tree, Path(original))
    try:
        here, above = _layout(roots[0], _python_files(tree), *roots[1:])
        before, earlier = _layout(roots[0], sorted(_original_files(plan)), *roots[1:])
        standins = set(_layout(roots[0], _standins(tree, recipes), *roots[1:])[0])
    except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError, MemoryError):
        return {"checked_files": 0, "imports": 0, "undecided": 0, "missing": [], "omitted": 0, "not_read": len(names),
                "status": "not_checked", "guards": GUARDS}
    named = {}  # a file of the candidate -> the shortest module name its layout gives it
    for module, files in here.items():
        for name in files:
            if name not in named or len(module) < len(named[name]):
                named[name] = module
    selected, owners = set((plan.get("selection") or {}).get("kept") or ()), {}
    for node in plan.get("capabilities") or []:
        for name in node.get("files") or [] if isinstance(node, dict) else []:
            owners.setdefault(name, set()).add(node.get("id"))
    cache, missing, read, decided, undecided = {}, [], 0, 0, 0
    for carried_file in names:
        parsed = _parsed(tree, carried_file)
        if parsed is None:
            continue
        read += 1
        for module, name, _ in _imports(parsed, named.get(carried_file), carried_file.endswith("/__init__.py")):
            # ``from pkg import core`` names the module pkg.core where the original has one: that file is the join.
            submodule = name is not None and (module + "." + name in before or module + "." + name in earlier)
            target = module + "." + name if name is not None and module + "." + name in before else module
            written = [path for path in sorted(before.get(target, ())) if path not in carried]
            if not written:
                continue  # no module of the project, or one whose file is kept too: the original's on both sides
            if original is not None and _decide(before, earlier, set(), Path(original), cache, module, name, submodule) == "missing":
                continue
            found = _decide(here, above, standins, tree, cache, module, name, submodule)
            undecided += found == "undecided"
            decided += found != "undecided"
            if found == "missing":
                owned = owners.get(written[0], set())
                missing.append({"carried_file": carried_file, "imports_from": written[0], "module": module, "name": name,
                                **({"left_out": True} if owned and not owned & selected else {})})
    missing = sorted({(item["carried_file"], item["module"], item["name"] or ""): item for item in missing}.values(),
                     key=lambda item: (item["carried_file"], item["module"], item["name"] or ""))
    return {"checked_files": read, "imports": decided, "undecided": undecided, "missing": missing[:MAX_MISSING],
            "omitted": max(0, len(missing) - MAX_MISSING), "not_read": len(names) - read,
            "status": "failed" if missing else "not_checked" if not read else "undecided" if undecided else "passed",
            "guards": GUARDS}


def _node_files(carried, tree=None):
    """The kept files of the node ecosystem, sources and declarations (a kept ``.d.ts`` names what it needs too).
    One with a TypeScript module's suffix is one of them where ``tree``, when it is given, holds it as a
    module (repository.module_file, the one rule for that suffix): a recording kept as ``clip.mts`` is no
    file to read."""
    from . import ecosystems
    from .repository import MODULE_SUFFIXES, module_file
    return sorted(name for name in carried if ecosystems.of_path(name) == ecosystems.NODE
                  and (tree is None or Path(name).suffix.lower() not in MODULE_SUFFIXES or module_file(tree, name)))


# The source of a language that imports code and that neither reader knows: what a source a compiler reads
# (COMPILED) and these hold may take names from the rewritten code. Styles, shell scripts and data are no such
# source: they are not "not compared", they have nothing of this kind to compare.
IMPORTING = COMPILED + (".go", ".java", ".kt", ".kts", ".scala", ".rb", ".swift", ".cs", ".php", ".dart",
                        ".vue", ".svelte", ".astro")


def _other_files(carried):
    """The kept files of a language neither reader knows and that imports code (IMPORTING), of no
    ecosystem of the table."""
    from . import ecosystems
    return sorted(name for name in carried if ecosystems.of_path(name) not in (ecosystems.PYTHON, ecosystems.NODE)
                  and name.lower().endswith(IMPORTING))


def python_project(plan):
    """Whether the plan's original files hold Python source and no source of the node ecosystem: such
    a project's records and sentences are what they were before kept TypeScript was read."""
    from . import ecosystems
    files = _original_files(plan)
    return ecosystems.has_python(files) and not ecosystems.has_source(files, ecosystems.NODE)


def reads(carried):
    """Whether check has anything to say of the kept files ``carried``: a Python or a node file to
    read, or a source of another language to name as not compared."""
    return any(name.endswith(".py") for name in carried) or bool(_node_files(carried) or _other_files(carried))


NODE_GUARDS = ("Kept TypeScript and JavaScript files were read by the ES-module reader, without a parser: every name "
               "a kept file imports by a relative specifier (static imports, type-only ones marked, side-effect "
               "imports, re-exports, require) from a file of the project that an author writes was looked for in "
               "the exports of the file the same specifier names in the candidate, following re-exports and export * "
               "inside the project. undecided also counts what the reader could not decide: a kept or a rewritten "
               "file it could not read to its end, an import or export of a form it does not know, a default or "
               "namespace import of a CommonJS module, a name of a module that assigns module.exports something "
               "other than a list of names, an export * from a package, and a value import that the candidate gives "
               "only as a type or a declaration (an interface, export type, declare, a .d.ts) without the original's "
               "tree to say the original gave a value (with it, such a name is missing; without it, it is missing "
               "where the kept file calls it or makes it with new). So a kept file that imports a class without type "
               "and uses it only as a type fails where the candidate makes it an interface: its import is a value "
               "import, and the candidate must keep a value of that name or the kept file's import must say type. A namespace import "
               "(import * as ns, import ns = require(), const ns = require()) is checked by the members the kept file "
               "takes of it (ns.foo); "
               "one it also uses in another way (handed on, indexed, exported) is undecided. Not checked: an import of a package or "
               "of a tsconfig alias, import() at run time, the names a require destructures and a require bound to no "
               "name (only its file is checked), and whether a name "
               "is still of the same type or does the same thing")
MAX_NOT_COMPARED = 20  # the kept files of another language a record names; it counts them all
_OPENS_EXPORTS = frozenset({"unterminated", "unbalanced", "export", "module_exports", "pattern"})


def _record(root, name, cache):
    """(es_modules.read of the file ``name`` of the tree at ``root``, its text), read once; None
    where it cannot be read."""
    from . import es_modules
    key = (str(root), name)
    if key not in cache:
        try:
            path = Path(root, name)
            stat = path.lstat()
            if path.is_symlink() or stat.st_size > MAX_SOURCE_BYTES:
                raise ValueError("not read")
            # Across checks too (the mainline asks before every decision): the same bytes under the same name are
            # not parsed again. Keyed by the bytes, not by the file's time, which may have whole seconds.
            data = path.read_bytes()
            known = (name, hashlib.sha256(data).digest())
            if known not in _READ:
                if len(_READ) >= MAX_READ:
                    _READ.clear()
                text = data.decode("utf-8")
                _READ[known] = (es_modules.read(text, name), text)
            cache[key] = _READ[known]
        except (OSError, UnicodeError, ValueError, RecursionError, MemoryError):
            cache[key] = None
    return cache[key]


_READ = {}        # (a file's name in the tree, the digest of its bytes) -> (record, text), across checks
MAX_READ = 4096   # files _READ holds; it starts again empty beyond


def _commonjs(record):
    """Whether a module's record is CommonJS's: it assigns ``module.exports`` or ``exports`` names."""
    return any(item["kind"] == "commonjs" or item["name"] == "=" for item in record["exports"])


TYPE_KINDS = ("interface", "type_alias")  # an export that is a type and nothing at run time
_DECLARE = re.compile(r"\bdeclare\b")


def _no_value(record, text, item, path):
    """Whether the export ``item`` of a file (its record and text, its path) gives nothing at run
    time: a type (TYPE_KINDS, ``export type``), a declaration file's export, a ``declare``d one, or
    a function that has signatures and no body."""
    from . import ecosystems
    if item["kind"] in TYPE_KINDS or item["type_only"] or ecosystems.is_declaration(path):
        return True
    line = (text.splitlines()[item["line"] - 1:item["line"]] or [""])[0]
    if _DECLARE.search(line[:item["column"]]) or item["local"] in _declared(text, path):
        return True  # declare on the export's own line, or on the statement that binds what it exports
    bodies = [function["body"] for function in record["functions"]
              if function["qualified"] == item["local"] and function["kind"] == "function"]
    return item["kind"] == "function" and bool(bodies) and all(body == "declaration" for body in bodies)


_DECLARING = ("const", "let", "var", "class", "function", "enum", "namespace", "module")


@functools.lru_cache(maxsize=256)
def _declared(text, path):
    """The names a file binds by a ``declare`` statement (``declare const x``, ``declare abstract class
    C``, ``export declare function f``), read from the reader's tokens: nothing of them is there at run
    time, whatever statement exports them."""
    from . import es_modules
    tokens, found = es_modules._Module(text, path).tokens, set()
    for index, token in enumerate(tokens):
        if token[:2] != ("name", "declare"):
            continue
        after = [item[1] for item in tokens[index + 1:index + 4]]
        while after and after[0] in ("abstract", "async"):
            after = after[1:]
        if len(after) >= 2 and after[0] in _DECLARING:
            found.add(after[1])
    return frozenset(found)


_RANK = {"there": 3, "undecided": 2, "type": 1, "missing": 0}


def _provides(root, files, name, wanted, cache, seen=frozenset()):
    """Whether the file ``name`` of the tree at ``root`` (its files ``files``) exports ``wanted``:
    "there" (a value: something at run time), "type" (only a type or a declaration: nothing at run
    time), "missing" or "undecided". A re-export is followed to the file it names inside the tree
    (one of a package is taken to be there); ``export *`` gives every name but ``default`` of its
    file, and of a package any name (undecided). Undecided, never missing: a file the reader cannot
    read to its end or with an export it does not know (_OPENS_EXPORTS), and a name of a module that
    assigns ``module.exports`` something it cannot list."""
    return _provided(root, files, name, wanted, cache, seen)[0]


def _imported(record, local):
    """(the import that binds ``local`` in a file, the name it takes there) for a static import of a
    specifier; None where no such import binds it."""
    for entry in record["imports"]:
        if entry["form"] in ("static", "require") and entry["specifier"]:
            for part in entry["names"]:
                if part["as"] == local:
                    return entry, part["name"]
    return None


def _provided(root, files, name, wanted, cache, seen):
    """_provides's answer and where the name is declared: (state, (file, name) or None). A name that
    two ``export *`` of the file give from two places, and that the file does not export itself,
    is ambiguous (TypeScript refuses it, and an ES module leaves it out): undecided."""
    from . import es_modules
    read = _record(root, name, cache)
    if read is None or name in seen:
        return ("undecided" if read is None else "missing"), None  # a circle of re-exports gives nothing more
    (record, text), seen = read, seen | {name}
    found, stars = [], []
    for item in record["exports"]:
        if item["name"] == wanted and item["kind"] == "reexport" and item["from"] is not None:
            source = es_modules.resolve(item["from"], name, files)
            state, origin = ((("there" if not es_modules.is_relative(item["from"]) else "missing"), None) if source is None
                             else ("there", (source, "*")) if item["local"] == "*"
                             else _provided(root, files, source, item["local"], cache, seen))
            found.append(("type" if item["type_only"] and state == "there" else state, origin))
        elif item["name"] == wanted and item["kind"] == "name" and _imported(record, item["local"]) is not None:
            # A name the file imports and exports again (import { x } from "./b"; export { x }): a re-export.
            entry, there = _imported(record, item["local"])
            source = es_modules.resolve(entry["specifier"], name, files) if es_modules.is_relative(entry["specifier"]) else None
            state, origin = ((("there" if not es_modules.is_relative(entry["specifier"]) else "missing"), None)
                             if source is None else ("there", (source, "*")) if there in ("*", "=")
                             else _provided(root, files, source, there, cache, seen))
            found.append(("type" if (entry["type_only"] or any(part["as"] == item["local"] and part["type_only"]
                                                                for part in entry["names"])) and state == "there"
                          else state, origin))
        elif item["name"] == wanted:
            found.append(("type" if _no_value(record, text, item, name) else "there", (name, wanted)))
        elif item["name"] == "*" and wanted != "default":
            if item["from"] is None or not es_modules.is_relative(item["from"]):
                stars.append(("undecided", None))
                continue
            source = es_modules.resolve(item["from"], name, files)
            if source is not None:
                state, origin = _provided(root, files, source, wanted, cache, seen)
                stars.append(("type" if item["type_only"] and state == "there" else state, origin))
    if not found:  # a name the file exports itself hides what an export * would give
        given = {origin for state, origin in stars if state in ("there", "type")}
        found = [("undecided", None)] if len(given) > 1 else stars
    best, origin = max(found, key=lambda pair: _RANK[pair[0]], default=("missing", None))
    if best == "there":
        return best, origin
    opened = (not record["complete"] or any(item["what"] in _OPENS_EXPORTS for item in record["undecided"])
              or any(item["name"] == "=" and item["kind"] == "commonjs" for item in record["exports"]))
    return ("undecided", None) if best == "undecided" or opened else (best, origin)


def _node_decide(root, files, importer, specifier, wanted, cache):
    """Whether the tree at ``root`` (its files ``files``) gives ``importer`` the name ``wanted`` of
    the file ``specifier`` names (None: the file itself; ``*`` or ``=``: the module as a whole):
    _provides's answer. A declaration file that stands where a JavaScript file of the same name is
    may describe that file's values: its "type" is undecided there."""
    from . import ecosystems, es_modules
    target = es_modules.resolve(specifier, importer, files)
    if target is None:
        return "missing"
    if wanted is None or wanted == "=":
        return "there"
    read = _record(root, target, cache)
    if read is None:
        return "undecided"
    if wanted in ("*", "default") and _commonjs(read[0]):
        return "undecided"  # what a default or namespace import of CommonJS is depends on how it is compiled
    found = "there" if wanted == "*" else _provides(root, files, target, wanted, cache)
    if found == "type" and ecosystems.is_declaration(target):
        stem = re.sub(r"\.d\.[mc]?ts$", "", target)
        if any(stem + suffix in files for suffix in (".js", ".mjs", ".cjs", ".jsx")):
            return "undecided"
    return found


def _called(calls, local):
    """Whether the calls of a file (es_modules.calls) show ``local`` used as a value: called, made
    with ``new``, or a member of it called."""
    return any(call["name"] == local or call["name"].startswith(local + ".") for call in calls)


def _members(text, path, local):
    """(the members a file takes of the namespace ``local`` (``ns.foo``, ``ns?.foo``), whether it
    uses ``local`` in another way too: hands it on, indexes it, exports it). The import that binds
    it is no use. Read from the reader's tokens (es_modules._Module: strings and comments skipped)."""
    from . import es_modules
    module, members, other = es_modules._Module(text, path), set(), False
    for tokens in [module.tokens, *module.aside]:
        for index, token in enumerate(tokens):
            if token[0] != "name" or token[1] != local:
                continue
            before = tokens[index - 1] if index else None
            if before is not None and before[1] in (".", "?.", "as", "import", "const", "let", "var"):
                continue  # a member of something else, or the import or the binding of a require itself
            after = tokens[index + 1:index + 3]
            if len(after) == 2 and after[0][1] in (".", "?.") and after[1][0] == "name":
                members.add(after[1][1])
            else:
                other = True
    return members, other


def _required_as(text, path, line, column):
    """The name ``const m = require(...)`` (``let``, ``var``) binds, for the require call at ``line`` and
    ``column`` of a file; None for a require that is destructured, unbound or a part of a longer expression."""
    from . import es_modules
    offset = sum(len(part) for part in text.splitlines(keepends=True)[:line - 1]) + column
    tokens = es_modules._Module(text, path).tokens
    index = next((number for number, token in enumerate(tokens) if token[2] == offset), None)
    if index is None or index < 3 or tokens[index - 1][1] != "=" or tokens[index - 2][0] != "name" \
            or tokens[index - 3][1] not in ("const", "let", "var"):
        return None
    after = tokens[index + 1:index + 5]  # require ( "x" ) and then the end of the statement, not .member or more
    return tokens[index - 2][1] if len(after) < 4 or after[3][1] in (";", ",") or after[3][4] else None


def _node(plan, tree, original, carried, names):
    """check for the kept node files ``names``: {"checked_files", "imports", "type_only",
    "undecided", "incomplete", "missing", "not_read"}, ``missing`` entries as check's with the
    file path as the module and ``"type_only": True`` for a name only a type position needs.
    A file of the project is a file of the original (its tree, or the plan's files without it).

    A value import (no ``type``) needs a value: where the candidate gives the name only as a type
    or a declaration (_provides "type") and the original's file gave a value, it is missing,
    whatever the kept file does with it. Without the original's tree to say so, it is missing when
    the kept file calls it or makes it with ``new`` (_called) and undecided otherwise. A type-only
    import, or a name the original gave only as a type too, is satisfied by either."""
    from . import ecosystems, es_modules
    tree = Path(tree)
    files = set(_listed(tree))
    before = set(_listed(Path(original))) if original is not None else _original_files(plan) | set(carried)
    selected, owners = set((plan.get("selection") or {}).get("kept") or ()), {}
    for node in plan.get("capabilities") or []:
        for name in node.get("files") or [] if isinstance(node, dict) else []:
            owners.setdefault(name, set()).add(node.get("id"))
    cache, missing, read, decided, typed, undecided, incomplete, absent = {}, [], 0, 0, 0, 0, 0, []
    for carried_file in names:
        found_file = _record(tree, carried_file, cache)
        if found_file is None:
            continue
        record, text = found_file
        read += 1
        calls = None
        if not record["complete"] or any(item["what"] in ("specifier", "import", "export") for item in record["undecided"]):
            incomplete += 1  # it may import more than the reader lists
        for entry in record["imports"]:
            if entry["form"] == "dynamic" or not es_modules.is_relative(entry["specifier"]):
                continue
            written = es_modules.resolve(entry["specifier"], carried_file, before)
            if written is None or written in carried or ecosystems.of_path(written) != ecosystems.NODE:
                continue  # no source file of the project, or one that is kept too: the original's on both sides
            wanted = [(item["name"], item["as"], entry["type_only"] or item["type_only"]) for item in entry["names"]] \
                or [(None, None, False)]
            if entry["form"] == "require" and not entry["names"]:
                bound = _required_as(text, carried_file, entry["line"], entry["column"])
                if bound:  # const m = require("./a"): its members, as of import m = require("./a")
                    wanted = [("=", bound, False)]
            if _node_decide(tree, files, carried_file, entry["specifier"], None, cache) == "missing":
                owned = owners.get(written, set())
                if (entry["form"] == "static" and entry["names"] and all(entry["type_only"] or part["type_only"]
                                                                          for part in entry["names"])
                        and owned and not owned & selected):
                    # Types only, of a file the selection leaves out: nothing at run time needs it, and no author
                    # writes it. Not missing; the edition does not type-check as a whole (type_only_absent).
                    absent.append({"carried_file": carried_file, "imports_from": written})
                    continue
                wanted = [(None, None, False)]  # the file is gone: the one entry, as a Python module that is gone
            for name, local, type_only in wanted:
                then = (_node_decide(Path(original), before, carried_file, entry["specifier"], name, cache)
                        if original is not None else None)
                if then == "missing":
                    continue
                found = _node_decide(tree, files, carried_file, entry["specifier"], name, cache)
                if found == "there" and name in ("*", "=") and local and entry["form"] != "reexport":
                    # A namespace (``import * as ns``, ``import ns = require()``): each member the kept file takes
                    # of it is a name it imports, and ``local`` becomes ``ns.member`` for _called.
                    members, other = _members(text, carried_file, local)
                    wanted.extend((member, local + "." + member, type_only) for member in sorted(members))
                    if not other:
                        continue  # its members say all it needs
                    found = "undecided"  # also used in a way the reader cannot follow: not every member is known
                if found == "type":
                    if type_only or then == "type":
                        found = "there"
                    elif then == "there":
                        found = "missing"  # the original gave a value: a type or a declaration in its place is none
                    else:
                        calls = es_modules.calls(text, carried_file) if calls is None else calls
                        found = "missing" if local and _called(calls, local) else "undecided"
                undecided += found == "undecided"
                decided += found != "undecided"
                typed += bool(type_only) and found != "undecided"
                if found == "missing":
                    owned = owners.get(written, set())
                    missing.append({"carried_file": carried_file, "imports_from": written, "module": written, "name": name,
                                    **({"type_only": True} if type_only else {}),
                                    **({"left_out": True} if owned and not owned & selected else {})})
    return {"checked_files": read, "imports": decided, "type_only": typed, "undecided": undecided, "incomplete": incomplete,
            "missing": missing, "not_read": len(names) - read, "absent": absent}


def _joined(python, node, other):
    """One record of check for a job that keeps more than Python files: ``python`` (_python's or
    None), ``node`` (_node's or None) and the kept files of another language ``other``. The counts
    are the sums; ``by_ecosystem`` holds each one's where a node file was kept; ``not_compared``
    counts and names (at most MAX_NOT_COMPARED) the files of another language. ``status``: failed
    with a missing name; else not_checked where no kept file was read; else undecided where a name
    or a kept file's imports could not be decided; else passed. The files of another language do
    not move it: ``not_compared`` says them, and a job that keeps only such files is not_checked.
    ``type_only_absent`` ({files, imports, listed}) counts the type-only imports of files that the
    selection leaves out and no candidate holds: no gap, since nothing needs them at run time, but
    the edition does not type-check as a whole."""
    missing = [*((python or {}).get("missing") or []), *((node or {}).get("missing") or [])]
    omitted = (python or {}).get("omitted", 0)
    keys = ("checked_files", "imports", "undecided", "not_read")
    total = {key: sum((part or {}).get(key, 0) for part in (python, node)) for key in keys}
    if python is not None and node is None:
        found = dict(python)  # Python's record as it is, and what was not compared beside it
    else:
        unique = {}
        for item in missing:  # a name imported as a type and as a value: the value's entry
            key = (item["carried_file"], item["module"], item["name"] or "")
            if key not in unique or unique[key].get("type_only") and not item.get("type_only"):
                unique[key] = item
        missing = sorted(unique.values(), key=lambda item: (item["carried_file"], item["module"], item["name"] or ""))
        open_ones = total["undecided"] + (node or {}).get("incomplete", 0)
        found = {**{key: total[key] for key in ("checked_files", "imports", "undecided")}, "missing": missing[:MAX_MISSING],
                 "omitted": omitted + max(0, len(missing) - MAX_MISSING), "not_read": total["not_read"],
                 "status": "failed" if missing else "not_checked" if not total["checked_files"]
                 else "undecided" if open_ones else "passed",
                 "guards": GUARDS + (". " + NODE_GUARDS if node is not None else "")}
    if node is not None:
        found["by_ecosystem"] = {
            **({"python": {key: python[key] for key in keys} | {"missing": len(python["missing"]) + python["omitted"]}}
               if python is not None else {}),
            "node": {key: node[key] for key in (*keys, "type_only", "incomplete")} | {"missing": len(node["missing"])}}
    absent = (node or {}).get("absent") or []
    if absent:
        found["type_only_absent"] = {
            "files": len({item["imports_from"] for item in absent}), "imports": len(absent),
            "listed": sorted(absent, key=lambda item: (item["carried_file"], item["imports_from"]))[:MAX_NOT_COMPARED]}
    if other:
        found["not_compared"] = {"files": len(other), "listed": other[:MAX_NOT_COMPARED]}
    return found


def for_author(plan, found, capabilities=None):
    """``found`` (check's report) as an author call for ``capabilities`` is told it (None: a call for
    the whole selection, which is told every entry an author can do something about): the
    missing names whose rewritten file one of those capabilities owns, by kept file and module,
    ``[{"carried_file", "module", "names", "capabilities"}]`` (``names`` empty: the module itself
    is missing; ``capabilities``: the kept capabilities that own the rewritten file). Never a
    name of a module the selection left out (``left_out``): no call writes that capability. At
    most MAX_TOLD entries. [] where nothing is missing or none of it is this call's."""
    selected = set((plan.get("selection") or {}).get("kept") or ())
    owners = {}
    for node in plan.get("capabilities") or []:
        if isinstance(node, dict) and node.get("id") in selected:
            for name in node.get("files") or []:
                owners.setdefault(name, set()).add(node["id"])
    wanted, grouped = (None if capabilities is None else set(capabilities)), {}
    for item in (found or {}).get("missing") or []:
        owned = owners.get(item["imports_from"], set())
        if item.get("left_out") or wanted is not None and not owned & wanted:
            continue
        entry = grouped.setdefault((item["carried_file"], item["module"]), {
            "carried_file": item["carried_file"], "module": item["module"], "names": [], "capabilities": sorted(owned)})
        if item["name"] is not None and len(entry["names"]) < MAX_NAMES:
            entry["names"].append(item["name"])
    return [grouped[key] for key in sorted(grouped)][:MAX_TOLD]


def digest(found):
    """What is missing in ``found`` as one sorted tuple: two candidates with the same one lack the same names."""
    return tuple((item["carried_file"], item["module"], item["name"] or "") for item in (found or {}).get("missing") or [])


def _build_files(root):
    found = []
    for name in _listed(root):
        base = name.rsplit("/", 1)[-1].lower()
        if base in BUILD_NAMES or base.endswith(BUILD_SUFFIXES):
            found.append(name)
            if len(found) >= MAX_BUILD_FILES:
                break
    return found


def _listed(root):
    """The files of the tree at ``root`` by relative path, sorted, without environments, private state and links."""
    import os

    from .repository import is_private_state, is_skipped_dir
    found = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not is_skipped_dir(name) and not is_private_state(name)
                         and not Path(directory, name).is_symlink())
        found.extend(Path(directory, name).relative_to(root).as_posix() for name in sorted(names)
                     if not Path(directory, name).is_symlink())
    return found


def _marks(root, files):
    """The compile-option marks (OPTION) in the build definitions ``files`` of the tree at ``root``."""
    marks = set()
    for name in files:
        try:
            path = Path(root, name)
            if path.stat().st_size <= MAX_SOURCE_BYTES:
                marks.update(" ".join(mark.split()) for mark in OPTION.findall(path.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            continue
    return marks


def compile_options(plan, tree, original):
    """Whether the compile-option marks of the build definitions (BUILD_NAMES, BUILD_SUFFIXES) differ
    between the original's tree and the candidate ``tree``, for a job that keeps a source a
    compiler reads (COMPILED): ``{"status": "same" or "differ", "only_in_original",
    "only_in_delivery", "build_files": {"original", "delivery", "compared"}, "note"}``; None where
    no such source is kept, a tree cannot be read, or no build definition is at the same path in
    both. The kept sources are the original's bytes, and what compiles them may be an author's
    file: an option the original set and the delivery does not (``-O3``, ``--use_fast_math``, a
    define) changes what the same bytes become.

    Only the build definitions that both trees hold at the same path are compared
    (``compared``): held whole against the candidate, the original's build files of documents,
    tools and capabilities the selection left out made every one of their options "only in the
    original" (on the one recorded delivery with kept compiled sources, five of six build files
    were such). A hint, as OPTIONS_NOTE says: a comparison of words, at most MAX_MARKS listed on
    each side."""
    if original is None or not any(name.lower().endswith(COMPILED) for name in kept(plan)):
        return None
    try:
        old, new = _build_files(Path(original)), _build_files(Path(tree))
        both = sorted(set(old) & set(new))
        if not both:
            return None
        before, after = _marks(Path(original), both), _marks(Path(tree), both)
    except OSError:
        return None
    gone, added = sorted(before - after), sorted(after - before)
    return {"status": "differ" if gone or added else "same", "only_in_original": gone[:MAX_MARKS],
            "only_in_delivery": added[:MAX_MARKS],
            "build_files": {"original": len(old), "delivery": len(new), "compared": len(both)}, "note": OPTIONS_NOTE}
