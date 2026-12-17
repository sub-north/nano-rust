# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Imports a frozen check makes that a candidate tree cannot satisfy, read without running anything.

The frozen scope evidence lists what every check statically imports and which of those names were
files of the original (check_scope). A candidate that has no module of such a name, or whose
module defines no such top-level name, fails that check before any assertion runs; in three
measured runs that was most of what failed. This says so as soon as a candidate is integrated,
by the names the checks import: an interface a candidate has to offer, never an original path.

Only what is certain is reported: an unconditional import of a module no file of the candidate
provides, or of a name a module that exists does not define at its top level while nothing in it
(a star import, a module ``__getattr__``, ``globals()``) could provide the name another way.

A compiled extension module is a module a candidate has, and one that may define any name: a built
one that lies in the tree (carried_joins.standin: the one spelling of such a file's name), and one
that the packaging at the tree's top declares and can still build (_declared). Before, a check
whose test file says ``from pkg import _C`` had the candidate told that its ``pkg`` lacks ``_C``,
also where the built module lay beside the source: a push to write a Python file in its place. An
extension that is built in a way these two do not read is still reported; the author is told so
(the catalog's ``author.prompt.selfcheck``).

A test file of an ES-module project imports the project's files by their place (``../src/calc``).
The same is said of them (_node_missing): a file that a check's test imports and the candidate
does not have at that place, or a name the file that is there does not export, while nothing in
it could provide the name another way (``export * from``, ``module.exports =``, a file the
reader did not read to its end). The module is told as the test writes it, from the tree's top
(``src/calc``): the place a candidate has to offer, as a Python module's name is.
"""
from __future__ import annotations

import ast
import os
import tomllib
from pathlib import Path

from .check_scope import MAX_SOURCE_BYTES, _modules, _read
from .repository import is_private_state, is_skipped_dir

MAX_REPORTED = 50   # modules listed for one candidate
MAX_NAMES = 20      # names listed for one module
MAX_FILES = 20000
# What a baseline records of the classes its checks import (class_members): how many classes, and how
# many members of one. The record stands beside the results, so it is held to a few megabytes at most.
MAX_CLASSES = 500
MAX_MEMBERS = 200


def _python_files(root, built=None):
    """The candidate's Python files that can be imported: not environments or private state. A file
    is not left out for being named like a test: a production module can be (the inventory's own
    rule), and a real test's module name is its path under the tests directory, which no check
    imports as a project module. ``built`` (a list) is given the place of each built extension
    module the same walk passes, as the path of the Python file it stands for (carried_joins.standin;
    no link, as carried_joins reads the tree)."""
    from .carried_joins import standin
    found = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not is_skipped_dir(name) and not is_private_state(name)
                         and not Path(directory, name).is_symlink())
        for name in sorted(names):
            relative = Path(directory, name).relative_to(root).as_posix()
            if name.endswith(".py"):
                found.append(relative)
                if len(found) > MAX_FILES:
                    return found
            elif built is not None and standin(relative) and not Path(directory, name).is_symlink():
                built.append(standin(relative))
    return found


def _target_names(node, names):
    """Adds to the set ``names`` the names that the assignment target ``node`` binds: a name, the names in
    a tuple or a list, the name under a star (_defined, carried_joins._bound)."""
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            _target_names(item, names)
    elif isinstance(node, ast.Starred):
        _target_names(node.value, names)


def _defined(tree):
    """``(names, open)``: the names a module binds at its top level, and whether it may bind others."""
    names, opened = set(), False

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
                    _target_names(item, names)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                _target_names(node.target, names)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _target_names(node.target, names)
                visit(node.body + node.orelse)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        _target_names(item.optional_vars, names)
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


def _module_names(root, files, cache):
    """What the module in ``files`` (one name can map to several files) defines; open when unreadable."""
    names, opened = set(), False
    for relative in sorted(files):
        if relative not in cache:
            path = Path(root, relative)
            try:
                if path.stat().st_size > MAX_SOURCE_BYTES:
                    raise ValueError("too large")
                text = path.read_text(encoding="utf-8")
                # A module that writes its own namespace can define any name.
                cache[relative] = (*_defined(ast.parse(text)), any(mark in text for mark in ("globals()", "__getattr__", "setattr(")))
            except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError):
                cache[relative] = (set(), True, True)
        defined, star, dynamic = cache[relative]
        names |= defined
        opened = opened or star or dynamic
    return names, opened


# The modules whose classes make an extension module in a setup.py, and where Cython's cythonize comes from.
PACKAGING = ("setuptools", "distutils", "numpy.distutils", "Cython", "pybind11", "torch.utils.cpp_extension")


def declared_extensions(setup, pyproject):
    """``({dotted name: source files}, paths)``: the extension modules that packaging declares, each with
    the source files that each of its declarations names as literals (a list for every declaration of
    the name), and the literal paths given to Cython's ``cythonize``. Read from the text of a
    ``setup.py`` and the parsed ``pyproject.toml`` (None: there is none); nothing is run. The author's
    self-check holds a copy of this function and of PACKAGING (author_selfcheck.SCRIPT):
    tests/test_author_selfcheck.py holds the copy to it.

    In a ``setup.py`` a declaration is a call with a literal first argument or ``name=``, of a class whose
    name ends in ``Extension`` and that the file imports from a module of PACKAGING (``Extension``,
    ``CppExtension``, ``Pybind11Extension``; never ``BuildExtension``, which is a command), of a class the
    file derives from one (``class CMakeExtension(Extension)``), or of a name the file assigns one to
    (``extension = CUDAExtension if cuda else CppExtension``). Any other callee declares nothing, whatever
    its name ends in (``MarkdownExtension``). Its source files are the strings of its second argument or
    ``sources=``; a list that is computed names none, and neither does a call of a class the file
    derives, whose arguments are its own. In a ``pyproject.toml``: the tables of ``[tool.setuptools]
    ext-modules`` (``name``, ``sources``) and ``[tool.maturin] module-name``, which names no source file."""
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


def _declared(root):
    """The dotted names of the extension modules that the packaging at the top of the tree at ``root``
    declares (declared_extensions) and can still build: a declaration counts where one of the source
    files it names as literals is in the tree, and where it names none so (a computed list, a call of
    ``glob``: nothing says they are gone). One whose named sources are all gone builds nothing, and
    where every declaration of a module is such a one, the module is missing: an author that deleted
    the C source and left the declaration is told. A literal ``.pyx`` path given to ``cythonize``
    that is in the tree is the module at that path's place. A path that leads out of the tree is not
    looked at. Nothing is run."""
    from .carried_joins import standin

    def text(name):
        try:
            return _read(root, name)
        except (OSError, UnicodeError, ValueError):
            return None

    def inside(paths):
        return [path for path in paths if not Path(path).is_absolute() and ".." not in Path(path).parts]

    def there(path):
        try:
            return (root / path).is_file()
        except (OSError, ValueError):
            return False

    try:
        pyproject = tomllib.loads(text("pyproject.toml") or "")
    except (ValueError, RecursionError):
        pyproject = None
    try:
        named, paths = declared_extensions(text("setup.py"), pyproject)
    except RecursionError:  # an expression nested deeper than the reader follows: nothing is declared
        named, paths = {}, []
    found = {name for name, declarations in named.items()
             if any(not inside(sources) or any(map(there, inside(sources))) for sources in declarations)}
    places = [place for place in (standin(path, (".pyx",)) for path in inside(paths) if there(path)) if place]
    try:
        return found | set(_modules(root, {"inventory": places})) if places else found
    except (OSError, UnicodeError, SyntaxError, ValueError):
        return found


def _node_files(root):
    """The candidate's TypeScript and JavaScript source files, as _python_files finds its Python
    ones: not environments, installed packages or private state, and no declaration file."""
    from . import ecosystems
    from .repository import MODULE_SUFFIXES, module_file
    found = []
    for directory, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not is_skipped_dir(name) and not is_private_state(name)
                         and not Path(directory, name).is_symlink())
        for name in sorted(names):
            relative = Path(directory, name).relative_to(root).as_posix()
            if ecosystems.is_source(relative, ecosystems.NODE) and (
                    Path(name).suffix.lower() not in MODULE_SUFFIXES or module_file(root, relative)):
                found.append(relative)  # one with a module's suffix where the tree holds it as a module, as everywhere
                if len(found) > MAX_FILES:
                    return found
    return found


def _node_missing(checks, root):
    """missing_imports' items for the test files of an ES-module project: for each relative import
    that a check's test file makes of a file of the original (the scope evidence's ``paths``) and
    that loads something when the test runs, the file where the tree at ``root`` has none at the
    place the specifier names (``names`` empty), else the names the test takes that the file
    certainly does not export. Nothing is said where it cannot be said for certain: a test file
    or a target the reader did not read to its end, a target that hands on another module's
    names, and any target written as a CommonJS module (it names ``exports`` or ``module``): the
    reader does not read every form such a file hands out a name in."""
    import posixpath
    from . import ecosystems, es_modules
    wanted = {}
    for item in checks:
        for entry in item.get("imports", []):
            source, module = entry.get("source"), entry.get("module")
            if (not entry.get("conditional") and entry.get("paths") and isinstance(source, str)
                    and isinstance(module, str) and ecosystems.of_path(source) == ecosystems.NODE
                    and es_modules.is_relative(module)):
                wanted.setdefault((source, module), set()).add(item["name"])
    if not wanted:
        return []
    files, records = set(_node_files(root)), {}

    def record(path):
        """What the tree's file ``path`` holds (es_modules.read); None where it was not read to its end."""
        if path not in records:
            records[path] = None
            try:
                target = Path(root) / path
                if target.is_file() and not target.is_symlink() and target.stat().st_size <= MAX_SOURCE_BYTES:
                    text = target.read_text(encoding="utf-8")
                    found = es_modules.read(text, path)
                    # A file that writes ``exports`` or ``module`` may hand out names in forms the reader does
                    # not read (exports['a'] = …, Object.defineProperty(exports, …)): what it exports is not known.
                    found["commonjs"] = bool({"exports", "module"} & set(es_modules.names(text, path)))
                    records[path] = found if found.get("complete") else None
            except Exception:  # a reader without a parser: what it cannot take is a file nothing is said of
                pass
        return records[path]

    lacking = {}
    for (source, module), names in sorted(wanted.items()):
        told = posixpath.normpath(posixpath.join(posixpath.dirname(source), module))
        target = es_modules.resolve(module, source, files)
        if target is None:
            found = lacking.setdefault(told, {"names": set(), "checks": set(), "whole": True})
            found["whole"] = True
            found["checks"] |= names
            continue
        importer, held = record(source), record(target)
        if (importer is None or held is None or held["commonjs"]
                or any(item.get("name") in ("*", "=") or item.get("kind") == "commonjs" for item in held["exports"])):
            continue
        taken = {name["name"] for item in importer["imports"]
                 if item["specifier"] == module and not item["type_only"] and item["form"] in ("static", "reexport")
                 for name in item["names"] if not name.get("type_only") and name["name"] not in ("*", "=")}
        absent = taken - {item["name"] for item in held["exports"]}
        if absent:
            found = lacking.setdefault(told, {"names": set(), "checks": set(), "whole": False})
            found["names"] |= absent
            found["checks"] |= names
    return [{"module": module, "names": [] if found["whole"] else sorted(found["names"])[:MAX_NAMES],
             "checks": sorted(found["checks"])} for module, found in sorted(lacking.items())]


def missing_imports(scope_evidence, root):
    """``(items, omitted)``: each item is a module some checks import that the tree at ``root`` cannot
    provide (``names`` empty: no such module; otherwise the names it lacks) with those ``checks``.
    Python's modules first, then the files an ES-module project's tests import (_node_missing)."""
    root = Path(root)
    checks = [item for item in (scope_evidence or {}).get("checks", [])
              if isinstance(item, dict) and item.get("status") == "inspected"]
    project = {entry["module"] for item in checks for entry in item.get("imports", [])
               if entry.get("paths") and isinstance(entry.get("module"), str)}
    if not project:
        return [], 0
    node = _node_missing(checks, root)
    places = []  # of the built extension modules: laid out as the Python files are, by the tree's packaging
    try:
        modules = _modules(root, {"inventory": _python_files(root, places) + places})
    except (OSError, UnicodeError, SyntaxError, ValueError):
        # A tree whose packaging cannot be read is reported by the checks themselves.
        return node[:MAX_REPORTED], max(0, len(node) - MAX_REPORTED)
    cache, lacking, declared, built = {}, {}, [], set(places)

    def provided(parent, leaf):
        """Whether module ``parent`` exists and can hand out ``leaf``: None when ``parent`` is no module.
        A built extension module may define any name, also where a Python file of its name lies beside
        it: the import system takes the extension."""
        if parent not in modules:
            return None
        names, opened = _module_names(root, modules[parent], cache)
        return opened or leaf in names or parent + "." + leaf in modules or bool(modules[parent] & built)

    def extension(name):
        """Whether the tree's packaging declares the extension module ``name`` (_declared). Asked last, of
        a name that would be reported, so the packaging is read once and only for a tree that lacks
        something: it can take a report away and never adds one."""
        if not declared:
            declared.append(_declared(root))
        return name in declared[0]

    for item in checks:
        for entry in item.get("imports", []):
            name = entry.get("module")
            if entry.get("conditional") or not isinstance(name, str) or not name or name.startswith("."):
                continue
            parent, _, leaf = name.rpartition(".")
            if name in project:
                # A file of the original: a module here, or a name its parent package hands out.
                if name in modules or (parent and provided(parent, leaf)) or extension(name):
                    continue
                lacking.setdefault(name, {"names": set(), "checks": set()})["checks"].add(item["name"])
            elif parent in project and provided(parent, leaf) is False and not extension(name):
                found = lacking.setdefault(parent, {"names": set(), "checks": set()})
                found["names"].add(leaf)
                found["checks"].add(item["name"])
    # A module that is missing altogether lists no names: every name of it is missing with it.
    listed = [{"module": module, "names": [] if module not in modules else sorted(found["names"])[:MAX_NAMES],
               "checks": sorted(found["checks"])} for module, found in sorted(lacking.items())] + node
    return listed[:MAX_REPORTED], max(0, len(listed) - MAX_REPORTED)


MAX_REQUIRED = 2000


def class_members(scope_evidence, root, inventory):
    """{dotted name: the names it binds, sorted} for every class of the project that a check's import
    evidence names (``from pkg.specifiers import Specifier``: the entry ``pkg.specifiers.Specifier``),
    read from the tree at ``root`` and its production files ``inventory`` without running anything.

    For the baseline, where ``root`` is the original: when a check later fails on a candidate
    because an object of such a class, or the class, lacks an attribute, this is what says
    whether the original's class binds that attribute (repair_policy._named). A class is
    followed as a test spells it and has what its bases of the project bind
    (graph_contract.class_members): what the source certainly binds, not all that an object
    has. A name that leads to no class statement (a module, a function, a name outside the
    project) is left out, and so is everything beyond MAX_CLASSES classes (the first by the
    order of their dotted names are kept) and MAX_MEMBERS members of one (the first in the
    order of their names: capitals, then underscores, then small letters). A member that is
    left out is not named to a repair, whose error then says its type alone. A tree that cannot
    be read records nothing: the evidence is an aid to a repair, never a condition of a baseline."""
    from .graph_contract import class_members as members_of
    from .graph_contract import module_names
    names = sorted({entry["module"] for item in (scope_evidence or {}).get("checks", [])
                    if isinstance(item, dict) and item.get("status") == "inspected"
                    for entry in item.get("imports", [])
                    if isinstance(entry.get("module"), str) and entry["module"] and not entry["module"].startswith(".")})
    if not names:
        return {}
    try:
        sources = {}
        leading = {".".join(parts[:end]) for parts in (name.split(".") for name in names) for end in range(1, len(parts) + 1)}
        module_names(Path(root), {path for path in inventory if isinstance(path, str)}, leading, sources)
        lookup, found = members_of(sources), {}
        for name in names:
            bound = lookup(name) if len(found) < MAX_CLASSES else None
            if bound is not None:
                found[name] = sorted(bound)[:MAX_MEMBERS]
    except (OSError, ValueError, RecursionError, MemoryError):
        return {}
    return found


def required_imports(scope_evidence, retained=None):
    """What the frozen checks import from the project, whatever a candidate provides: each module
    that was a file of the original, with the names imported from it. The interface a candidate
    has to offer, for an author to check its own drafts against (author_selfcheck); no check name,
    no test path. ``retained`` (check names) keeps it to the checks a candidate has to pass: the
    scope evidence covers every declared check, those of capabilities a selection left out too."""
    checks = [item for item in (scope_evidence or {}).get("checks", [])
              if isinstance(item, dict) and item.get("status") == "inspected"
              and (retained is None or item.get("name") in retained)]
    project = {entry["module"] for item in checks for entry in item.get("imports", [])
               if entry.get("paths") and isinstance(entry.get("module"), str)}
    needed = {}
    for item in checks:
        for entry in item.get("imports", []):
            name = entry.get("module")
            if entry.get("conditional") or not isinstance(name, str) or not name or name.startswith("."):
                continue
            parent, _, leaf = name.rpartition(".")
            if name in project:
                needed.setdefault(name, set())
            elif parent in project:
                needed.setdefault(parent, set()).add(leaf)
    return [{"module": module, "names": sorted(names)[:MAX_NAMES]} for module, names in sorted(needed.items())][:MAX_REQUIRED]


def for_author(plan, found, statuses=None):
    """``found`` (missing_imports' items) as an author sees it: check aliases and capabilities, not check
    names. ``statuses`` (check name to its compared status) drops what a passed check shows is no gap.
    A count check (capabilities.count_checks) is no obligation an author is told, so none is named."""
    declarations = plan.get("manifest", {}).get("checks", [])
    kept = set(plan.get("selection", {}).get("kept", []))
    alias = {check.get("name"): ("check-" + str(index + 1), sorted(set(check.get("capabilities", [])) & kept))
             for index, check in enumerate(declarations)
             if (not set(check.get("capabilities", [])) or set(check.get("capabilities", [])) & kept)
             and check.get("count") is not True}
    listed = []
    for item in found or []:
        names = [name for name in item.get("checks", [])
                 if name in alias and (statuses is None or statuses.get(name) != "passed")]
        if names:
            listed.append({"module": item["module"], "names": list(item.get("names", [])),
                           "obligations": sorted((alias[name][0] for name in names), key=lambda value: int(value[6:])),
                           "capabilities": sorted({capability for name in names for capability in alias[name][1]})})
    return listed
