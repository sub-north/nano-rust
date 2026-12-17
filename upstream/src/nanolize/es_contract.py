# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the users of an ES-module project rely on, as far as its own files show: a conversion's evidence.

graph_contract.propose reads this for TypeScript and JavaScript as it reads ``__all__``, entry points and
the names a test uses for Python:

- an export that a file outside the production source (a test, an example, a script, a configuration
  file) takes from a source file: by its name, and every export of the file where it takes the whole
  module (a namespace, ``import()``, ``require``). A CommonJS file whose ``module.exports`` is one value
  has one export, the module itself, written ``=``;
- a source file such a file imports for what it does when it loads (``import "./register"``): the file
  stays at its path, in words, since no name of it is taken;
- every export of the files that the ``package.json`` at the root names as the package's entry points
  (``exports``, ``main``, ``module``, ``browser``, ``types``, ``typings``), and the files it names as
  commands (``bin``). A path into a build directory is looked up as the source file it is built from.

A specifier that is no path is followed as the import table follows it (es_imports.Project: the package's
own name and its workspaces', the ``paths`` of the tsconfig.json at the root, a ``#name`` of the
package.json's ``imports``), and where that leads to a file a build makes, to the source file of that name
(``followed``). Where one of these names no source file, and where a specifier is written as an alias
(ALIASES) that nothing gives, the import is not followed: it is listed (``unfollowed``), and every
capability it could reach keeps its structure, in words (``unfollowed_capabilities``): the files whose
path ends as the specifier does, or, where none does, every capability of such source. Nothing is
declared internal for an import nobody could follow. Any other bare specifier is a package, declared by
the package.json or brought by one that is.

A name is fixed for the file it is taken from, as a user writes the import (the barrel, where the user
names the barrel). Its entry goes to the capability that owns the file which defines it, found through the
re-exports of barrel files, so that the author who rewrites the definition keeps the name, and to the
capability that owns the file it is taken from, which has to go on exporting it. A private name (it, or a
part of its file's path, starts with an underscore) that a test takes is fixed like any other and listed
apart: a project's test command runs all its test files, so leaving the check out for one name would
leave nothing that verifies the rewrite.

What is fixed of a class or of a namespace is its name: its members are not listed.
Nothing is run, and nothing is concluded from a file that could not be read: it is listed.
"""

import json
import posixpath
from pathlib import Path, PurePosixPath

from . import ecosystems, es_modules
from .records import read_object

MAX_SOURCE_BYTES = 2 * 1024 * 1024  # of one file that is read
MAX_LISTED = 100  # what a report names of one kind; more is counted
BUILT = ("dist", "build", "lib", "out", "esm", "cjs", "es")  # where a package's entry points lie once it is built
ENTRY_FIELDS = ("main", "module", "browser", "types", "typings")
DEPENDENCIES = ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies")
SOURCE = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
WRITTEN = (".d.ts", ".d.mts", ".d.cts", *SOURCE)  # the endings an entry point is written with
ALIASES = ("@/", "~", "$")  # how a specifier begins that stands for a place of the project by its own configuration
WHOLE = "="  # the export that is the module itself (module.exports = value), as the reader names it
# The contract of a capability that an import nobody followed could reach. %s: the specifiers.
UNFOLLOWED_STANDS = ("Everything its source files export, under the names and at the paths the original has them: a "
                     "test or a script of the project imports %s, which was not followed to a file and may take any of it.")
# A name a user takes that no entry can name (es_entry: a declaration file's, or of a path with white space or
# a colon in it): what holds the author instead, in words.
UNNAMED_ENTRY = "The export %s of the file %r, under that name and at that path (stated here: no entry of the list of exports can name it)."
EFFECT_ENTRY = "The file %s stays at its path: a test or a script of the project imports it for what it does when it loads."
# The modules Node itself has: an import of one is no file of the project and no dependency to declare.
BUILTIN = frozenset("assert async_hooks buffer child_process cluster console constants crypto dgram diagnostics_channel dns "
                    "domain events fs http http2 https inspector module net os path perf_hooks process punycode querystring "
                    "readline repl stream string_decoder sys timers tls trace_events tty url util v8 vm wasi worker_threads "
                    "zlib test sqlite sea".split())


class _Files:
    """The project's files as the reader has them, each read once, and what each exports."""

    def __init__(self, root, every, inventory):
        self.root, self.every, self.inventory = Path(root), every, inventory
        self.records, self.shapes, self.all, self.found, self.unreadable = {}, {}, {}, {}, []

    def record(self, path):
        if path not in self.records:
            found = None
            if ecosystems.of_path(path) == ecosystems.NODE:
                target = self.root / path
                try:
                    if not target.is_symlink() and target.stat().st_size <= MAX_SOURCE_BYTES:
                        found = es_modules.read(target.read_text(encoding="utf-8"), path)
                except (OSError, UnicodeError):
                    found = None
                if found is None:
                    self.unreadable.append(path)
            self.records[path] = found
        return self.records[path]

    def shape(self, path):
        """What a file exports by itself: (own: {name: (kind, type only)}, taken: {name: (the file of the project
        it comes from, its name there, type only)}, stars: the files of the project it re-exports whole)."""
        if path not in self.shapes:
            own, taken, stars = {}, {}, []
            record = self.record(path)
            for item in record["exports"] if record else ():
                name, source = item["name"], item["from"]
                target = None if source is None else es_modules.resolve(source, path, self.every)
                if source is None:
                    own.setdefault(name, (item["kind"], item["type_only"]))
                elif target not in self.inventory or item["local"] == "*" and name != "*":
                    # Of a package, or a whole module under one name: the name is this file's own.
                    if name != "*":
                        own.setdefault(name, ("namespace" if item["local"] == "*" else None, item["type_only"]))
                elif name == "*":
                    stars.append(target)
                else:
                    taken.setdefault(name, (target, item["local"], item["type_only"]))
            self.shapes[path] = (own, taken, stars)
        return self.shapes[path]

    def names(self, path):
        """Every name a file exports, with those of the files it re-exports whole (but their default export and
        the module itself, which ``export *`` passes on of no file)."""
        if path not in self.all:
            own, taken, _ = self.shape(path)
            names, seen, waiting = [*own, *taken], {path}, [path]
            while waiting:
                for target in self.shape(waiting.pop())[2]:
                    if target not in seen:
                        seen.add(target)
                        waiting.append(target)
                        inner_own, inner_taken, _ = self.shape(target)
                        names += [name for name in (*inner_own, *inner_taken) if name not in ("default", WHOLE)]
            self.all[path] = list(dict.fromkeys(names))
        return self.all[path]

    def where(self, path, name):
        """(the file that defines the export ``name`` of ``path``, its kind, whether it is a type alone), followed
        through re-exports; None where nothing the reading follows defines it. One search for each name of a
        file, in which no file is looked at twice, however the files re-export each other."""
        key = (path, name)
        if key not in self.found:
            seen, waiting, result = {key}, [key], None
            while waiting and result is None:
                place, wanted = waiting.pop()
                own, taken, stars = self.shape(place)
                if wanted in own:
                    result = (place, *own[wanted])
                elif wanted in taken:
                    target, local, _ = taken[wanted]
                    if (target, local) not in seen:
                        seen.add((target, local))
                        waiting.append((target, local))
                elif wanted not in ("default", WHOLE):
                    for target in reversed(stars):
                        if (target, wanted) not in seen:
                            seen.add((target, wanted))
                            waiting.append((target, wanted))
            self.found[key] = result
        return self.found[key]


def _strings(value):
    """Every string of a package.json's ``exports`` or ``bin`` value, whatever its conditions are called."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for inner in value.values():
            yield from _strings(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _strings(inner)


def _stem(path):
    return next((path[:-len(ending)] for ending in WRITTEN if path.endswith(ending)), path)


def source_of(path, inventory):
    """The source file of ``inventory`` that a path of a package.json names: the file itself, the same
    name with a source file's ending (or the ``index`` file of a directory of that name), or, for a path
    into a build directory (BUILT), the file of that name under ``src`` or at the root. None where there is
    none, or the path leaves the project."""
    if not isinstance(path, str) or not path or "*" in path:
        return None
    path = posixpath.normpath(path)
    if path.startswith(("../", "/")) or path in (".", ".."):
        return None
    if path in inventory and path.endswith(SOURCE) and not ecosystems.is_declaration(path):
        return path
    stem = _stem(path)
    first, _, rest = stem.partition("/")
    stems = [stem, *(["src/" + rest, rest] if first in BUILT and rest else [])]
    endings = (*SOURCE, *("/index" + ending for ending in SOURCE))
    return next((stem + ending for stem in stems for ending in endings if stem + ending in inventory), None)


def entry_points(root, inventory):
    """(the source files of ``inventory`` that the package.json at ``root`` names as entry points, the paths it
    names of which none was found), both sorted."""
    package = read_object(Path(root) / "package.json", {})
    written = [*_strings(package.get("exports")), *(package[field] for field in ENTRY_FIELDS if isinstance(package.get(field), str))]
    points = {path: source_of(path, inventory) for path in written}
    return sorted({source for source in points.values() if source}), sorted(path for path, source in points.items() if source is None)


def _commented(text):
    """A JSON text that may hold comments and commas before a closing bracket (a tsconfig.json), as the value it is."""
    out, i, size = [], 0, len(text)
    while i < size:
        c = text[i]
        if c == '"':
            end = i + 1
            while end < size and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            out.append(text[i:end + 1])
            i = end + 1
        elif text.startswith("//", i):
            end = text.find("\n", i)
            i = size if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = size if end < 0 else end + 2
        else:
            if c in "}]":
                while out and not out[-1].strip():
                    out.pop()
                if out and out[-1] == ",":
                    out.pop()
            out.append(c)
            i += 1
    return json.loads("".join(out))


def aliases(root, name="tsconfig.json", depth=0):
    """{pattern: the paths from the root it stands for} of the ``paths`` of the tsconfig.json at ``root``, under
    its ``baseUrl``, or of the file it extends by a relative path where it has none of its own; {} where there
    is none, or the file cannot be read."""
    try:
        data = _commented((Path(root) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    options = data.get("compilerOptions") if isinstance(data, dict) and isinstance(data.get("compilerOptions"), dict) else {}
    if isinstance(options.get("paths"), dict):
        base = posixpath.join(posixpath.dirname(name), options["baseUrl"] if isinstance(options.get("baseUrl"), str) else ".")
        return {key: [posixpath.normpath(posixpath.join(base, target)) for target in targets if isinstance(target, str)]
                for key, targets in options["paths"].items() if isinstance(key, str) and isinstance(targets, list)}
    extended = data.get("extends") if isinstance(data, dict) else None
    if isinstance(extended, str) and extended.startswith(".") and depth < 4:
        above = posixpath.normpath(posixpath.join(posixpath.dirname(name), extended))
        return aliases(root, above if PurePosixPath(above).suffix == ".json" else above + ".json", depth + 1)
    return {}


def _mapped(specifier, table):
    """The paths a package.json's ``imports`` or ``exports`` table gives for ``specifier`` (a key of it, or one
    with a ``*`` that stands for the rest), under every condition a run may have on without being asked, as
    the import table reads them (es_imports._leaves)."""
    from . import es_imports

    if not isinstance(table, dict):
        return []
    if specifier in table:
        return es_imports._leaves(table[specifier])
    for key, value in table.items():
        if isinstance(key, str) and key.count("*") == 1:
            before, after = key.split("*")
            if specifier.startswith(before) and specifier.endswith(after) and len(specifier) >= len(before) + len(after):
                rest = specifier[len(before):len(specifier) - len(after)]
                return es_imports._leaves(value, rest)
    return []


def followed(specifier, user, every, inventory, package, paths=None):
    """(the source file a user file's import names, or None; whether the import is the project's and was not
    followed to one). Relative: es_modules.resolve. ``#name``: the package.json's ``imports``. The package's
    own name: its ``exports``, its entry points, or the file of that path. An alias: ``paths`` (aliases).
    Any other bare specifier is a package's, a module Node has or a place given with a scheme: neither
    followed nor missed, unless it is written as an alias (ALIASES) that nothing gives."""
    if not isinstance(specifier, str) or not specifier:
        return None, False
    if es_modules.is_relative(specifier):
        return es_modules.resolve(specifier, user, every), False
    own = package.get("name") if isinstance(package.get("name"), str) else None
    if specifier.startswith("#"):
        written = _mapped(specifier, package.get("imports"))
    elif own and (specifier == own or specifier.startswith(own + "/")):
        rest = "." + specifier[len(own):]
        exports = package.get("exports")
        table = exports if isinstance(exports, dict) and any(str(key).startswith(".") for key in exports) else {".": exports}
        written = _mapped(rest, table) or ([package[field] for field in ENTRY_FIELDS if isinstance(package.get(field), str)]
                                           if rest == "." else [rest[2:]])
    else:
        written = _mapped(specifier, paths)
        if not written:
            root = "/".join(specifier.split("/")[:2]) if specifier.startswith("@") else specifier.split("/")[0]
            declared = any(root in package[table] for table in DEPENDENCIES if isinstance(package.get(table), dict))
            return None, specifier.startswith(ALIASES) and not (declared or ":" in specifier or root in BUILTIN)
    source = next((found for found in (source_of(path, inventory) for path in written) if found), None)
    return source, source is None


def _reached(specifier, inventory, owner):
    """The capabilities an import that was not followed could reach: the owners of the source files whose path
    ends as the specifier does (its leading parts taken off one by one), or every capability of such source
    where no file's does."""
    parts = _stem("/".join(part for part in specifier.lstrip("#@~").split("/") if part)).split("/")
    sources = [name for name in inventory if name in owner and ecosystems.of_path(name) == ecosystems.NODE]
    for start in range(len(parts)):
        tail = "/".join(parts[start:])
        hit = {owner[name] for name in sources for stem in [_stem(name)]
               if tail and (stem in (tail, tail + "/index") or stem.endswith(("/" + tail, "/" + tail + "/index")))}
        if hit:
            return hit
    return {owner[name] for name in sources}


def evidence(root, every, inventory, owner):
    """The entries a conversion proposes for an ES-module project: {"entries": {capability: [entries]}, ...}.

    ``every``: the snapshot's files; ``inventory``: its production source; ``owner``: {file: the capability
    that owns it}. Beside the entries: ``user_files`` (the files outside the production source that were read
    for what they take; for the caller, no part of a report), and for the report: ``files`` (how many were
    read), ``users`` (how many of them are such files), ``names`` (how many exports
    are fixed), ``entry_points`` and ``entry_points_not_found`` (the package.json's, as source files and as
    written), ``programs``, ``private_names`` (fixed though private, as ``path:export``), ``unresolved``
    (taken by a file, and exported by nothing the reading follows), ``unwritten`` (taken, and held in words
    alone: a declaration file's, or of a path no entry can hold), ``unfollowed`` (``user: specifier`` of
    the imports that were not followed to a file), ``unfollowed_capabilities`` (which keep their structure
    for them), ``unreadable``; the lists hold at most MAX_LISTED and the ``_more`` beside each says how many
    they leave out.
    """
    from .graph_contract import es_entry

    from . import es_imports

    files, package, paths = _Files(root, every, inventory), read_object(Path(root) / "package.json", {}), aliases(root)
    project = es_imports.Project(root, every)  # what a name that is no path leads to, as the import table has it
    taken, effects, unfollowed, kept = {}, [], [], {}

    def take(target, names=None):
        for name in files.names(target) if names is None else names:
            taken.setdefault((target, name), None)

    users = sorted(name for name in every if name not in inventory and ecosystems.is_source(name, ecosystems.NODE))
    for user in users:
        record = files.record(user)
        for item in record["imports"] if record else ():
            specifier = item["specifier"]
            named = specifier is not None and not es_modules.is_relative(specifier)  # a name, no path
            found = project.resolve(specifier, user) if named else []
            targets, missed = [name for name in found if name in inventory], False
            if not targets:
                # A path; or a name that leads to no source file of the tree: one that leads into a build
                # directory is looked up as its source file (followed). What then leads nowhere is missed
                # where the name is the project's own, and is not where it led to a file that is no source.
                target, missed = followed(specifier, user, every, inventory, package, paths)
                if target is None:
                    # The project's own: the name of its package or of a workspace, or below one. Not every
                    # name that nothing of the project knows (the import table's ``internal`` takes such a
                    # name for a bundler's alias): a package that is installed and listed nowhere would
                    # then keep the structure of every capability.
                    missed = not found and (missed or named and any(
                        specifier == name or specifier.startswith(name + "/") for name in project.packages))
                targets = [] if target is None else [target]
            if missed:
                unfollowed.append(user + ": " + item["specifier"])
                for capability in _reached(item["specifier"], inventory, owner):
                    kept.setdefault(capability, []).append(item["specifier"])
            # Each file the name leads to (the table names several where a package gives one for import and
            # one for require): what is taken is taken of each.
            for target in targets:
                if target not in inventory or ecosystems.of_path(target) != ecosystems.NODE:
                    continue
                names = [name["name"] for name in item["names"]] if item["form"] in ("static", "reexport") else []
                if item["form"] == "side_effect" and not files.names(target):
                    effects.append(target)
                take(target, None if not names or {"*", WHOLE} & set(names) else names)
    points, missing = entry_points(root, inventory)
    for source in points:
        take(source)
    commands = package.get("bin")
    commands = {str(package.get("name") or "bin"): commands} if isinstance(commands, str) else commands if isinstance(commands, dict) else {}
    programs = sorted({(source_of(path, inventory), name) for name, path in commands.items()} - {(None, name) for name in commands})
    # A name taken through a declaration file is an export of the JavaScript file that file declares, where
    # that file has it: so the entry names the file that runs, which is the one a test imports. What the
    # declaration alone has (a type; the types of what a build makes) stays its own, in words.
    placed = set()
    for target, name in taken:
        beside = es_modules.declared_by(target, inventory)
        placed.add((beside if beside is not None and files.where(beside, name) is not None else target, name))
    entries, private, unresolved, unwritten = {}, [], [], []
    for target, name in sorted(placed):
        where = files.where(target, name)
        if where is None:
            unresolved.append(target + ":" + name)
        kind = where[1] if where and where[1] not in ("name", "expression") else None  # what says what the export is
        entry = es_entry(target, name, kind)
        if entry is None:  # a declaration file's, or of a path the form of an entry cannot hold: in words, and listed
            unwritten.append(target + ":" + name)
            entry = UNNAMED_ENTRY % (name, target)
        # The capability that defines it, and the one whose file a user takes it from: both keep it.
        for capability in dict.fromkeys(filter(None, (owner.get(where[0] if where else target), owner.get(target)))):
            entries.setdefault(capability, []).append(entry)
        if name.startswith("_") or any(part.startswith("_") for part in target.split("/")):
            private.append(target + ":" + name)
    for target in sorted(set(effects)):
        if target in owner:
            entries.setdefault(owner[target], []).append(EFFECT_ENTRY % target)
    for source, name in programs:
        if source in owner:
            entries.setdefault(owner[source], []).append("Program %s: the command %s of the package" % (source, name))
    for capability in sorted(kept):
        said = sorted(set(kept[capability]))
        entries.setdefault(capability, []).append(UNFOLLOWED_STANDS % (", ".join(said[:5]) + (
            " and %d more" % (len(said) - 5) if len(said) > 5 else "")))

    def listed(key, values):
        return {key: values[:MAX_LISTED], **({key + "_more": len(values) - MAX_LISTED} if len(values) > MAX_LISTED else {})}

    return {"entries": entries, "files": sum(record is not None for record in files.records.values()), "users": len(users),
            "user_files": [user for user in users if files.record(user) is not None],
            "names": len(taken), "entry_points": points, **listed("entry_points_not_found", missing),
            "programs": sorted({source for source, _ in programs}), **listed("private_names", private),
            **listed("unresolved", unresolved), **listed("unwritten", unwritten),
            **listed("unfollowed", sorted(set(unfollowed))),
            "unfollowed_capabilities": sorted(kept), **listed("unreadable", sorted(files.unreadable))}
