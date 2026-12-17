# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The imports of TypeScript and JavaScript files as rows of a plan's import table.

A plan's table of imports was Python's alone (capabilities._static_evidence): for a project of
another language it was empty, and everything that asks what a file needs read "nothing". This
module reads the files of the node ecosystem with the ES-module reader (es_modules: no parser, and
nothing of the project runs) and says each import in the terms the table has for a Python import:

    path, line, end_line   the importing file and the lines its statement stands on (of an ``import()``
                           or a ``require``: the call)
    module                 the specifier as it is written; None where it is no plain string
    how                    the reader's form: static, side_effect, reexport, dynamic, require
    form                   how the statement brings its target in, in the scope check's words: "module"
                           (whole: ``import "./a"``, ``import * as a``, ``export * as a``, ``require``,
                           ``import()``), "star" (``export * from``) or "names"
    names                  with "names": the names the statement takes (``default`` for the default export)
    type_only              the import loads nothing when the file runs: ``import type``, names that are all
                           marked ``type``, an import written in a type, every import of a declaration
                           file, and in a TypeScript file an import all of whose names the imported file
                           exports as types alone and the importer exports in no way (Tree.erased). The
                           measure is what a compiler that sees one file erases (esbuild, and so vite and
                           vitest), not what ``tsc`` erases with the whole program before it. The
                           guarded kind: what an import under ``if TYPE_CHECKING:`` is to Python
    inside                 it stands in a function the reader lists, so it does not run when the module loads
    local                  the specifier names something of the project: a file by its place (``./a``,
                           ``../b``), or by a name the project gives it (Project); a package is none
    local_targets          the file of the tree it names, if any (es_modules.resolve: ``.js`` written for
                           ``.ts``, a missing extension, and a directory's ``index`` file, which is to a
                           directory what ``__init__.py`` is to a package); where that is a declaration
                           file, also the JavaScript file it declares (``a.js`` beside ``a.d.ts``), which
                           is the one that loads

A specifier that is no path names a file where the project itself says which (Project): the name of
the package or of one of its workspaces, a ``paths`` entry of the root's ``tsconfig.json`` or of a
file it extends, an entry of a package.json's ``imports``. A name is a package, and none of the
project's, only where a package.json of the project lists it as a dependency or Node itself has it.

A file may import more than its rows say: it could not be read, the reader did not get to its end,
one of its imports names its module by an expression, or one asks by a name that is no package and
leads to no file here (what a bundler's alias or a configuration that is not read may resolve).
Such a file is listed with the reason (``undecided``) and is never read as one that imports nothing.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
from pathlib import Path, PurePosixPath

from . import ecosystems, es_modules

MAX_SOURCE = 2 * 1024 * 1024  # bytes of a file that is read for its imports
MAX_READ = 50_000             # files whose reading is remembered, by their content (_read)
MAX_FOLLOWED = 20             # files a name is followed through from one re-export to the next
MAX_LOCK = 64 * 1024 * 1024   # bytes of a lock file that is read for the packages it names
# Why a file may import more than its rows say (``undecided``), the first of these that holds.
UNREAD, INCOMPLETE, COMPUTED, ALIAS = "unread", "incomplete", "computed", "alias"
# What the reader met and did not read with certainty that may be an import: a computed specifier, and a
# statement that begins with ``import`` or ``export`` in a form it does not know.
_MAY_IMPORT = frozenset({"specifier", "import", "export"})
_SUFFIXES = tuple(ecosystems.get(ecosystems.NODE).source_suffixes)
_MANIFESTS = tuple(ecosystems.get(ecosystems.NODE).manifests)  # what declares a Node package: package.json
_INDEX = frozenset("index" + suffix for suffix in es_modules.TRIED if suffix != ".json")
_DECLARED = (".js", ".jsx", ".mjs", ".cjs")  # what a declaration file may stand beside
TYPESCRIPT = (".ts", ".tsx", ".mts", ".cts")  # the files in which a compiler erases an import of types
_TYPE_KINDS = frozenset({"interface", "type_alias"})  # what a file exports that is no value
_NOT_A_NAME = frozenset({"default", "*", "="})  # what an import takes that is never settled as a type
# What the reader met and did not read with certainty that may bind or export a name.
_MAY_EXPORT = frozenset({"import", "export", "pattern", "module_exports"})
# The modules Node itself has, asked for with ``node:`` before the name or without.
_BUILTINS = frozenset("""assert async_hooks buffer child_process cluster console constants crypto dgram diagnostics_channel
    dns domain events fs http http2 https inspector module net os path perf_hooks process punycode querystring readline
    repl stream string_decoder sys timers tls trace_events tty url util v8 vm wasi worker_threads zlib""".split())
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]+:")  # node:fs, https://..., data:..., virtual:...: nothing of the tree
# The settings of a tsconfig.json under which a compiler keeps an import whose names it does not see used as
# values: with one of them on, only what is written ``import type`` loads nothing.
_KEEPS_IMPORTS = {"verbatimModuleSyntax": (True,), "preserveValueImports": (True,), "importsNotUsedAsValues": ("preserve", "error")}
# The name an element begins or ends with, and the member a dotted one names: of ``<a.b>``, ``a`` and ``b``.
_TAG = re.compile(r"</?\s*([A-Za-z_$][\w$]*)(?:\s*\.\s*([A-Za-z_$][\w$]*))?")
_READ = {}


def reads(path):
    """Whether ``path`` is a file this table reads: source of the node ecosystem by its suffix as
    it is written, a declaration file (``types.d.ts``) included."""
    return str(path).endswith(_SUFFIXES)


def in_package(path, files):
    """Whether the file ``path`` of a tree with the files ``files`` is a file of a Node package:
    a manifest of the node ecosystem (package.json) stands in its directory or in one above it,
    the top of the tree included.

    A TypeScript or JavaScript file that is none is a script of another kind of project (what a
    Python package serves to a browser). The plan's table, the scope check, the scope baseline,
    a discovery and the run-time question read only the files of a package (``package_sources``), so a
    project without a package.json gets from all of them what it got before these files were
    read at all."""
    parent = posixpath.dirname(str(path))
    while True:
        if any(posixpath.join(parent, name) in files for name in _MANIFESTS):
            return True
        if not parent:
            return False
        parent = posixpath.dirname(parent)


def package_sources(paths, files):
    """Those of ``paths`` that are read as source of a Node project in a tree with the files
    ``files``: files this table reads (``reads``) that are files of a package (``in_package``)."""
    return [path for path in paths if reads(path) and in_package(path, files)]


def is_index(path):
    """Whether ``path`` is a directory's own file: the one a specifier that names the directory
    leads to (``index.ts``), as ``__init__.py`` is a package's."""
    return PurePosixPath(str(path)).name in _INDEX


def _form(item):
    """(form, names) of one import of the reader's record: see the module's text."""
    taken = [name["name"] for name in item["names"]]
    if item["form"] not in ("static", "reexport") or not taken:
        return "module", []
    if "*" in taken:
        star = item["form"] == "reexport" and all(name["as"] == "*" for name in item["names"])
        return ("star" if star else "module"), []
    return "names", taken


def _span(module, index, how):
    """The offsets (start, end) of the import whose first word is the token ``index`` of the
    reader's ``module``: a statement to its specifier, its attributes and the semicolon that
    follows on the same line; a call to its closing parenthesis. A semicolon on a later line is
    the next statement's (``;[1, 2].forEach(...)`` in code written without semicolons)."""
    tokens, size = module.tokens, module.size
    last = index
    if how == "dynamic" or how == "require" and module.word(index) != "import":
        last = module.close.get(index + 1, index)
    else:
        j = index + 1
        if how == "require":  # import name = require("...")
            while j < size and not module.P(j, "("):
                j += 1
            last = module.close.get(j, index)
        else:
            while j < size and not (module.depth[j] == module.depth[index] and module._quoted(j)):
                j += 1
            if j < size:
                last = j
                if module.N(j + 1, "with", "assert") and module.P(j + 2, "{") and j + 2 in module.close:
                    last = module.close[j + 2]
        if module.P(last + 1, ";") and not tokens[last + 1][4]:
            last += 1
    # ``export import name = require()``: the word before it is part of the statement.
    first = index - 1 if how == "require" and module.word(index) == "import" and module.N(index - 1, "export") else index
    return tokens[first][2], tokens[last][3]


def _clauses(module, index, text):
    """What the statement that begins at the token ``index`` is made of, as far as an edit of it
    asks: (the offsets between its braces or None, the names the braces hold, its specifier as it
    is written). A name: ``name`` (in the module), ``as`` (in this file), ``type_only`` (marked
    ``type``) and ``text`` (as it is written), read as the reader reads them."""
    inner, items = None, []
    for j in range(index + 1, module.size):
        if module.depth[j] != module.depth[index]:
            continue
        if module._quoted(j):
            return inner, items, text[module.tokens[j][2]:module.tokens[j][3]]
        if inner is None and module.P(j, "{") and j in module.close:
            closed, item = module.close[j], []
            inner = (module.tokens[j][3], module.tokens[closed][2])
            for k in range(j + 1, closed + 1):
                if not module.P(k, ",") and k != closed:
                    item.append(k)
                    continue
                words = [module.tokens[i][1] for i in item]
                marked = bool(item) and module.tokens[item[0]][:2] == ("name", "type") and len(words) in (2, 4)
                words = words[1:] if marked else words
                if item:
                    items.append({"name": words[0], "as": words[2] if len(words) == 3 and words[1] == "as" else words[0],
                                  "type_only": marked, "text": text[module.tokens[item[0]][2]:module.tokens[item[-1]][3]]})
                item = []
    return inner, items, None


def _typed(module, index, item, path):
    """Whether the import ``item`` of the reader's record loads nothing because it is written as
    one of types: the reader's ``type_only``, except for an ``import()``. The reader takes
    ``typeof import("./a")`` for a type wherever it stands, and in code it is an expression that
    runs the import. So an ``import()`` is one of types only in a TypeScript file, at the top
    level of tokens (``index``: the token of its first word, None in a template's substitution
    or an element's braces), and after ``typeof`` only where a type stands: after ``:``, ``<``,
    ``as``, ``satisfies``, ``keyof``, ``extends``, or in ``type Name = typeof import(...)``."""
    if not item["type_only"] or item["form"] != "dynamic":
        return bool(item["type_only"])
    if index is None or not str(path).endswith(TYPESCRIPT):
        return False
    if not module.N(index - 1, "typeof"):
        return True
    return bool(module.P(index - 2, ":", "<") or module.N(index - 2, "as", "satisfies", "keyof", "extends")
                or module.P(index - 2, "=") and module.N(index - 4, "type"))


def _by_modifiers(module, index, item):
    """Whether the import ``item``, which the reader read as one of types, is so only by the word
    ``type`` before each of its names (``import { type A }``) and not by ``import type`` or
    ``export type``. With a setting that keeps imports (_KEEPS_IMPORTS) such a statement is
    written out without its names and still loads its module."""
    if index is None or not item["type_only"] or item["form"] not in ("static", "reexport"):
        return False
    if item["form"] == "reexport":
        return not (module.N(index + 1, "type") and module.P(index + 2, "{", "*"))
    return not (module.N(index + 1, "type") and not module.P(index + 2, ",", "=")
                and not (module.N(index + 2, "from") and module._quoted(index + 3)))


def _exported_again(record):
    """The names of a file that it exports as something that may be a value: the local name of an
    ``export { name }``, ``export default name`` and ``export = name``, and of what it declares
    and exports; not a name marked ``type`` in its export. A compiler that sees this file alone
    keeps the import of such a name, whatever the name is where it comes from."""
    return {export["local"] for export in record["exports"]
            if export["from"] is None and export["local"] and not export["type_only"]}


def _parsed(text, path):
    """(the reader's module, its record, {the offset an import of the record begins at: its span},
    {that offset: whether the import is written as one of types, _typed}, {the offset a token
    begins at: its index})."""
    module = es_modules._Module(text, path)
    record = module.read()
    first = {token[2]: index for index, token in enumerate(module.tokens)}
    spans, typed = {}, {}
    for item in record["imports"]:
        offset = module.lines[item["line"] - 1] + item["column"]
        typed[offset] = _typed(module, first.get(offset), item, path)
        if offset in first:  # not one in a template's substitution or an element's braces: no statement there
            spans[offset] = _span(module, first[offset], item["form"])
    return module, record, spans, typed, first


def _exports(module, record):
    """What a file exports, as the question "is this name a type alone" asks it:

        settled   the reader got to the end of the file and met no export or import it could not read
        types     the names it exports that it declares as an interface or a type alias and as nothing else
        values    the names it exports as anything else, ``default`` and a namespace included, and the
                  names of which this file does not say what they are
        passed    {name: [(specifier, the name there, whether only its type is passed on)]} for a name it
                  hands on from another module: ``export { a as b } from``, and a name it imports and lists
        stars     [(specifier, whether only types)] of its ``export * from``

    A name is declared as every kind the top of the module declares it with (an interface and a
    constant of one name are a value): the reader's record keeps the first of them."""
    declared, imported = {}, {}
    for index, token in enumerate(module.tokens):
        if (token[0] == "name" and token[1] in es_modules._DECLARING and not module.depth[index]
                and not module.P(index - 1, ".", "?.") and not module.P(index + 1, ":")):
            for name, kind, _ in module._declaration(index):
                declared.setdefault(name, set()).add(kind)
    for item in record["imports"]:
        if item["form"] in ("static", "require"):
            for name in item["names"]:
                imported[name["as"]] = (item["specifier"], name["name"], bool(item["type_only"] or name["type_only"]))
    types, values, passed, stars = set(), set(), {}, []
    for export in record["exports"]:
        name, local, source = export["name"], export["local"], export["from"]
        if export["kind"] == "reexport":
            if name == "*":
                stars.append((source, bool(export["type_only"])))
            elif local == "*":
                values.add(name)
            else:
                passed.setdefault(name, []).append((source, local, bool(export["type_only"])))
        elif name in _NOT_A_NAME or local is None:
            values.add(name)
        elif local in declared:
            (types if declared[local] <= _TYPE_KINDS else values).add(name)
        elif local in imported and imported[local][0] is not None and imported[local][1] not in _NOT_A_NAME:
            source, there, typed = imported[local]
            passed.setdefault(name, []).append((source, there, typed or bool(export["type_only"])))
        else:
            values.add(name)
    return {"settled": record["complete"] and not any(item["what"] in _MAY_EXPORT for item in record["undecided"]),
            "types": frozenset(types - values), "values": frozenset(values),
            "passed": {name: tuple(found) for name, found in passed.items()}, "stars": tuple(stars)}


def _read(data, path):
    """({the imports of the file with the bytes ``data``}, why it may import more or None, what it
    exports (_exports) or None): the rows of the module's text without what the tree decides
    (``local_targets``, and what its targets export), each with ``takes`` (the names it takes that
    are not marked ``type``), ``exported`` (the file exports one of those again, _exported_again)
    and ``modifiers`` (_by_modifiers). Remembered by the content: a plan and the scope check of
    that plan read the same files."""
    declares = ecosystems.is_declaration(path)
    key = (hashlib.sha256(data).hexdigest(), str(path).endswith(es_modules.JSX_SUFFIXES), declares)
    if key in _READ:
        return _READ[key]
    try:
        text = data.decode("utf-8")
        module, record, spans, typed, first = _parsed(text, path)
    except (UnicodeError, RecursionError, LookupError, ValueError, TypeError, AttributeError):
        found = ((), UNREAD, None)
    else:
        bodies = [(function["body_start"], function["body_end"]) for function in record["functions"]
                  if function["body_start"] is not None]
        imports, again = [], _exported_again(record)
        for item in record["imports"]:
            offset = module.lines[item["line"] - 1] + item["column"]
            start, end = spans.get(offset, (offset, offset + 1))
            form, names = _form(item)
            imports.append({"line": item["line"], "end_line": module._place(max(start, end - 1))[0],
                            "module": item["specifier"], "how": item["form"], "form": form,
                            **({"names": tuple(names)} if form == "names" else {}),
                            "takes": tuple(name["name"] for name in item["names"] if not name["type_only"]),
                            "exported": any(name["as"] in again for name in item["names"] if not name["type_only"]),
                            "modifiers": _by_modifiers(module, first.get(offset), item),
                            "type_only": bool(typed[offset] or declares),
                            "inside": any(first <= offset < last for first, last in bodies)})
        why = (INCOMPLETE if not record["complete"]
               else COMPUTED if any(item["what"] in _MAY_IMPORT for item in record["undecided"]) else None)
        found = (tuple(imports), why, _exports(module, record))
    if len(_READ) >= MAX_READ:
        _READ.clear()
    _READ[key] = found
    return found


def _file(root, path):
    """_read of the file ``path`` of the tree at ``root``; unread for one that is a link, too
    large, or not there."""
    file = Path(root) / path
    try:
        if file.is_symlink() or file.stat().st_size > MAX_SOURCE:
            return (), UNREAD, None
        return _read(file.read_bytes(), path)
    except OSError:
        return (), UNREAD, None


def _beside(target, path, files):
    """[the file ``target`` a specifier written in ``path`` names, and beside a declaration file the
    JavaScript file it declares]: a type checker reads ``a.d.ts``; what loads when the importer
    runs is ``a.js``. Nothing for no file, and never the importer itself."""
    if target is None:
        return []
    found = [target]
    if ecosystems.is_declaration(target):
        stem = target[:target.rindex(".d.")]
        found += [stem + suffix for suffix in _DECLARED if stem + suffix in files]
    return [name for name in found if name != path]


def _plain(module):
    """A relative specifier without the query a bundler reads after it (``./icon.svg?raw``,
    ``./job?worker``): the file before the ``?`` is the one that is loaded."""
    return module.split("?", 1)[0] if es_modules.is_relative(module) else module


def _jsonc(text):
    """The object a JSON text with comments and with commas before a closing bracket holds
    (tsconfig.json is written so); {} for a text that holds none."""
    out, i, size, comma = [], 0, len(text), False
    while i < size:
        c = text[i]
        if text.startswith("//", i):
            end = text.find("\n", i)
            i = size if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = size if end < 0 else end + 2
        elif c == ",":
            comma, i = True, i + 1
        elif c.isspace():
            out.append(c)
            i += 1
        else:
            if comma and c not in "}]":
                out.append(",")
            comma, j = False, i + 1
            if c == '"':
                while j < size and text[j] != '"':
                    j += 2 if text[j] == "\\" else 1
                j += 1
            out.append(text[i:j])
            i = j
    try:
        value = json.loads("".join(out))
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _mapped(table, key):
    """(what ``key`` leads to in the ``exports`` or ``imports`` table of a package.json, the text
    its ``*`` stands for or None): the entry of that key, else the entry of the pattern with one
    ``*`` that fits it with the longest beginning. (None, None) where nothing fits."""
    if key in table:
        return table[key], None
    best = None
    for pattern, value in table.items():
        if isinstance(pattern, str) and pattern.count("*") == 1:
            prefix, suffix = pattern.split("*")
            if (len(key) >= len(prefix) + len(suffix) and key.startswith(prefix) and key.endswith(suffix)
                    and (best is None or len(prefix) > len(best[0]))):
                best = (prefix, value, key[len(prefix):len(key) - len(suffix)])
    return (None, None) if best is None else best[1:]


# The conditions of an entry of ``exports`` or ``imports`` that a run of a project's checks may have on
# without being asked for them. ``default`` is always on, and of ``import`` and ``require`` the one by
# which the module is loaded. The others are on in one of the usual ways to run and off in another: Node
# itself (``node``, ``node-addons``, ``module-sync``), Jest with a browser's environment (``browser`` in
# place of ``node``), Vite and Vitest (``module``, ``browser``, ``development`` or ``production``),
# TypeScript (``types``). Every other name (``react-server``, ``worker``, ``deno``, ``bun``,
# ``edge-light``) is on only where a run asks for it (``--conditions``, a setting of a runner or of a
# bundler), which is not read here: it is passed over.
_LOADED_BY = ("import", "require")
_MAY_BE_ON = frozenset({"node", "node-addons", "module-sync", "browser", "module", "development", "production", "types"})


def _taken(value, star, loaded):
    """(the paths the entry ``value`` of such a table may lead to for a module that is loaded by
    ``loaded`` ("import" or "require"), in its order; whether one of them is taken whatever else is
    on). Of an object's conditions, in the order it writes them, as Node takes them: one that is on
    for certain (``default``, and ``loaded``) ends the search where its own entry leads somewhere;
    one that may be on (_MAY_BE_ON) is an answer and the search goes on; any other is passed over.
    Of a list every item may be the answer (a runtime takes the first it can, a bundler the first
    that is a file). ``null``, by which a package says that nothing is exported under a condition,
    leads nowhere and ends no search: what stands after it stays an answer, which is the side that
    names more."""
    if isinstance(value, str):
        return [value if star is None else value.replace("*", star)], True
    found, sure = [], False
    if isinstance(value, dict):
        for key, item in value.items():
            certain = key in ("default", loaded)
            if not certain and key not in _MAY_BE_ON:
                continue
            leaves, settled = _taken(item, star, loaded)
            found += [leaf for leaf in leaves if leaf not in found]
            if certain and settled:
                return found, True
    elif isinstance(value, list):
        for item in value:
            leaves, settled = _taken(item, star, loaded)
            found += [leaf for leaf in leaves if leaf not in found]
            sure = sure or settled
    return found, sure


def _leaves(value, star=None, how=None):
    """The paths an entry of such a table may lead to, in its order, for an import of the form
    ``how``: a string, or what its conditions and lists leave (_taken). A ``require()`` loads by
    ``require``. An ``import`` loads by ``import`` where the file runs as it is written and by
    ``require`` where a compiler turns it into one before it runs (Babel and TypeScript do under
    Jest): which of the two is not read here, so both count, as they do for a form that is not
    known."""
    found = []
    for loaded in ("require",) if how == "require" else _LOADED_BY:
        found += [leaf for leaf in _taken(value, star, loaded)[0] if leaf not in found]
    return found


def _package_of(module):
    """The package a bare specifier asks for: ``@scope/name`` or the first part of the name."""
    parts = module.split("/")
    return "/".join(parts[:2]) if module.startswith("@") and len(parts) > 1 else parts[0]


_PACKAGE = re.compile(r"(?:@[A-Za-z0-9._~-]+/)?[A-Za-z0-9._~-]+\Z")
_LOCKS = ("package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml", "yarn.lock")


def _locked_package(key):
    """The package an entry of a lock file is of, by the key or head it is written under:
    ``@scope/name@1.2.3``, ``name@^1.0.0``, ``/name/1.2.3`` and ``name@1.2.3(peer@2.0.0)`` alike.
    None for what is no such key."""
    parts = key.split("(", 1)[0].strip().strip("'\"").lstrip("/").split("/")
    name = "/".join([parts[0], parts[1].split("@")[0]]) if parts[0].startswith("@") and len(parts) > 1 else parts[0].split("@")[0]
    return name if _PACKAGE.match(name) else None


def _locked(name, text):
    """The packages the lock file ``name`` with the text ``text`` names: what an install of the
    project puts into its dependency directory, also a package that comes with another and
    that no package.json lists. Read lexically, with no parser but JSON's:

    - package-lock.json, npm-shrinkwrap.json: the keys of ``packages`` that end in
      ``node_modules/<name>``, at any depth, and in the older format the names of
      ``dependencies``, below one another, with what each ``requires``;
    - pnpm-lock.yaml: the keys of ``packages`` and ``snapshots`` (the lines two spaces in that
      end with a colon), in each of the forms the versions of that file write them;
    - yarn.lock: the heads of its entries (the lines that begin a line and end with a colon),
      each of the ranges a head joins with commas."""
    found = set()
    if name.endswith(".json"):
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            return found
        data = data if isinstance(data, dict) else {}
        for key in data["packages"] if isinstance(data.get("packages"), dict) else ():
            if isinstance(key, str) and "node_modules/" in key:
                found.add(key.rpartition("node_modules/")[2])
        tables = [data.get("dependencies")]
        while tables:
            table = tables.pop()
            for key, entry in table.items() if isinstance(table, dict) else ():
                found.add(key)
                if isinstance(entry, dict):
                    tables.append(entry.get("dependencies"))
                    found.update(entry["requires"] if isinstance(entry.get("requires"), dict) else ())
        return {key for key in found if isinstance(key, str) and _PACKAGE.match(key)}
    section = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or not line.rstrip().endswith(":"):
            continue
        if not line[0].isspace():
            section = line.rstrip()[:-1]
            heads = [head for head in section.split(",") if "@" in head.strip().strip("'\"")[1:]] if name == "yarn.lock" else []
        else:
            heads = [line.strip()[:-1]] if (name != "yarn.lock" and section in ("packages", "snapshots")
                                            and line.startswith("  ") and not line.startswith("   ")) else []
        found.update(package for package in map(_locked_package, heads) if package)
    return found


class Project:
    """What a specifier that is no path names inside the project at ``root`` (``files``: the
    tree's files), as far as the project's own files say it, cheaply and with certainty:

    - a name that begins with ``#``: ``imports`` of the package.json of the importer's package;
    - ``compilerOptions.paths`` of the ``tsconfig.json`` at the root, for a name as it is written
      and for a pattern with one ``*``, from ``baseUrl`` (else from the file that has the
      ``paths``). The settings of a file that the root's ``extends`` by a relative path are its
      own where it states none, hop by hop (at most MAX_FOLLOWED files; of a list the later
      entry before the earlier). An ``extends`` that names a package is not read: what it
      brings stays unknown, and a name it would resolve marks its importer (``internal``);
    - with a ``baseUrl``, a name that is a path from it, which is TypeScript's rule for every
      name that is no path;
    - the package's own name and the names of its workspaces (the ``name`` of the root's
      package.json and of each workspace's, node_environment._workspaces): the package's entry
      by ``exports``, else ``main`` and ``module``, else its ``index`` file; a path below the
      name by ``exports`` (also a pattern with one ``*``), else the file at that path.

    A name that leads to a file of the project by ``paths`` or ``baseUrl`` and is also a
    package (``package``: listed by a package.json, named by a lock file, or Node's own) is
    ambiguous (``ambiguous``): TypeScript reads the file, Node loads the package, and which of
    the two a run takes is the configuration of a bundler that is not read here. No file is
    named for it, and its importer may import more. The names of the package and its
    workspaces are the project's and never ambiguous.

    Each leads to a file as a path does (es_modules.resolve: ``.js`` written for ``.ts``, a
    missing extension, a directory's ``index`` file). Where an entry of ``exports`` or
    ``imports`` has conditions (``{"browser": ..., "import": ..., "default": ...}``), every file
    is an answer that a condition names which a run may have on without being asked (_taken):
    which of those loads is the runtime's choice, and the table must not miss the one it takes.
    A condition that is on only where a run asks for it (``react-server``) names no answer: an
    import of ``react`` is ``index.js``, not ``react.react-server.js``, and a run that turns
    such a condition on loads a file the table does not name. A package's entry is often a file
    a build makes (``dist/index.js``): it then names no file here, and the importer may import
    more; so does one whose entry only such a condition names."""

    def __init__(self, root, files):
        from . import node_environment

        root = Path(root)
        self.files, self.packages, self.manifests, self.dependencies = files, {}, [], set()
        self.paths, self.base, self.paths_base, self.keeps_imports = [], None, "", False
        self._root, self._locked = root, None
        directories = set()
        for name in files:
            parent = posixpath.dirname(name)
            while parent and parent not in directories:
                directories.add(parent)
                parent = posixpath.dirname(parent)
        held = [directory for directory in sorted(directories) if directory + "/package.json" in files]
        read = {directory: self._manifest(root, directory) for directory in ([""] if "package.json" in files else []) + held}
        self._lock_files = [posixpath.join(directory, name) for directory in ["", *held] for name in _LOCKS
                            if posixpath.join(directory, name) in files]
        try:
            workspaces = node_environment._workspaces(root, read.get("", {}), [directory + "/package.json" for directory in held])
        except (OSError, ValueError):
            workspaces = []
        for directory in ["", *workspaces]:
            found = read.get(directory, {})
            self.manifests.append((directory, found))
            if isinstance(found.get("name"), str) and found["name"]:
                self.packages.setdefault(found["name"], (directory, found))
        self.manifests.sort(key=lambda item: -len(item[0]))  # the nearest package of an importer first
        # What any package.json of the tree lists is a package, wherever its importer stands. A package of
        # types alone (@types/name) stands for the package it describes.
        for found in read.values():
            for group in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                for name in found[group] if isinstance(found.get(group), dict) else ():
                    if isinstance(name, str):
                        self.dependencies.add(name)
                        if name.startswith("@types/"):
                            described = name[len("@types/"):]
                            self.dependencies.add("@" + described.replace("__", "/", 1) if "__" in described else described)
        chain = self._options(root)

        def stated(key):
            return next(((directory, options[key]) for directory, options in chain if key in options), (None, None))

        directory, base = stated("baseUrl")
        if isinstance(base, str) and not base.startswith("/"):
            base = posixpath.normpath(posixpath.join(directory, base.replace("\\", "/")))
            self.base = None if base == ".." or base.startswith("../") else "" if base == "." else base
        directory, paths = stated("paths")
        self.paths_base = self.base if self.base is not None else directory or ""
        for pattern, found in paths.items() if isinstance(paths, dict) else ():
            if isinstance(pattern, str) and pattern and pattern.count("*") <= 1 and isinstance(found, list):
                prefix, star, suffix = pattern.partition("*")
                self.paths.append((prefix, suffix, bool(star),
                                   [item for item in found if isinstance(item, str) and item.count("*") <= 1]))
        self.keeps_imports = any(stated(key)[1] in values for key, values in _KEEPS_IMPORTS.items())

    @staticmethod
    def _text(file, limit=MAX_SOURCE):
        """The text of a file the project is asked by; None for a link, a large one, one not there."""
        try:
            if file.is_symlink() or file.stat().st_size > limit:
                return None
            return file.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

    def locked(self):
        """The packages that a lock file of the project names (_locked): the lock files at the
        top of the tree and beside each of its package.json files, each up to MAX_LOCK bytes.
        Read once, and only when a bare name is asked that no package.json lists: a project
        whose imports are all listed never reads them."""
        if self._locked is None:
            self._locked = set()
            for name in self._lock_files:
                text = self._text(self._root / name, MAX_LOCK)
                self._locked |= _locked(posixpath.basename(name), text) if text is not None else set()
        return self._locked

    def _manifest(self, root, directory):
        text = self._text(root / directory / "package.json")
        try:
            value = json.loads(text) if text is not None else {}
        except (ValueError, RecursionError):
            value = {}
        return value if isinstance(value, dict) else {}

    def _options(self, root):
        """[(the directory of the file, its ``compilerOptions``)] of the ``tsconfig.json`` at the
        root and of the files it extends by a relative path, each before what it extends: the
        first that states a setting has it."""
        found, seen, stack = [], set(), ["tsconfig.json"]
        while stack and len(seen) < MAX_FOLLOWED:
            name = stack.pop()
            if name in seen or name not in self.files:
                continue
            seen.add(name)
            text = self._text(root / name)
            data = _jsonc(text) if text is not None else {}
            directory = posixpath.dirname(name)
            if isinstance(data.get("compilerOptions"), dict):
                found.append((directory, data["compilerOptions"]))
            extends = data.get("extends")
            for entry in [extends] if isinstance(extends, str) else extends if isinstance(extends, list) else ():
                if isinstance(entry, str) and es_modules.is_relative(entry):  # of a list the last is taken up first
                    target = posixpath.normpath(posixpath.join(directory, entry.replace("\\", "/")))
                    stack.append(target if target.endswith(".json") or target + ".json" not in self.files else target + ".json")
        return found

    def _at(self, path):
        """The file the path ``path`` from the top of the tree names, read as a specifier is."""
        path = posixpath.normpath(path.replace("\\", "/"))
        if path in (".", "..") or path.startswith(("/", "../")):
            return None
        return es_modules.resolve("./" + path, "", self.files)

    def _every(self, directory, candidates):
        """The files the paths ``candidates``, written in the package.json of ``directory``, name: each once, in their order."""
        importer, found = posixpath.join(directory, "package.json"), []
        for candidate in candidates:
            candidate = candidate.replace("\\", "/")
            if candidate.startswith("/"):
                continue
            file = es_modules.resolve(candidate if es_modules.is_relative(candidate) else "./" + candidate, importer, self.files)
            if file is not None and file not in found:
                found.append(file)
        return found

    def _covered(self, module):
        """The ``paths`` entry that covers ``module``: (the text its ``*`` stands for, its targets), or None."""
        best = None
        for prefix, suffix, star, found in self.paths:
            if star:
                fits = len(module) >= len(prefix) + len(suffix) and module.startswith(prefix) and module.endswith(suffix)
                weight, middle = len(prefix), module[len(prefix):len(module) - len(suffix)]
            else:
                fits, weight, middle = module == prefix, len(module) + 1, ""
            if fits and (best is None or weight > best[0]):
                best = (weight, middle, found)
        return None if best is None else best[1:]

    def _owned(self, module):
        """(the directory, the package.json, the path below the name) of the project's package ``module`` names."""
        for name in sorted(self.packages, key=len, reverse=True):
            if module == name or module.startswith(name + "/"):
                return (*self.packages[name], module[len(name) + 1:])
        return None

    @staticmethod
    def _bare(module):
        return isinstance(module, str) and bool(module) and not es_modules.is_relative(module) and not module.startswith("/")

    def package(self, module):
        """Whether the bare specifier ``module`` is a package or the runtime's and nothing of the
        tree: a name that a package.json of the project lists (dependencies, devDependencies,
        peerDependencies, optionalDependencies), a module Node itself has, with ``node:`` before
        it or without, a name with a scheme (``https:``, ``data:``, ``virtual:``), or a package
        that a lock file of the project names (``locked``): one that is installed with another
        and that no package.json lists (``@jest/globals`` with ``jest``). A project without a
        lock file knows only what its package.json files list."""
        return (_SCHEME.match(module) is not None or module.split("/")[0] in _BUILTINS
                or _package_of(module) in self.dependencies or _package_of(module) in self.locked())

    def _configured(self, module):
        """The file of the tree that the bare name ``module`` names by the tsconfig.json: by the
        ``paths`` entry that covers it (of its targets the first that is a file, as TypeScript
        takes them), else as a path from ``baseUrl``. None where it names none."""
        covered = self._covered(module)
        for target in covered[1] if covered else ():
            found = self._at(posixpath.join(self.paths_base, target.replace("*", covered[0])))
            if found is not None:
                return found
        return self._at(posixpath.join(self.base, module)) if self.base is not None else None

    def ambiguous(self, module):
        """Whether the bare name ``module`` is both a file of the project by its tsconfig.json
        (``paths`` or ``baseUrl``) and a package (``package``), and no name of the project's own
        packages: nothing here says which of the two a run loads."""
        return (self._bare(module) and not module.startswith("#") and self._owned(module) is None
                and self._configured(module) is not None and self.package(module))

    def resolve(self, module, importer, how=None):
        """The files of the tree that ``module``, a specifier that is no path, written in the file
        ``importer``, names by the project's own files; none for a package, for a name that
        leads to no file here, and for one that is ambiguous. ``how``: the form of the import, as a
        row of the table has it ("require" loads by the condition of that name; _leaves)."""
        if not self._bare(module):
            return []
        if module.startswith("#"):
            for directory, data in self.manifests:
                if not directory or importer.startswith(directory + "/"):
                    table = data.get("imports")
                    return self._every(directory, _leaves(*_mapped(table, module), how)) if isinstance(table, dict) else []
            return []
        owned, found = self._owned(module), self._configured(module)
        if found is not None:
            return [found] if owned is not None or not self.package(module) else []
        if owned is None:
            return []
        directory, data, below = owned
        exports = data.get("exports")
        if exports is not None:
            whole = isinstance(exports, dict) and exports and all(isinstance(key, str) and key.startswith(".") for key in exports)
            return self._every(directory, _leaves(*_mapped(exports if whole else {".": exports}, "./" + below if below else "."), how))
        if below:
            return self._every(directory, [below])
        return (self._every(directory, [data[key] for key in ("main", "module") if isinstance(data.get(key), str)])
                or self._every(directory, ["index"]))

    def internal(self, module):
        """Whether ``module``, a specifier for which no file is named here, may still be something
        of the project: the name of the package or of a workspace, every other bare name that is
        no package (``package``: a name nothing of the project knows), and a name that is
        ambiguous. What resolves such a name is not read here (an alias of a bundler, a ``paths``
        entry of a file that is not followed), so its importer may import more."""
        return self._bare(module) and (self._owned(module) is not None or not self.package(module)
                                       or self.ambiguous(module))


class Tree:
    """The tree at ``root`` with its files ``files`` (their paths from its top: a mapping, a set
    or a list), as a specifier and an imported name are settled against it: which file a
    specifier names (``targets``), what a file exports a name as (``kind``), and whether a
    compiler erases an import (``erased``). Each file is read once."""

    def __init__(self, root, files):
        self.root = Path(root)
        self.files = set(files) if isinstance(files, (list, tuple)) else files
        self.project = Project(self.root, self.files)
        self._files, self._kinds = {}, {}

    def read(self, path):
        """_read of the file ``path``."""
        if path not in self._files:
            self._files[path] = _file(self.root, path)
        return self._files[path]

    def targets(self, module, path, how=None):
        """The files the specifier ``module`` written in ``path`` names: by its place, else by the
        project's own names (Project.resolve, with the form ``how`` of the import where the caller
        has it), and beside a declaration file the JavaScript file it declares."""
        if module is None:
            return []
        target = es_modules.resolve(_plain(module), path, self.files)
        found = []
        for file in [target] if target is not None else self.project.resolve(module, path, how):
            found += [name for name in _beside(file, path, self.files) if name not in found]
        return found

    def kind(self, path, name, seen=()):
        """What the file ``path`` exports ``name`` as: "type" (an interface or a type alias and
        nothing else), "value", "absent", or None where that is not settled.

        A name the file hands on is followed into the file it comes from, and a name it does not
        list is looked for behind its ``export * from``. Not settled: a file that is no TypeScript
        or JavaScript, that could not be read to its end or holds an export the reader does not
        know; a name handed on from a package, from a file that has it not, or in a circle; a
        name that an ``export *`` of such a file may bring."""
        key = (path, name)
        if key in self._kinds:
            return self._kinds[key]
        if key in seen or len(seen) >= MAX_FOLLOWED:
            return None
        found = self._kind(path, name, (*seen, key))
        if found is not None or not seen:
            self._kinds[key] = found
        return found

    def _kind(self, path, name, seen):
        info = self.read(path)[2] if reads(path) else None
        if info is None or not info["settled"]:
            return None
        if name in info["values"]:
            return "value"
        found = {"type"} if name in info["types"] else set()
        for source, there, typed in info["passed"].get(name, ()):
            target = None if typed else next(iter(self.targets(source, path)), None)
            got = "type" if typed else self.kind(target, there, seen) if target is not None else None
            if got is None or got == "absent":
                return None
            found.add(got)
        if not found:
            for source, typed in info["stars"]:
                target = next(iter(self.targets(source, path)), None)
                got = self.kind(target, name, seen) if target is not None else None
                if got is None:
                    return None
                if got != "absent":
                    found.add("type" if typed else got)
        return "absent" if not found else "value" if "value" in found else "type"

    def lost(self, path, name, removed, seen=()):
        """The file of ``removed`` that the name ``name`` of the kept file ``path`` comes from,
        where the file only hands the name on: followed from kept file to kept file through
        ``export { name } from``, a name a file imports and lists, and ``export * from``. None
        where the file has the name itself, where a kept file on the way has it, where it comes
        from a package, and where the way goes in a circle. A removed file behind an ``export *``
        counts where it has the name or does not settle whether it has (``kind``)."""
        if path in removed:
            return path
        key = (path, name)
        info = self.read(path)[2] if reads(path) else None
        if key in seen or len(seen) >= MAX_FOLLOWED or info is None or name in info["values"] or name in info["types"]:
            return None
        gone, passed = None, info["passed"].get(name, ())
        for source, there, _ in passed:
            target = next(iter(self.targets(source, path)), None)
            found = self.lost(target, there, removed, (*seen, key)) if target is not None else None
            if found is None:
                return None  # one of the files it is handed on from stays
            gone = gone or found
        for source, _ in () if passed else info["stars"]:
            target = next(iter(self.targets(source, path)), None)
            if target is None:
                continue
            found = self.lost(target, name, removed, (*seen, key))
            if found is None and target not in removed and self.kind(target, name) != "absent":
                return None  # a kept file behind the star has the name, or may have it
            if found is not None and (target not in removed or self.kind(target, name) != "absent"):
                gone = gone or found
        return gone

    def loses(self, path, removed, seen=()):
        """{name: the file of ``removed`` it comes from} for the names the kept file ``path`` only
        hands on from removed files (``lost``), those that are types where they come from left
        out; and ``*`` for a removed file behind an ``export *`` that does not say what it has.
        What a file that takes the kept file whole may miss: a namespace of it, a ``require``,
        an ``import()``."""
        info = self.read(path)[2] if reads(path) else None
        if info is None or path in seen or len(seen) >= MAX_FOLLOWED:
            return {}
        found = {}
        for source, typed in info["stars"]:
            target = next(iter(self.targets(source, path)), None)
            if typed or target is None:
                continue
            if target not in removed:
                names = self.loses(target, removed, (*seen, path))
            else:
                there = self.read(target)[2] if reads(target) else None
                names = {name: target for name in ((there["values"] | set(there["passed"])) - _NOT_A_NAME if there else ())}
                if there is None or not there["settled"] or there["stars"]:
                    names["*"] = target
            for name, origin in names.items():
                if name == "*" or (self.lost(path, name, removed) is not None and self.kind(path, name) != "type"):
                    found.setdefault(name, origin)
        for name in info["passed"]:
            origin = self.lost(path, name, removed)
            if origin is not None and self.kind(path, name) != "type":
                found[name] = origin
        return found

    def erased(self, path, module, names):
        """Whether a compiler that sees the file ``path`` alone (esbuild) erases its import of
        ``names`` (the names it takes that are not marked ``type``) from ``module``, so that it
        loads nothing: the file is TypeScript, and the file the specifier names exports every one
        of the names as a type alone (``kind``), so the importer can write them in types only.

        The caller asks this only of an import none of whose names the importer exports again
        (``exported`` of the import): for ``import { A } from "./types"; export { A }`` such a
        compiler cannot know that ``A`` is a type and keeps the import, though ``tsc`` drops it.
        An import that takes a default or a namespace, one of a file that does not settle a
        name, every import of a JavaScript file, and every import of a project whose
        tsconfig.json keeps imports (_KEEPS_IMPORTS) stay imports that load."""
        if not names or not str(path).endswith(TYPESCRIPT) or self.project.keeps_imports:
            return False
        found = self.targets(module, path)
        return bool(found) and all(name not in _NOT_A_NAME and self.kind(found[0], name) == "type" for name in names)


def table(root, files, paths, tree=None):
    """The rows of the import table for the files ``paths`` of the tree at ``root`` (those of them
    that this table reads), by path and line: ``{"rows": [...], "undecided": {path: why}}``.
    ``files`` holds the tree's files, by their paths from its top: what a specifier can name.
    ``tree``: the Tree of ``root`` and ``files``, where the caller has one."""
    tree = Tree(root, files) if tree is None else tree
    rows, undecided = [], {}
    for path in sorted(path for path in set(paths) if reads(path)):
        imports, why, _ = tree.read(path)
        for item in imports:
            module = item["module"]
            found = tree.targets(module, path, item["how"])
            # With a setting that keeps imports, a statement that is one of types by its names' marks alone loads.
            typed = item["type_only"] and not (item["modifiers"] and tree.project.keeps_imports)
            erased = (not typed and item["how"] == "static" and item["form"] == "names" and not item["exported"]
                      and tree.erased(path, module, item["takes"]))
            own = not found and tree.project.internal(module)
            if own and not typed:
                why = why or ALIAS  # it asks for something that is no package, and no file here
            rows.append({"path": path, **{key: list(value) if key == "names" else value for key, value in item.items()
                                          if key not in ("takes", "exported", "modifiers")},
                         "type_only": typed or erased,
                         "local": es_modules.is_relative(module) or bool(found) or own, "local_targets": found})
        if why:
            undecided[path] = why
    return {"rows": rows, "undecided": undecided}


def statements(text, path=""):
    """The imports of a file's ``text`` as the scope baseline takes them out (scope_baseline.
    strip_es_file): ``{"complete", "imports", "written"}``.

    ``complete``: the reader got to the end of the text (es_modules.read). ``imports``: each import
    of the reader's record with ``line``, ``end_line``, ``module``, ``how``, ``type_only`` and
    ``inside`` as in a row of the table, and

        start, end   the offsets of its statement in ``text``, the semicolon included, where it is a
                     statement at the top of the module that can be taken out whole (``import ...``,
                     ``export ... from``, ``import name = require()``); None for a call in code
        binds        the names the statement binds in the file to something of the module: the
                     local names of an import that are not marked ``type``; none for ``import "./a"``
                     and for ``export ... from``, which binds nothing here
        takes        the names of the module those are (``default``, ``*``): what Tree.erased asks
        inner, items the offsets between the braces of an ``import`` or an ``export ... from`` and the
                     names they hold (_clauses), where it has braces: what an edit that takes one
                     name out rewrites; and ``written_as``, its specifier as it is written

    Each import also says ``exported`` and ``modifiers`` as _read does, and ``namespace``: the
    name under which it takes the module whole (``import * as name``, ``export * as name from``).

    ``exports`` and ``undecided``: what the file exports ((line, name, local, kind, from) of each
    export of the reader's record) and what the reader did not read with certainty ((what,
    line)): what a stripped text is held against.

    ``written``: {name: {"lines", "deferred", "members", "bare"}} for every bound name that the
    file writes outside its import statements: the lines, whether each of those places lies in a
    function the reader lists, the members it reads of the name (``name.member``), and whether
    it writes the name anywhere without one. A member (``a.name``) and a key (``{name: 1}``, a parameter ``name: T``) are not
    the name. The name an element begins with is (``<Name />``, and ``Name`` of ``<Name.Part>``):
    the reader keeps an element as one token, so its text is read for them, and what stands
    after a ``<`` anywhere in it counts. Whether a place is a value or a type the reader cannot
    say: every place counts."""
    module, record, spans, typed, first = _parsed(text, path)
    bodies = [(function["body_start"], function["body_end"]) for function in record["functions"]
              if function["body_start"] is not None]

    def inside(offset):
        return any(first <= offset < last for first, last in bodies)

    imports, again = [], _exported_again(record)
    for item in record["imports"]:
        offset = module.lines[item["line"] - 1] + item["column"]
        start, end = spans.get(offset, (None, None))
        whole = start is not None and (item["form"] in ("static", "side_effect", "reexport")
                                       or item["form"] == "require" and bool(item["names"]))
        last = end - 1 if start is not None else offset
        inner, items, written_as = (_clauses(module, first[offset], text) if whole and item["form"] in ("static", "reexport")
                                    else (None, [], None))
        imports.append({"line": item["line"], "end_line": module._place(max(offset, last))[0], "module": item["specifier"],
                        "inner": inner, "items": items, "written_as": written_as,
                        "how": item["form"], "type_only": bool(typed[offset] or ecosystems.is_declaration(path)),
                        "inside": inside(offset), "start": start if whole else None, "end": end if whole else None,
                        "binds": [name["as"] for name in item["names"] if not name["type_only"]]
                        if whole and item["form"] != "reexport" else [],
                        "takes": [name["name"] for name in item["names"] if not name["type_only"]]
                        if whole and item["form"] != "reexport" else [],
                        "exported": any(name["as"] in again for name in item["names"] if not name["type_only"]),
                        "modifiers": _by_modifiers(module, first.get(offset), item),
                        "namespace": next((name["as"] for name in item["names"]
                                           if whole and name["name"] == "*" and name["as"] != "*" and not name["type_only"]), None)})
    taken = sorted((item["start"], item["end"]) for item in imports if item["start"] is not None)
    bound = {name for item in imports for name in item["binds"]}
    written = {}
    for tokens in [module.tokens, *module.aside]:
        for index, (kind, value, start, _, _) in enumerate(tokens):
            if kind != "name" or value not in bound or any(first <= start < last for first, last in taken):
                continue
            before = tokens[index - 1][:2] if index else None
            after = tokens[index + 1][:2] if index + 1 < len(tokens) else None
            if before in (("punct", "."), ("punct", "?.")) or (
                    after == ("punct", ":") and before in (("punct", "{"), ("punct", ","), ("punct", "("))):
                continue
            entry = written.setdefault(value, {"lines": [], "deferred": True, "members": set(), "bare": False})
            entry["lines"].append(module._place(start)[0])
            entry["deferred"] = entry["deferred"] and inside(start)
            member = after in (("punct", "."), ("punct", "?.")) and index + 2 < len(tokens) and tokens[index + 2][0] == "name"
            entry["members"].update([tokens[index + 2][1]] if member else ())
            entry["bare"] = entry["bare"] or not member
        for kind, _, start, end, _ in tokens:
            for found in _TAG.finditer(text, start, end) if kind == "jsx" else ():
                if found.group(1) in bound:
                    entry = written.setdefault(found.group(1), {"lines": [], "deferred": True, "members": set(), "bare": False})
                    entry["lines"].append(module._place(found.start(1))[0])
                    entry["deferred"] = entry["deferred"] and inside(found.start(1))
                    entry["members"].update([found.group(2)] if found.group(2) else ())
                    entry["bare"] = entry["bare"] or not found.group(2)
    for entry in written.values():
        entry["lines"], entry["members"] = sorted(set(entry["lines"])), sorted(entry["members"])
    return {"complete": record["complete"], "imports": imports, "written": written,
            "exports": [(export["line"], export["name"], export["local"], export["kind"], export["from"])
                        for export in record["exports"]],
            "undecided": [(item["what"], item["line"]) for item in record["undecided"]]}


class _OnDisk:
    """The files of the tree at ``root`` as a specifier is resolved against them: the ones that
    are named (``known``, which are what it lists) and whatever other file is there."""

    def __init__(self, root, known):
        self.root, self.known, self.asked = Path(root), set(known), {}

    def __iter__(self):
        return iter(self.known)

    def __contains__(self, name):
        if name in self.known:
            return True
        if name not in self.asked:
            inside = bool(name) and not name.startswith(("/", "../")) and name != ".."
            self.asked[name] = inside and (self.root / name).is_file()
        return self.asked[name]


def needs(root, files, sources, candidates):
    """``(needed, unread)``: the files among ``candidates`` that the TypeScript and JavaScript
    files among ``sources`` need when they run, and the sources that may import more than was read
    (``undecided`` of ``table``). ``files``: the tree's files, as ``table`` takes them. Only the
    files of a Node package are asked (``package_sources``).

    At run time: an import that loads nothing (``type_only``) needs nothing. Every other row
    counts, one in a function and an ``import()`` included: what runs when is not asked here."""
    asked = package_sources(sources, files)
    if not asked:
        return set(), []
    found = table(root, files, asked)
    candidates = set(candidates)
    needed = {target for row in found["rows"] if not row["type_only"] for target in row["local_targets"]
              if target in candidates}
    return needed, sorted(found["undecided"])


def imported_files(root, inventory, sources):
    """[the files of ``inventory`` one import names] for each import, of the TypeScript and
    JavaScript files among ``sources`` (the test files of a check; files of a Node package),
    that names one: what a check's test files import of the plan's source, as the scope audit of
    a check asks it (check_scope), answered by the table. An import of types counts as an
    import under ``if TYPE_CHECKING:`` counts for a Python test file. A specifier is resolved
    against the inventory, the sources and whatever else the tree holds at the path it names."""
    files = _OnDisk(root, {*inventory, *sources})
    asked = package_sources(sorted(sources), files)
    if not asked:
        return []
    found = table(root, files, asked)
    return [named for row in found["rows"] if (named := [target for target in row["local_targets"] if target in inventory])]


def runtime_needs(root, plan, sources, candidates):
    """``(needed, unread)``: which of the project files ``candidates`` the files ``sources`` of the
    tree at ``root`` need at run time by what they import, and the sources of which that could
    not be said. The one place that takes both ecosystems, with the signature and the answer of
    untested.static_needs: the Python files are asked there (a file a source imports, the
    ``__init__.py`` of every package on the way, a compiled module), the TypeScript and
    JavaScript files here (``needs``, resolved against the plan's inventory, the candidates, the
    sources and whatever else the tree holds at the path a specifier names)."""
    from .untested import static_needs

    candidates = set(candidates)
    needed, unread = static_needs(root, plan, sources, candidates)
    files = _OnDisk(root, {*(plan.get("inventory") or ()), *candidates, *sources})
    more, undecided = needs(root, files, sources, candidates)
    return needed | more, [*unread, *(path for path in undecided if path not in unread)]


def not_asked(root, plan, sources):
    """Those of ``sources`` that ``runtime_needs`` does not ask in the tree at ``root``, sorted:
    TypeScript and JavaScript files (``reads``) of no Node package (``in_package``, against the
    files ``runtime_needs`` resolves against). What such a file needs when it runs nobody read:
    a caller that takes "nothing was found" for "nothing is needed" asks this first."""
    files = _OnDisk(root, {*(plan.get("inventory") or ()), *sources})
    return sorted(path for path in set(sources) if reads(path) and not in_package(path, files))
