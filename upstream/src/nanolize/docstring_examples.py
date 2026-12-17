# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The examples a check runs from docstrings, pinned as the original wrote them.

A doctest's assertions are the examples of a docstring. In a test file they are frozen with the
file. A check that finds its cases in the project's own modules (pytest --doctest-modules over a
source directory) reads them from production source, which a candidate writes anew: the
candidate's docstrings then decide which cases exist and what each of them asserts. A case that
is gone is a case that no longer runs, which the comparison of case reports already counts as a
regression. A case whose docstring holds other examples still reports a pass under the same
name, and nothing said that it no longer asserts what the original asserted.

So the examples are pinned without becoming files of their own. Where a case of a check's report
is the doctest of a docstring in a Python file of the tree, the result of the check keeps a
digest of that docstring's examples (``pinned``): their source, the output they expect and their
options, read from the file's text and never by importing it. The baseline's digests travel with
the check to a candidate's run (verification.as_candidate), and a case that passes there over a
docstring whose examples are not the original's is taken out of the candidate's cases
(``unchanged``): it did not run the original's assertions, so it is a case of the original that
was not executed. The names of such cases are kept in the result for the repair.

Only doctests of Python docstrings are read this way, and only where a case report names them
(pytest's JUnit report). A runner without case reports is compared by the number of tests it
says it ran (verification.compare_result); examples in text files are frozen when the check
names the file.

The examples are text of the original that an author copies: every author call is lent the
files that hold them, and the index of those files names the objects whose docstring a check runs
(source_reference, pinned_objects). So every candidate is held to
them. A runner without case reports says only how many tests it ran. Whether doctests were among
them shows in the tree: a unittest run gets them from a ``DocTestSuite`` that some file builds
(``suites``). Where it does, the baseline keeps, once, a digest of every docstring with examples
in the modules those suites are built for (``possible``), and with each such run the files of
those docstrings that its own suites are built for: the suites of the files it loads (``loaded``,
for unittest's own command line; every suite of the tree for another runner, whose files are not
read). Those are the docstrings whose examples such a run counts among its tests, which an
author is told to keep like the pinned ones.

A second text of the original is copied, and whole: a docstring that the project's own code reads
when it runs (a command line that prints one as its help, or parses its options out of one), with
the string constants that code joins to it. Its wording is what the program prints, so it is
behavior, while every other docstring is the author's to write or to leave out. The baseline
keeps which docstrings and constants those are, from the original's source alone
(``read_at_run_time``), and the index of the lent files names them to every author call
(source_reference). Unlike the examples they are not pinned: no digest is kept and no case is
taken out of a candidate's report for them. A check that compares what the program prints is
what holds a candidate to them.
"""

from __future__ import annotations

import ast
import doctest
import fnmatch
import hashlib
import json
from pathlib import Path

MAX_SOURCE_BYTES = 4 * 1024 * 1024  # a Python file larger than this is not read for its docstrings
MAX_CHANGED = 100  # cases a result names as holding other examples than the original's
MAX_INVENTORY = 5000  # docstrings with examples a baseline lists for a runner without case reports
# Docstrings and string constants a baseline lists as read by the project's own code, the files it names as
# reading one of them, and the pairs of an entry and a reader in all (about a megabyte of the baseline, which
# has a size limit of its own and is refused beyond it): bounds against a tree of pathological size only.
# Which entries an author hears of is decided later, by the files a job keeps and lends (source_reference,
# which has its own, smaller limit): a list cut here by path could lose the one reader a job keeps behind
# those it does not, so an entry whose readers were cut is marked (``cut``) and counts as read by kept code.
MAX_READ = 5000
MAX_READERS = 1000
MAX_PAIRS = 20000
MAX_FOLLOWED = 8  # modules a name is followed through to the one that defines it
_EXAMPLE = doctest.DocTestParser._EXAMPLE_RE  # how doctest itself finds an example in a docstring
# unittest's options that take a value (python -m unittest [discover] ...), by what loaded keeps it as: the
# start directory, the pattern and the top directory are read, the values of -k and --durations only passed
# over. The other options are flags.
_UNITTEST_VALUES = {"-k": "-k", "--durations": "--durations", "-s": "start", "--start-directory": "start",
                    "-p": "pattern", "--pattern": "pattern", "-t": "top", "--top-level-directory": "top"}


def pinned(root, case_status):
    """{case identity: digest of its docstring's examples} for the cases of ``case_status`` that are
    doctests of a docstring in a Python file under ``root``; a case that is none is left out."""
    found, modules = {}, {}
    for identity in case_status if isinstance(case_status, dict) else ():
        digest = _digest(Path(root), identity, modules)
        if digest is not None:
            found[identity] = digest
    return found


def unchanged(root, result, recorded):
    """``result`` of a candidate's run, read against the baseline's ``recorded`` digests (pinned): a
    case that passed over a docstring whose examples are not the recorded ones leaves the cases,
    with their counts, and is named in ``docstring_examples_changed``. Returns ``result``."""
    cases = result.get("case_status")
    if not isinstance(cases, dict) or not isinstance(recorded, dict):
        return result
    modules = {}
    changed = sorted(identity for identity, digest in recorded.items()
                     if cases.get(identity) == "passed" and _digest(Path(root), identity, modules) != digest)
    if changed:
        for identity in changed:
            del cases[identity]
        counts = {key: sum(value == key for value in cases.values()) for key in ("passed", "failed", "errors", "skipped")}
        result["cases"] = {**counts, "executed": len(cases) - counts["skipped"]}
        result["docstring_examples_changed"] = changed[:MAX_CHANGED]
    return result


def pinned_objects(results, possible=None):
    """{file: the qualified names of its objects} for the docstrings whose examples the original's
    checks ran as tests, from a baseline's ``results``: the doctest cases its case reports pinned
    (pinned), and, for a runner without case reports, the docstrings its suites of doctests may
    have counted (``possible``: the baseline's list, of_run). ``""`` names a module's own
    docstring. These are the docstrings an author copies the examples of (source_reference names
    them for the files a call is lent); nothing here names a test."""
    found = {}
    for result in results if isinstance(results, list) else ():
        if not isinstance(result, dict):
            continue
        for identity in result.get("docstring_examples") if isinstance(result.get("docstring_examples"), dict) else ():
            place, _, name = identity.partition("::")
            parts = place.split(".")
            named = parts[:-1] if parts[-1] == "__init__" else parts
            for start in range(len(named)):  # as _digest reads the identity: the longest end of the path that is the module's name
                module = ".".join(named[start:])
                if name == module or name.startswith(module + "."):
                    found.setdefault("/".join(parts) + ".py", set()).add(name[len(module) + 1:])
                    break
        for key in of_run(possible, result):
            relative, _, qualified = key.partition("::")
            found.setdefault(relative, set()).add(qualified)
    return {file: sorted(names) for file, names in found.items()}


def _python_files(root):
    """The Python files under ``root``, repository-relative and sorted, without private state, skipped
    directories and what a link leads to."""
    import os

    from .repository import is_private_state, is_skipped_dir
    for directory, names, files in os.walk(root, followlinks=False):
        names[:] = sorted(name for name in names if name != ".git" and not is_skipped_dir(name) and not is_private_state(name)
                          and not (Path(directory) / name).is_symlink())
        for name in sorted(files):
            if name.endswith(".py") and not (Path(directory) / name).is_symlink():
                yield (Path(directory) / name).relative_to(root).as_posix()


def _names(relative):
    """The dotted names a file may be imported under: every end of its path (``src/pkg/mod.py``:
    src.pkg.mod, pkg.mod, mod), a package's ``__init__`` under its directory's."""
    parts = relative[:-3].split("/")
    parts = parts[:-1] if parts[-1] == "__init__" else parts
    return {".".join(parts[start:]) for start in range(len(parts))}


def suites(root, files=None, parsed=None):
    """The modules for which a file under ``root`` builds a unittest suite of doctests
    (``DocTestSuite(module)``), as (dotted names, whether one could not be read). That call is how
    a unittest run comes to count docstring examples among its tests, in a test file's
    ``load_tests`` or in the package's own. The module is read from the call: none given is the
    calling module, a string is the name, a name or attribute is what the file's imports bind it
    to. Anything else (a loop over modules, a computed name) cannot be read, and then every
    module may be meant. ``files``: only these files of the tree (a run's, loaded), else every
    one; ``parsed`` keeps the files read for the next call."""
    root, found, unread = Path(root), set(), False
    parsed = {} if parsed is None else parsed
    for relative in sorted(files) if files is not None else _python_files(root):
        tree = _module(root, relative, parsed)
        if tree is None:
            continue
        bound = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    bound[alias.asname or alias.name] = node.module + "." + alias.name
        for node in ast.walk(tree):
            called = node.func if isinstance(node, ast.Call) else None
            if getattr(called, "attr", getattr(called, "id", None)) != "DocTestSuite":
                continue
            given = node.args[0] if node.args else next((item.value for item in node.keywords if item.arg == "module"), None)
            if given is None:
                found |= _names(relative)
            elif isinstance(given, ast.Constant) and isinstance(given.value, str):
                found.add(given.value)
            else:
                parts, base = [], given
                while isinstance(base, ast.Attribute):
                    parts.insert(0, base.attr)
                    base = base.value
                if isinstance(base, ast.Name) and base.id in bound:
                    found.add(".".join([bound[base.id], *parts]))
                else:
                    unread = True
    return found, unread


def possible(root):
    """{"<file>::<qualified name>": digest} for the docstrings with examples that a unittest run of
    the tree at ``root`` may count among its tests: those of the production Python files of the
    modules a DocTestSuite is built for (suites; of every production file when a suite's module
    could not be read). Empty where the tree builds no such suite. At most MAX_INVENTORY entries."""
    from .repository import classify
    root = Path(root)
    modules, unread = suites(root)
    found = {}
    for relative in _python_files(root) if modules or unread else ():
        if classify(relative) == "test" or not (unread or _names(relative) & modules):
            continue
        tree = _module(root, relative, {})
        for qualified in _documented(tree) if tree is not None else ():
            digest = _examples(tree, qualified)
            if digest is not None and len(found) < MAX_INVENTORY:
                found[relative + "::" + qualified] = digest
    return found


def read_at_run_time(root, files):
    """The docstrings that the production code of the tree at ``root`` reads itself when it runs,
    and the string constants it joins to them: {"objects": {"<file>::<qualified name>": [the
    files that read it]}, "constants": {"<file>::<NAME>": [the files that read it]},
    "constant_values": {"<file>::<NAME>": the digest of its value}}, "" naming a module's own
    docstring; {} where no file reads one. ``files`` is a snapshot's file table
    (repository.collect_snapshot), whose ``kind`` says which files are production source: a test
    neither reads nor holds anything here, and every other Python file counts as the program, a
    developer's script and the settings of a documentation build among them (whoever tells an
    author of a docstring asks which of the reading files the job keeps, and cuts its list
    then). At most MAX_READ entries, the first by path, each with MAX_READERS files and
    MAX_PAIRS readers over all entries: bounds against a pathological tree alone. ``cut`` names
    the entries whose readers were cut: nothing then says who reads them, so they are taken as
    read by code a job keeps. ``unread_files`` counts the files that could not be
    walked, as readers or where a name was followed into them, each once, and ``unread_kinds``
    the kinds of error that ended it ({type: files}): such a file names nothing and stops no
    other file and no other read.

    A program that prints a docstring as its help, or parses its options out of one, shows that
    text to its users: its wording is behavior, where any other docstring is documentation. The
    files are only parsed, never imported. A read is ``name.__doc__`` or ``getattr(name,
    "__doc__")``, and a bare ``__doc__``, which is the module's own. The name is a class or
    function the file defines at its top level, or one an import statement binds: of the module
    where the module's own variable is read, of the function around the read where that
    function imports the name itself (a command line that imports late). Such a name is
    followed as Python reads it, the module of ``from module import name`` as a module and what
    is read from a package as what the package binds (_within), through the modules that only
    hand it on. A name that can be more than one object names each of them, in the reading file
    and in a module it is followed into: several imports of one name (``try: from .fast import
    f`` / ``except ImportError: from .plain import f``), an import beside a definition under a
    condition. An author who copies one docstring too many loses a few tokens; one who rewords
    the printed one fails a check. Only a docstring the source writes
    down counts. A constant is a name that a module binds once, at its top level, to a string
    literal, and that stands in the expression that puts a string together with such a
    docstring (``Class.__doc__ + EXTRA``, a format, a join).

    Not counted, because the text is shown to nobody: a read that only asks whether there is a
    docstring (a condition, ``not``, a comparison with None), and one whose value becomes
    another docstring where the source says so in one place: an assignment to a ``__doc__`` or
    to an entry ``["__doc__"]``, ``setattr(new, "__doc__", ...)``, a ``"__doc__"`` entry of a
    dict that is written out, an argument ``__doc__=``, the ``doc=`` of a ``property(...)``,
    and an argument without a
    name of a decorator (``@appended(Base.method.__doc__)``; ``@command(help=main.__doc__)`` is
    a read). Any other ``doc=`` is a read: ``docopt(doc=__doc__)`` parses it and
    ``"{doc}".format(doc=__doc__)`` prints it. A docstring handed on in another way (through a
    variable, as a function's result) is taken for one the program reads.

    Not seen, and left as they were: a docstring read by a computed name (``getattr(obj,
    name).__doc__``), through ``inspect.getdoc`` or ``help``, from an instance or a parameter
    (``self.__doc__``), under another name given by an assignment (``p = pkg``), under a name
    that its scope also binds in another way than by imports and definitions (an assignment,
    a loop), a name that a function imports under ``global``, an import under a ``match``
    case, a ``__doc__`` that is itself imported (``from pkg import __doc__``), what a star
    import binds (also where it binds a name again that the file imports or defines: the
    earlier object is then named), a module that a script imports from its own directory
    without a package, a member that a class inherits, a bare ``__doc__`` in a class body, a
    text assigned to ``__doc__`` in place of the docstring, and a library that reads the
    docstring for the program (a command-line library that takes a function's docstring as
    its help). Where two files of the tree spell one module, the first by path is taken (a
    package before a module file)."""
    from . import graph_contract
    root, listed = Path(root), set(files)
    production = sorted(name for name, entry in files.items()
                        if isinstance(entry, dict) and entry.get("kind") == "source" and name.endswith(".py"))
    readers, parsed = {}, {}
    for name in production:
        source = _source(root, name)
        tree = _module(root, name, parsed) if source is not None and b"__doc__" in source else None
        # A file that only assigns docstrings reads none; the rest is followed name by name below.
        if tree is not None and any(
                isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
                and getattr(node, "attr", getattr(node, "id", None)) == "__doc__"
                or isinstance(node, ast.Constant) and node.value == "__doc__" for node in ast.walk(tree)):
            readers[name] = source
    if not readers:
        return {}
    imported = graph_contract.imported_modules(readers.values())
    index = {}
    for name in production:
        dotted = graph_contract.module_name(name, listed, imported)
        # A package is imported before a module file of its name beside it; else the first by path.
        if dotted and (dotted not in index or name.endswith("/__init__.py") and not index[dotted].endswith("/__init__.py")):
            index[dotted] = name
    known, places, bad, followed = {}, {}, {}, {}

    def look(relative):
        """A file's parsed source, the package its relative imports start from, its string constants
        and the statements of its top level, read once. A file that cannot be walked holds nothing
        and is noted once (``bad``), whoever came to it: as a reader, or by following a name."""
        if relative not in known:
            tree, statements, constants = _module(root, relative, parsed), [], {}
            try:
                if tree is not None:
                    statements = list(graph_contract._statements(tree.body))
                    constants = _constants(tree, statements)
            except _UNFOLLOWED as error:
                bad[relative], tree, statements, constants = type(error).__name__, None, [], {}
            known[relative] = (tree, graph_contract.package_of(relative, listed, imported), constants, statements)
        return known[relative]

    def place(reader, target):
        """Every (file, name in it) that a reading file can mean by a name: something of its own, or what its
        imports lead to."""
        kind, name, rest = target
        if kind == "own":
            return [(reader, name)]
        if target not in places:
            places[target] = (_within(name, list(rest), index, look, MAX_FOLLOWED, followed) if kind == "from" and name in index
                              else _defined(".".join([name, *rest]), index, look, MAX_FOLLOWED, followed) if name else [])
        return places[target]

    def documented(held):
        tree, _, _, statements = look(held[0])
        node = _held(tree, held[1], statements) if tree is not None else None
        return node is not None and bool(ast.get_docstring(node, clean=False))

    objects, constants, values = {}, {}, {}
    for reader in readers:
        tree, package, _, statements = look(reader)
        try:
            reads = dict.fromkeys(_reads(tree, package, statements)) if tree is not None else ()
        except _UNFOLLOWED as error:
            bad.setdefault(reader, type(error).__name__)
            continue
        for target, joined in reads:
            try:  # each read by itself: one that cannot be followed loses neither the reads after it nor the file's own
                named = [held for held in place(reader, target) if documented(held)]
                for held in named:
                    objects.setdefault("::".join(held), set()).add(reader)
                for held in [held for item in joined for held in place(reader, item)] if named else ():
                    literal = look(held[0])[2].get(held[1])
                    if literal is not None:
                        constants.setdefault("::".join(held), set()).add(reader)
                        values["::".join(held)] = value_digest(literal.value)
            except _UNFOLLOWED as error:
                bad.setdefault(reader, type(error).__name__)

    cut, room = [], [MAX_READ, MAX_PAIRS]  # the entries and the pairs still to be listed

    def kept(found):
        listed = {}
        for key in sorted(found):
            if room[0] <= 0:
                break
            listed[key] = sorted(found[key])[:max(0, min(MAX_READERS, room[1]))]  # none where the pairs are used up
            if len(listed[key]) < len(found[key]):
                cut.append(key)
            room[:] = room[0] - 1, room[1] - len(listed[key])
        return listed
    named = kept(objects)
    joined = kept(constants)
    kinds = {kind: sum(other == kind for other in bad.values()) for kind in sorted(set(bad.values()))}
    return {**({"objects": named, "constants": joined, "constant_values": {key: values[key] for key in joined},
                **({"cut": cut} if cut else {})} if named else {}),
            **({"unread_files": len(bad), "unread_kinds": kinds} if bad else {})}


# What following one reading file may end in without anything being wrong with the others: a statement
# nested deeper than the interpreter recurses, and a shape of source that this reading did not foresee.
# The stop of a job's worker is none of these and passes.
_UNFOLLOWED = (RecursionError, MemoryError, ValueError, TypeError, KeyError, IndexError, AttributeError)


def value_digest(text):
    """The digest of a string constant's value, as a baseline keeps it for a constant an author is
    told to copy (read_at_run_time) and as the comparison with the original looks a literal up."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _reads(tree, package, statements):
    """The docstrings the parsed module ``tree`` reads to use their text, each as (what it is read
    from, what the expression around the read joins to it). Every item is ("own", name, ()) for
    a class or function of the file (``Class.method``; "" for the module itself, read as a bare
    ``__doc__``) or a string constant of it, ("from", module, names) for what ``from module
    import name`` binds and what is read from it, or ("walk", dotted name, ()) for what
    ``import a.b`` and ``import a.b as c`` bind. ``package`` is where the file's relative
    imports start (graph_contract.package_of) and ``statements`` are those of its top level
    (graph_contract._statements). read_at_run_time says which reads are meant and which are
    not seen."""
    from .graph_contract import _composed, _relative, _statements, _variables
    where, scopes = _variables(tree)
    module = scopes[0]
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    definitions = {}  # the classes and functions of the top level, also under a condition: how often each name is defined
    for node in statements:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions[node.name] = definitions.get(node.name, 0) + 1
    literals = {name for name in _constants(tree, statements) if module.bindings.get(name) == 1}
    tables = {}

    def imports(statements):
        """{name: what each import statement among ``statements`` binds it to}, for one scope."""
        found = {}
        for node in statements:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    found.setdefault(alias.asname or top, []).append(("walk", alias.name if alias.asname else top))
            elif isinstance(node, ast.ImportFrom):
                source = _relative(package, node.level, node.module) if node.level else node.module
                for alias in node.names:
                    if alias.name != "*":
                        found.setdefault(alias.asname or alias.name, []).append(("from", source, alias.name))
        return found

    def what(node):
        """What an expression names, as the items of this function's result: none where it is not
        followed, several where several imports bind its name."""
        chain = []
        while isinstance(node, ast.Attribute):
            chain.insert(0, node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or id(node) not in where:
            return ()
        name, binder, own = node.id, where[id(node)].binder(node.id), 0
        if binder is module:
            if name in literals:
                return () if chain else (("own", name, ()),)
            own = definitions.get(name, 0)
        elif binder.kind != "function" or name in binder.given \
                or not isinstance(binder.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return ()  # a parameter, a comprehension's or a class body's own name
        if id(binder) not in tables:
            tables[id(binder)] = imports(statements if binder is module else _statements(binder.node.body))
        bound = tables[id(binder)].get(name, ())
        # Only a name that its scope binds by imports and definitions and nothing else: an assignment or a
        # loop of the same name may make it something that no reading can name. Where several of them
        # bind it (an import, and a definition under the other branch), it names each.
        if not own + len(bound) or own + len(bound) != binder.bindings.get(name):
            return ()
        return tuple(dict.fromkeys([*([("own", ".".join([name, *chain]), ())] if own else []),
                                    *(("from", item[1], (item[2], *chain)) if item[0] == "from"
                                      else ("walk", ".".join([item[1], *chain]), ()) for item in bound)]))

    def literal(node):
        return isinstance(node, ast.Constant) and node.value == "__doc__"

    def of_property(call):
        return isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "property"

    def documentation(target):
        if isinstance(target, (ast.Tuple, ast.List)):
            return all(documentation(item) for item in target.elts)
        return isinstance(target, ast.Attribute) and target.attr == "__doc__" \
            or isinstance(target, ast.Name) and target.id == "__doc__" \
            or isinstance(target, ast.Subscript) and literal(target.slice)

    def statement(node):
        while node is not None and not isinstance(node, ast.stmt):
            node = parents.get(id(node))
        return node

    # A module that assigns its ``__doc__`` shows that text, not the docstring, unless every such
    # assignment makes the new text from the old (``__doc__ = __doc__ % version``, ``__doc__ += more``).
    derived = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "__doc__" and isinstance(node.ctx, ast.Store) \
                and id(node) in where and where[id(node)].owner("__doc__") is module:
            made = statement(node)
            derived += isinstance(made, ast.AugAssign) or (
                isinstance(made, (ast.Assign, ast.AnnAssign)) and made.value is not None
                and any(isinstance(inner, ast.Name) and inner.id == "__doc__" and isinstance(inner.ctx, ast.Load)
                        for inner in ast.walk(made.value)))
    replaced = module.bindings.get("__doc__", 0) != derived

    def asked(node):
        """Whether an expression is only asked whether it holds anything."""
        above = parents.get(id(node))
        if isinstance(above, ast.Compare):
            return all(isinstance(item, ast.Constant) and item.value is None
                       for item in [above.left, *above.comparators] if item is not node)
        while isinstance(above, ast.BoolOp):
            node, above = above, parents.get(id(above))
        return isinstance(above, ast.UnaryOp) and isinstance(above.op, ast.Not) \
            or isinstance(above, (ast.If, ast.While, ast.Assert, ast.IfExp)) and above.test is node

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "__doc__" and isinstance(node.ctx, ast.Load):
            targets = what(node.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
              and len(node.args) in (2, 3) and literal(node.args[1])):
            targets = what(node.args[0])
        elif isinstance(node, ast.Name) and node.id == "__doc__" and isinstance(node.ctx, ast.Load) and id(node) in where:
            # In a class body the name is the class's own docstring where it has one: not read here.
            scope = where[id(node)]
            targets = (("own", "", ()),) if (not replaced and scope.kind != "class"
                                             and scope.binder("__doc__") is module) else ()
        else:
            continue
        if not targets or asked(node):
            continue
        top, handed, named, inner, above = None, False, False, node, parents.get(id(node))
        while above is not None and not isinstance(above, ast.stmt):
            if isinstance(above, ast.expr) and _composed(above):
                top = above  # the outermost expression that puts a string together around the read
            named = named or isinstance(above, ast.keyword)
            handed = handed or (
                isinstance(above, ast.Call) and isinstance(above.func, ast.Name) and above.func.id == "setattr"
                and len(above.args) == 3 and above.args[2] is inner and literal(above.args[1])
                or isinstance(above, ast.Dict) and any(value is inner and literal(key)
                                                       for key, value in zip(above.keys, above.values))
                or isinstance(above, ast.keyword) and (
                    above.arg == "__doc__" or above.arg == "doc" and of_property(parents.get(id(above)))))
            inner, above = above, parents.get(id(above))
        # Documentation handed on to another docstring: said by an assignment, or by a decorator that is
        # given the text without a name for it.
        if handed or (isinstance(above, ast.Assign) and all(documentation(item) for item in above.targets)
                      or isinstance(above, (ast.AugAssign, ast.AnnAssign)) and documentation(above.target)
                      or not named and any(inner is item for item in getattr(above, "decorator_list", ()))):
            continue
        joined = []
        for inner in ast.walk(top) if top is not None else ():
            if isinstance(inner, (ast.Name, ast.Attribute)) and isinstance(inner.ctx, ast.Load) \
                    and getattr(inner, "attr", None) != "__doc__":
                joined.extend(item for item in what(inner) if item not in joined)
        found.extend((target, tuple(joined)) for target in targets)
    return found


def _constants(tree, statements=None):
    """{name: the literal} for the names that the parsed module ``tree`` binds to a string literal,
    each once and at the module's top level in a plain assignment (``NAME = "..."``, with or
    without an annotation), and in no other way (a definition or an import of the same name).
    ``statements``: those of its top level, where the caller has them (graph_contract._statements)."""
    from .graph_contract import _statements
    values, stored, other = {}, {}, set()
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else [])
        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            values.setdefault(targets[0].id, []).append(node.value)
    literals = {name: found[0] for name, found in values.items()
                if len(found) == 1 and isinstance(found[0], ast.Constant) and isinstance(found[0].value, str)}
    if not literals:
        return {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stored[node.id] = stored.get(node.id, 0) + 1
    for node in _statements(tree.body) if statements is None else statements:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            other.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            other.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return {name: value for name, value in literals.items() if stored.get(name) == 1 and name not in other}


def _held(tree, qualified, statements=None):
    """The class or function ``qualified`` names in ``tree`` as _object finds it, the module for "",
    and also one that the module defines under a condition of its top level (``if``, ``try``):
    of several such definitions of one name, the first that has a docstring. ``statements``: as
    for _constants."""
    from .graph_contract import _statements
    found = _object(tree, qualified)
    if found is not None or not qualified:
        return found
    first, _, rest = qualified.partition(".")
    under = [_object(node, rest) for node in (_statements(tree.body) if statements is None else statements)
             if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == first]
    under = [node for node in under if node is not None]
    return next((node for node in under if ast.get_docstring(node, clean=False)), under[0] if under else None)


def _defined(name, index, look, left=MAX_FOLLOWED, followed=None):
    """Where the tree defines what the dotted project name ``name`` names, as the (file, name in it)
    of every object it can be, "" for a module itself; none where the name leads out of the tree
    or to nothing a file defines. It is read part by part, as Python reads an attribute after
    an attribute, from the shortest start of the name that is a module of ``index`` ({dotted
    module: file}) on (_within). ``look(file)`` gives the file's parsed source, the package its
    relative imports start from, its string constants and the statements of its top level; a
    name that a module only imports is followed ``left`` times at most; ``followed`` remembers
    what _within found."""
    parts = name.split(".")
    start = next((end for end in range(1, len(parts) + 1) if ".".join(parts[:end]) in index), None)
    return [] if start is None else _within(".".join(parts[:start]), parts[start:], index, look, left, followed)


def _within(module, rest, index, look, left, followed=None):
    """_defined for the names ``rest`` read from the module ``module``. In a module a name is a class
    or function it defines (_held: the rest may name a member of a class), a string literal it
    binds (_constants) or a name it imports, which is followed into the module that import
    names; where it is none of these, a module below it. So what a package binds under a name is
    read before its module of that name (``from .main import main`` in ``pkg/__init__.py`` makes
    ``pkg.main`` the function), ``from . import sub`` names the module, and the module of
    ``from pkg.main import name`` is the module whatever the package binds. A module that binds
    the name in more than one way (an import under one branch and a definition under the other,
    an import with a fallback) names each object the name can be: which branch runs, no reading
    says. A name that the module also assigns is not followed through its imports: what it is
    then, only a run says. ``followed``, a dict when given, remembers each answer: without it
    the alternatives of every module on the way are followed again for each of the others."""
    from .graph_contract import _relative
    asked = (module, tuple(rest), left)
    if followed is not None and asked in followed:
        return followed[asked]
    found = []
    while True:
        tree, package, constants, statements = look(index[module])
        if tree is None:
            break
        if not rest:
            found = [(index[module], "")]
            break
        found, bound = [], False
        if _held(tree, ".".join(rest), statements) is not None:
            found, bound = [(index[module], ".".join(rest))], True
        if len(rest) == 1 and rest[0] in constants:
            found, bound = [*found, (index[module], rest[0])], True
        stored = any(isinstance(inner, ast.Name) and inner.id == rest[0] and isinstance(inner.ctx, ast.Store)
                     for node in statements if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     for inner in ast.walk(node))
        for node in statements:
            for alias in node.names if isinstance(node, (ast.Import, ast.ImportFrom)) else ():
                if isinstance(node, ast.ImportFrom) and (alias.asname or alias.name) == rest[0]:
                    target, taken = _relative(package, node.level, node.module) if node.level else node.module, alias.name
                elif isinstance(node, ast.Import) and alias.asname == rest[0]:
                    target, taken = alias.name, None
                else:
                    continue
                if (target, taken) == (module, rest[0]):
                    continue  # the package's own module, taken by its name (from . import sub): read below
                bound = True
                if target and left and not stored:
                    # from target import taken: the target is a module, as the import reads it
                    found += (_within(target, [taken, *rest[1:]], index, look, left - 1, followed)
                              if taken and target in index else
                              _defined(".".join([target, *([taken] if taken else []), *rest[1:]]), index, look, left - 1, followed))
        if bound:
            found = list(dict.fromkeys(found))
            break
        below = next((end for end in range(1, len(rest) + 1) if ".".join([module, *rest[:end]]) in index), None)
        if below is None:
            break
        module, rest = ".".join([module, *rest[:below]]), rest[below:]
    if followed is not None:
        followed[asked] = found
    return found


def loaded(root, argv, parsed=None):
    """The Python files under ``root`` that a run of ``argv`` builds its tests from, where ``argv``
    runs unittest's own command line (``python -m unittest``): the modules it names (a dotted name,
    of a test too, or a file's path) or, naming none, those its discovery finds (under the start
    directory, ``-s`` or the current one, the files the pattern matches, ``-p`` or test*.py, and
    every package's ``__init__``, whose load_tests discovery calls); then what they import from the
    tree, as far as that reaches: a suite a module they import builds is theirs too. A check runs
    in the tree's root. None for any other command (nose2, Django's runner, a script of the
    project's own) and for a start directory outside the tree: which files it loads is not read
    here, and any suite of the tree may be its. ``parsed`` keeps the files read for the next call."""
    argv = [str(item) for item in argv or ()]
    at = next((index + 1 for index, item in enumerate(argv[:-1]) if item == "-m" and argv[index + 1] == "unittest"),
              next((index for index, item in enumerate(argv) if item == "-munittest"), None))
    if at is None:
        return None
    root, parsed = Path(root), {} if parsed is None else parsed
    names, given, value = [], {}, None
    for item in argv[at + 1:]:
        if value is not None:
            given[value], value = item, None
        elif item.startswith("--"):
            key, equals, rest = item.partition("=")
            if key in _UNITTEST_VALUES and equals:
                given[_UNITTEST_VALUES[key]] = rest
            elif key in _UNITTEST_VALUES:
                value = _UNITTEST_VALUES[key]
        elif item.startswith("-"):
            if item[:2] in _UNITTEST_VALUES:  # -s tests, or -stests
                if item[2:]:
                    given[_UNITTEST_VALUES[item[:2]]] = item[2:]
                else:
                    value = _UNITTEST_VALUES[item[:2]]
        else:
            names.append(item)
    files = list(_python_files(root))
    index = {}  # each dotted name a file of the tree may be imported under: those files
    for relative in files:
        for name in _names(relative):
            index.setdefault(name, set()).add(relative)
    if names[:1] == ["discover"] or not names:
        rest = names[1:]
        start = given.get("start") or (rest[0] if rest else ".")
        pattern = given.get("pattern") or (rest[1] if len(rest) > 1 else "test*.py")
        place = Path(start) if Path(start).is_absolute() else root / start
        try:
            directory = place.resolve().relative_to(root.resolve()).as_posix()
        except (OSError, ValueError):
            return None
        if not place.is_dir():
            return None
        inside = "" if directory == "." else directory + "/"
        found = {relative for relative in files if relative.startswith(inside) and (
            fnmatch.fnmatch(relative.rsplit("/", 1)[-1], pattern) or relative.endswith("__init__.py"))}
    else:
        found = set()
        for name in names:
            if name.endswith(".py"):  # a file's path, which unittest takes as its module's name
                name = ".".join(part for part in name[:-3].replace("\\", "/").split("/") if part not in {"", "."})
            parts = name.split(".")
            # The module is the longest start of the name that is one; what follows is a test in it.
            found |= next((index[".".join(parts[:end])] for end in range(len(parts), 0, -1)
                           if ".".join(parts[:end]) in index), set())
    pending = sorted(found)
    while pending:
        relative = pending.pop()
        tree = _module(root, relative, parsed)
        for name in _imported(relative, tree) if tree is not None else ():
            for other in index.get(name, ()):
                if other not in found:
                    found.add(other)
                    pending.append(other)
    return found


def _imported(relative, tree):
    """The dotted names the imports of the file ``relative`` (parsed: ``tree``) may load: each
    module with the packages above it, and each name a ``from`` import takes, which may be a module
    of its own. A relative import is read from the file's place in the tree."""
    found, package = set(), relative.split("/")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            taken = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level - 1 > len(package):
                continue
            base = ".".join([*package[:len(package) - node.level + 1], *(node.module or "").split(".")] if node.level
                            else (node.module or "").split(".")).strip(".")
            taken = [base, *(base + "." + alias.name if base else alias.name for alias in node.names if alias.name != "*")]
        else:
            continue
        for name in taken:
            parts = [part for part in name.split(".") if part]
            found.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    return found


def counted(root, argv, recorded, parsed=None):
    """The files of a baseline's list (possible) whose docstrings a run of ``argv`` on the original at
    ``root`` may have counted among its tests: of the modules the suites of the files it loads are
    built for (loaded, suites), sorted; every file of the list where that cannot be read."""
    files = loaded(root, argv, parsed)
    modules, unread = suites(root, files, parsed)
    return sorted({key.partition("::")[0] for key in recorded if unread or _names(key.partition("::")[0]) & modules})


def of_run(recorded, result):
    """The entries of a baseline's list (possible) that the original's run of a check (its
    ``result``) may have counted among its tests: those of the files the baseline keeps with the
    result (``docstring_examples_files``, counted). None for a result that keeps no such list (a
    baseline captured before it was kept): its run is excused nothing."""
    files = result.get("docstring_examples_files") if isinstance(result, dict) else None
    if not isinstance(recorded, dict) or not isinstance(files, list):
        return {}
    files = set(files)
    return {key: digest for key, digest in recorded.items() if key.partition("::")[0] in files}


def _documented(tree):
    """The qualified names of what may hold a docstring in ``tree``: the module itself (""), its
    classes and functions, and those of its classes, as doctest names them."""
    names, pending = [""], [("", tree)]
    while pending:
        prefix, node = pending.pop()
        for item in node.body:
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + item.name
                names.append(name)
                if isinstance(item, ast.ClassDef):
                    pending.append((name + ".", item))
    return names


def _object(tree, qualified):
    """The class or function that ``qualified`` names in ``tree`` (a class's by ``Class.name``), the
    module itself for "", or None where the module defines none of that name."""
    node = tree
    for part in qualified.split(".") if qualified else ():
        node = next((item for item in reversed(node.body)
                     if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == part),
                    None) if isinstance(node, (ast.Module, ast.ClassDef)) else None
        if node is None:
            return None
    return node


def _digest(root, identity, modules):
    """The digest of the examples a doctest case runs, or None when ``identity`` (a JUnit case:
    ``<file as a dotted path>::<doctest name>``) is no doctest of a docstring found under ``root``.

    pytest names a doctest by its module's import name and the object's qualified name, and
    reports it under the file's path with dots: ``src.pkg.mod::pkg.mod.Class.method``. The import
    name is the end of that path (without a package's ``__init__``), so the object's name is
    what follows the longest such end that the doctest name starts with. An ordinary test
    (``tests.test_a::test_x``) starts with none and is no doctest.
    """
    place, separator, name = identity.partition("::")
    parts = place.split(".")
    if not separator or not name or not all(part.isidentifier() for part in parts):
        return None
    named = parts[:-1] if parts[-1] == "__init__" else parts
    for start in range(len(named)):
        module = ".".join(named[start:])
        if name == module or name.startswith(module + "."):
            tree = _module(root, "/".join(parts) + ".py", modules)
            return None if tree is None else _examples(tree, name[len(module) + 1:])
    return None


def _source(root, relative):
    """The bytes of the file ``relative`` of ``root``, or None: not a regular file reached without a
    symbolic link, or too large."""
    current = root
    for part in relative.split("/"):
        current = current / part
        if current.is_symlink():
            return None
    try:
        return current.read_bytes() if current.is_file() and current.stat().st_size <= MAX_SOURCE_BYTES else None
    except OSError:
        return None


def _module(root, relative, modules):
    """The parsed Python file ``relative`` of ``root``, or None: not a regular file reached without a
    symbolic link, too large, or not Python that parses."""
    if relative not in modules:
        modules[relative] = None
        source = _source(root, relative)
        try:
            if source is not None:
                modules[relative] = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            pass
    return modules[relative]


def _examples(tree, qualified):
    """The digest of the examples in the docstring of the object ``qualified`` names in ``tree``
    ("" for the module's own), or None: no such object, no docstring, or no example in it."""
    node = _object(tree, qualified)
    if node is None:
        return None
    text = ast.get_docstring(node, clean=False)
    said = _pairs(text) if text else []
    return hashlib.sha256(json.dumps(said, ensure_ascii=False).encode("utf-8")).hexdigest() if said else None


def _pairs(text):
    """The examples of a docstring as doctest splits them: [source, expected output] of each, without
    the prompts and the indentation they stand at. An option of an example is part of its source
    (the ``# doctest:`` comment), so it is pinned with it, and none is interpreted here: which
    options exist depends on the runner (pytest adds its own), and one this process does not know
    must not leave a docstring unread."""
    pairs = []
    for match in _EXAMPLE.finditer(text.expandtabs()):
        indent = len(match.group("indent"))
        want = match.group("want").split("\n")
        if len(want) > 1 and not want[-1].strip(" "):
            del want[-1]
        pairs.append(["\n".join(line[indent + 4:] for line in match.group("source").split("\n")),
                      "\n".join(line[indent:] for line in want)])
    return pairs
